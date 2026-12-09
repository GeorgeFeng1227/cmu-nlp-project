"""Validation and immutable materialization for earnings-call transcripts."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from nlp_project.manifests import sha256_file

REQUIRED_COLUMNS = (
    "symbol",
    "quarter",
    "year",
    "date",
    "content",
    "structured_content",
    "company_name",
    "company_id",
)

INDEX_COLUMNS = (
    "call_id",
    "symbol",
    "company_name",
    "company_id",
    "fiscal_year",
    "fiscal_quarter",
    "call_datetime",
    "call_date",
    "content_chars",
    "structured_turns",
    "source_revision",
    "source_row",
)


class TranscriptSchemaError(ValueError):
    """Raised when transcript input violates the expected source contract."""


class SnapshotExistsError(FileExistsError):
    """Raised when materialization would overwrite an existing snapshot."""


def _is_string(data_type: pa.DataType) -> bool:
    return pa.types.is_string(data_type) or pa.types.is_large_string(data_type)


def validate_transcript_schema(schema: pa.Schema) -> None:
    """Validate required fields while allowing nullable values for missingness audit."""
    missing = sorted(set(REQUIRED_COLUMNS).difference(schema.names))
    if missing:
        raise TranscriptSchemaError(f"Missing transcript columns: {', '.join(missing)}")

    expected = {
        "symbol": _is_string,
        "quarter": pa.types.is_integer,
        "year": pa.types.is_integer,
        "date": lambda value: _is_string(value) or pa.types.is_timestamp(value),
        "content": _is_string,
        "structured_content": lambda value: (
            pa.types.is_list(value) or pa.types.is_large_list(value)
        ),
        "company_name": _is_string,
        "company_id": lambda value: pa.types.is_floating(value) or pa.types.is_integer(value),
    }
    invalid = [
        f"{name}={schema.field(name).type}"
        for name, predicate in expected.items()
        if not predicate(schema.field(name).type)
    ]
    if invalid:
        raise TranscriptSchemaError("Unexpected transcript column types: " + ", ".join(invalid))


def parse_call_datetime(value: str | datetime) -> datetime:
    """Parse the source's timezone-naive exchange-local call timestamp."""
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip())
        except ValueError as exc:
            raise TranscriptSchemaError(f"Invalid call date: {value!r}") from exc
    else:
        raise TranscriptSchemaError("Call date is missing")
    if parsed.tzinfo is not None:
        parsed = parsed.replace(tzinfo=None)
    return parsed


def _normalize_company_id(value: object) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def stable_call_id(record: Mapping[str, object]) -> str:
    """Return a deterministic ID for the exact call record, independent of row order."""
    symbol = str(record.get("symbol") or "").strip().upper()
    if not symbol:
        raise TranscriptSchemaError("Call symbol is missing")
    call_datetime = parse_call_datetime(record.get("date"))  # type: ignore[arg-type]
    try:
        fiscal_year = int(record["year"])
        fiscal_quarter = int(record["quarter"])
    except (KeyError, TypeError, ValueError) as exc:
        raise TranscriptSchemaError("Fiscal year or quarter is missing") from exc
    if fiscal_quarter not in {1, 2, 3, 4}:
        raise TranscriptSchemaError(f"Invalid fiscal quarter: {fiscal_quarter}")

    content = record.get("content")
    content_text = "" if content is None else str(content)
    identity = {
        "company_id": _normalize_company_id(record.get("company_id")),
        "content_sha256": hashlib.sha256(content_text.encode("utf-8")).hexdigest(),
        "date": call_datetime.isoformat(sep=" "),
        "quarter": fiscal_quarter,
        "symbol": symbol,
        "year": fiscal_year,
    }
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return "hf-" + hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _schema_manifest(schema: pa.Schema) -> list[dict[str, object]]:
    return [
        {"name": field.name, "nullable": field.nullable, "type": str(field.type)}
        for field in schema
    ]


def _source_metadata(path: Path, source_name: str) -> dict[str, object]:
    return {
        "bytes": path.stat().st_size,
        "name": source_name,
        "sha256": sha256_file(path),
    }


def materialize_transcript_snapshot(
    source_files: Sequence[str | Path],
    output_dir: str | Path,
    *,
    dataset: str,
    revision: str,
    source_names: Sequence[str] | None = None,
    source_last_modified: str | None = None,
    batch_size: int = 128,
) -> dict[str, Any]:
    """Stream source Parquet files into a validated, partitioned immutable snapshot."""
    destination = Path(output_dir)
    if destination.exists():
        raise SnapshotExistsError(f"Snapshot path already exists: {destination}")
    if not source_files:
        raise ValueError("At least one source Parquet file is required")
    paths = [Path(path) for path in source_files]
    names = list(source_names) if source_names is not None else [path.name for path in paths]
    if len(names) != len(paths):
        raise ValueError("source_names must match source_files")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")

    destination.mkdir(parents=True)
    writers: dict[int, pq.ParquetWriter] = {}
    yearly_counts: dict[int, int] = {}
    missingness = {name: 0 for name in REQUIRED_COLUMNS}
    empty_content_rows = 0
    call_ids: set[str] = set()
    index_batches: list[pa.Table] = []
    total_rows = 0
    source_schema: pa.Schema | None = None

    try:
        for source_path in paths:
            parquet_file = pq.ParquetFile(source_path)
            validate_transcript_schema(parquet_file.schema_arrow)
            if source_schema is None:
                source_schema = parquet_file.schema_arrow
            elif not source_schema.equals(parquet_file.schema_arrow, check_metadata=False):
                raise TranscriptSchemaError("Source Parquet schemas do not agree")

            for batch in parquet_file.iter_batches(batch_size=batch_size):
                table = pa.Table.from_batches([batch])
                records = table.select(REQUIRED_COLUMNS).to_pylist()
                batch_call_ids: list[str] = []
                call_datetimes: list[datetime] = []
                call_dates: list[date] = []
                content_chars: list[int] = []
                structured_turns: list[int] = []
                source_rows: list[int] = []

                for offset, record in enumerate(records):
                    for column in REQUIRED_COLUMNS:
                        if record[column] is None:
                            missingness[column] += 1
                    call_id = stable_call_id(record)
                    if call_id in call_ids:
                        raise TranscriptSchemaError(f"Duplicate call identity: {call_id}")
                    call_ids.add(call_id)
                    parsed_datetime = parse_call_datetime(record["date"])
                    content = record["content"] or ""
                    turns = record["structured_content"] or []
                    if not content:
                        empty_content_rows += 1
                    batch_call_ids.append(call_id)
                    call_datetimes.append(parsed_datetime)
                    call_dates.append(parsed_datetime.date())
                    content_chars.append(len(content))
                    structured_turns.append(len(turns))
                    source_rows.append(total_rows + offset)

                row_count = len(records)
                revisions = pa.array([revision] * row_count, type=pa.string())
                enriched = table.append_column(
                    "call_id", pa.array(batch_call_ids, type=pa.string())
                )
                enriched = enriched.append_column("source_revision", revisions)
                enriched = enriched.append_column(
                    "source_row", pa.array(source_rows, type=pa.int64())
                )
                enriched = enriched.append_column(
                    "call_datetime", pa.array(call_datetimes, type=pa.timestamp("us"))
                )

                for year in sorted(set(table["year"].to_pylist())):
                    if year is None:
                        raise TranscriptSchemaError("Fiscal year is missing")
                    year_int = int(year)
                    partition = enriched.filter(pc.equal(enriched["year"], year))
                    if year_int not in writers:
                        year_dir = destination / f"year={year_int}"
                        year_dir.mkdir()
                        writers[year_int] = pq.ParquetWriter(
                            year_dir / "part-00000.parquet",
                            partition.schema,
                            compression="zstd",
                        )
                    writers[year_int].write_table(partition)
                    yearly_counts[year_int] = yearly_counts.get(year_int, 0) + len(partition)

                index_batches.append(
                    pa.table(
                        {
                            "call_id": batch_call_ids,
                            "symbol": pa.array(
                                [record["symbol"] for record in records], type=pa.string()
                            ),
                            "company_name": pa.array(
                                [record["company_name"] for record in records], type=pa.string()
                            ),
                            "company_id": table["company_id"],
                            "fiscal_year": table["year"],
                            "fiscal_quarter": table["quarter"],
                            "call_datetime": pa.array(call_datetimes, type=pa.timestamp("us")),
                            "call_date": pa.array(call_dates, type=pa.date32()),
                            "content_chars": pa.array(content_chars, type=pa.int64()),
                            "structured_turns": pa.array(structured_turns, type=pa.int64()),
                            "source_revision": revisions,
                            "source_row": pa.array(source_rows, type=pa.int64()),
                        }
                    )
                )
                total_rows += row_count
    finally:
        for writer in writers.values():
            writer.close()

    if source_schema is None or total_rows == 0:
        raise TranscriptSchemaError("Transcript source is empty")
    if total_rows != len(call_ids):
        raise TranscriptSchemaError("call_id uniqueness check failed")

    call_index = pa.concat_tables(index_batches)
    if tuple(call_index.column_names) != INDEX_COLUMNS:
        raise AssertionError("Unexpected call-index columns")
    index_path = destination / "call_index.parquet"
    pq.write_table(call_index, index_path, compression="zstd")

    output_files: list[dict[str, object]] = []
    for path in sorted(destination.rglob("*.parquet")):
        relative = path.relative_to(destination).as_posix()
        output_files.append(
            {"bytes": path.stat().st_size, "path": relative, "sha256": sha256_file(path)}
        )

    manifest: dict[str, Any] = {
        "schema_version": 1,
        "created_at": datetime.now(UTC).isoformat(),
        "dataset": dataset,
        "revision": revision,
        "snapshot": revision[:12],
        "source_last_modified": source_last_modified,
        "source_files": [
            _source_metadata(path, name) for path, name in zip(paths, names, strict=True)
        ],
        "source_schema": _schema_manifest(source_schema),
        "rows": total_rows,
        "unique_call_ids": len(call_ids),
        "year_min": min(yearly_counts),
        "year_max": max(yearly_counts),
        "rows_by_year": {str(year): count for year, count in sorted(yearly_counts.items())},
        "missingness": missingness,
        "empty_content_rows": empty_content_rows,
        "call_index": {
            "columns": list(INDEX_COLUMNS),
            "rows": len(call_index),
            "sha256": sha256_file(index_path),
        },
        "output_files": output_files,
        "call_id_spec": "sha256(symbol,date,fiscal period,company_id,content_sha256)[:24]",
        "timestamp_semantics": "timezone-naive source value; interpreted as America/New_York later",
    }
    manifest_path = destination / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest
