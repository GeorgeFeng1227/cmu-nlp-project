from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nlp_project.data.transcripts import (
    SnapshotExistsError,
    TranscriptSchemaError,
    materialize_transcript_snapshot,
    stable_call_id,
    validate_transcript_schema,
)


def _source_table() -> pa.Table:
    structured_type = pa.list_(pa.struct([("speaker", pa.string()), ("text", pa.string())]))
    return pa.table(
        {
            "symbol": ["ABC", "XYZ"],
            "quarter": pa.array([1, 4], type=pa.int64()),
            "year": pa.array([2024, 2023], type=pa.int64()),
            "date": ["2024-02-01 16:30:00", "2023-11-02 08:00:00"],
            "content": ["Operator: Welcome", "Operator: Good morning"],
            "structured_content": pa.array(
                [
                    [{"speaker": "Operator", "text": "Welcome"}],
                    [{"speaker": "Operator", "text": "Good morning"}],
                ],
                type=structured_type,
            ),
            "company_name": pa.array(["ABC Corp", None], type=pa.string()),
            "company_id": pa.array([101.0, 202.0], type=pa.float64()),
        }
    )


def test_schema_validation_rejects_missing_columns() -> None:
    with pytest.raises(TranscriptSchemaError, match="Missing transcript columns"):
        validate_transcript_schema(pa.schema([("symbol", pa.string())]))


def test_stable_call_id_is_reproducible_and_content_sensitive() -> None:
    record = _source_table().to_pylist()[0]
    assert stable_call_id(record) == stable_call_id(dict(reversed(list(record.items()))))
    changed = dict(record, content="different")
    assert stable_call_id(record) != stable_call_id(changed)


def test_materialize_snapshot_builds_partition_index_and_manifest(tmp_path: Path) -> None:
    source = tmp_path / "source.parquet"
    output = tmp_path / "snapshot"
    pq.write_table(_source_table(), source)

    manifest = materialize_transcript_snapshot(
        [source],
        output,
        dataset="test/transcripts",
        revision="a" * 40,
        source_names=["part-0.parquet"],
        batch_size=1,
    )

    assert manifest["rows"] == 2
    assert manifest["unique_call_ids"] == 2
    assert manifest["rows_by_year"] == {"2023": 1, "2024": 1}
    assert manifest["missingness"]["company_name"] == 1
    assert (output / "year=2023" / "part-00000.parquet").is_file()
    assert (output / "year=2024" / "part-00000.parquet").is_file()
    index = pq.read_table(output / "call_index.parquet")
    assert len(index) == 2
    assert "content" not in index.column_names
    assert len(set(index["call_id"].to_pylist())) == 2
    saved_manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert saved_manifest["revision"] == "a" * 40

    with pytest.raises(SnapshotExistsError):
        materialize_transcript_snapshot(
            [source], output, dataset="test/transcripts", revision="a" * 40
        )
