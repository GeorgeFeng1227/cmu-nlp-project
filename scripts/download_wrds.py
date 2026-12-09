#!/usr/bin/env python
"""Download a scoped, immutable CRSP CIZ snapshot from WRDS."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import wrds

from nlp_project.data.wrds_extract import extract_wrds_snapshot

TABLE_PATTERN = re.compile(r"\bfrom\s+([\w.]+)", re.IGNORECASE)


def _log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


class ProgressClient:
    """Pass-through WRDS client that reports each SQL query as it runs."""

    def __init__(self, client: Any) -> None:
        self._client = client
        self._started = time.monotonic()
        self._calls: dict[str, int] = {}
        self._rows: dict[str, int] = {}

    def raw_sql(self, sql: str, **kwargs: Any) -> pd.DataFrame:
        tables = ", ".join(dict.fromkeys(TABLE_PATTERN.findall(sql))) or "unknown table"
        params = kwargs.get("params") or {}
        self._calls[tables] = self._calls.get(tables, 0) + 1
        details = []
        if "start_date" in params and "end_date" in params:
            details.append(f"dates {params['start_date']} to {params['end_date']}")
        if "tickers" in params:
            details.append(f"{len(params['tickers'])} tickers")
        if "permnos" in params:
            details.append(f"chunk {self._calls[tables]} ({len(params['permnos'])} PERMNOs)")
        detail = f" [{'; '.join(details)}]" if details else ""

        _log(f"Querying {tables}{detail} ...")
        query_started = time.monotonic()
        frame = self._client.raw_sql(sql, **kwargs)
        elapsed = time.monotonic() - query_started
        self._rows[tables] = self._rows.get(tables, 0) + len(frame)
        _log(
            f"  -> {len(frame):,} rows in {elapsed:.1f}s "
            f"(running total for {tables}: {self._rows[tables]:,} rows; "
            f"total elapsed {time.monotonic() - self._started:.0f}s)"
        )
        return frame


def _parse_date(value: str) -> date:
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid ISO date: {value}") from exc


def _pgpass_username() -> str | None:
    """Return a unique WRDS username from pgpass without reading or logging passwords."""
    path = Path.home() / ".pgpass"
    if not path.is_file():
        return None
    usernames: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            fields = line.rstrip("\n").split(":", maxsplit=4)
            if len(fields) == 5 and ("wrds" in fields[0] or fields[0] == "*"):
                usernames.add(fields[3])
    return next(iter(usernames)) if len(usernames) == 1 else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--call-index", type=Path, required=True)
    parser.add_argument("--start", type=_parse_date, required=True)
    parser.add_argument("--end", type=_parse_date, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--username", help="WRDS username; never written to artifacts")
    parser.add_argument("--lookback-days", type=int, default=120)
    parser.add_argument("--lookforward-days", type=int, default=10)
    parser.add_argument("--permno-chunk-size", type=int, default=100)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    username = args.username or os.environ.get("WRDS_USERNAME") or _pgpass_username()
    connection_args = {"wrds_username": username} if username else {}
    _log("Connecting to WRDS (approve the Duo push if prompted) ...")
    connection = wrds.Connection(verbose=False, **connection_args)
    _log(f"Connected. Calls {args.start} to {args.end}; snapshot will be written to {args.output}")
    started = time.monotonic()
    try:
        manifest = extract_wrds_snapshot(
            ProgressClient(connection),
            call_index_path=args.call_index,
            output_dir=args.output,
            start_date=args.start,
            end_date=args.end,
            lookback_days=args.lookback_days,
            lookforward_days=args.lookforward_days,
            permno_chunk_size=args.permno_chunk_size,
        )
    finally:
        connection.close()
    _log(f"Snapshot complete in {time.monotonic() - started:.0f}s. Files written:")
    for filename, meta in sorted(manifest["output_files"].items()):
        _log(f"  {args.output / filename} ({meta['bytes'] / 1e6:.1f} MB)")
    _log(f"  {args.output / 'manifest.json'}")
    print(
        json.dumps(
            {
                "output": str(args.output),
                "mapping": manifest["mapping"],
                "database_max_dates": manifest["database_max_dates"],
                "status": "created",
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
