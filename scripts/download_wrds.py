#!/usr/bin/env python
"""Download a scoped, immutable CRSP CIZ snapshot from WRDS."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path

import wrds

from nlp_project.data.wrds_extract import extract_wrds_snapshot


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
    connection = wrds.Connection(verbose=False, **connection_args)
    try:
        manifest = extract_wrds_snapshot(
            connection,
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
