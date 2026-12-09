#!/usr/bin/env python
"""Build the call index and the per-call prepared-remarks / Q&A text table."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import pandas as pd
from datasets import load_dataset

from nlp_project.config import load_yaml
from nlp_project.data.qa_split import count_words, split_call
from nlp_project.data.transcripts import INDEX_COLUMNS, parse_call_datetime, stable_call_id
from nlp_project.paths import CONFIG_DIR, LOCAL_DATA_DIR


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=LOCAL_DATA_DIR / "interim")
    parser.add_argument("--text-start", type=date.fromisoformat, default=date(2017, 1, 1))
    parser.add_argument("--validation-sample", type=int, default=60)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    source = load_yaml(CONFIG_DIR / "data.yaml")["sources"]["transcripts"]
    dataset = load_dataset(source["dataset"], revision=source["revision"], split="train")

    index_rows: list[dict[str, object]] = []
    text_rows: list[dict[str, object]] = []
    for row_number, record in enumerate(dataset):
        call_id = stable_call_id(record)
        call_datetime = parse_call_datetime(record["date"])
        turns = record["structured_content"] or []
        index_rows.append(
            {
                "call_id": call_id,
                "symbol": record["symbol"],
                "company_name": record["company_name"],
                "company_id": record["company_id"],
                "fiscal_year": record["year"],
                "fiscal_quarter": record["quarter"],
                "call_datetime": call_datetime,
                "call_date": call_datetime.date(),
                "content_chars": len(record["content"] or ""),
                "structured_turns": len(turns),
                "source_revision": source["revision"],
                "source_row": row_number,
            }
        )
        if call_datetime.date() < args.text_start:
            continue
        split = split_call(turns)
        text_rows.append(
            {
                "call_id": call_id,
                "symbol": record["symbol"].strip().upper(),
                "call_datetime": call_datetime,
                "call_date": call_datetime.date(),
                "fiscal_year": record["year"],
                "fiscal_quarter": record["quarter"],
                "speakers": json.dumps(sorted({t.get("speaker") or "" for t in turns})),
                "prepared_text": split.prepared_text,
                "qa_text": split.qa_text,
                "prepared_words": count_words(split.prepared_text),
                "qa_words": count_words(split.qa_text),
                "qa_turns": split.qa_turns,
                "prepared_turns": split.prepared_turns,
                "split_method": split.method,
                "split_status": split.status,
                "boundary_turn": split.boundary_turn,
            }
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    index = pd.DataFrame(index_rows, columns=list(INDEX_COLUMNS))
    if index["call_id"].duplicated().any():
        raise RuntimeError("call_id values are not unique")
    index.to_parquet(args.output_dir / "call_index.parquet", index=False)

    texts = pd.DataFrame(text_rows)
    texts.to_parquet(args.output_dir / "calls_text.parquet", index=False, compression="zstd")

    sample = (
        texts.assign(year=pd.to_datetime(texts["call_date"]).dt.year)
        .groupby("year", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), max(1, args.validation_sample // 9)), random_state=0))
    )
    sample = sample.assign(
        prepared_tail=sample["prepared_text"].str[-300:],
        qa_head=sample["qa_text"].str[:300],
    )[
        [
            "call_id",
            "symbol",
            "call_date",
            "split_method",
            "split_status",
            "prepared_tail",
            "qa_head",
        ]
    ]
    sample.to_csv(args.output_dir / "qa_validation_sample.csv", index=False)

    summary = {
        "index_rows": len(index),
        "text_rows": len(texts),
        "split_status": texts["split_status"].value_counts().to_dict(),
        "split_method": texts["split_method"].value_counts().to_dict(),
        "qa_words_median": float(texts["qa_words"].median()),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
