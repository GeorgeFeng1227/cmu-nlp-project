#!/usr/bin/env python
"""Merge Q&A text, CRSP event outcomes, and tone dispersion into the model table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nlp_project.config import load_yaml
from nlp_project.data.events import add_prior_impact, compute_event_outcomes
from nlp_project.paths import CONFIG_DIR, LOCAL_DATA_DIR

SIC_DIVISIONS = [
    (100, 999, "agriculture"),
    (1000, 1499, "mining"),
    (1500, 1799, "construction"),
    (2000, 3999, "manufacturing"),
    (4000, 4999, "transport_utilities"),
    (5000, 5199, "wholesale"),
    (5200, 5999, "retail"),
    (6000, 6799, "finance"),
    (7000, 8999, "services"),
]


def sic_division(code: float) -> str:
    if pd.isna(code):
        return "unknown"
    for low, high, name in SIC_DIVISIONS:
        if low <= code <= high:
            return name
    return "other"


def load_tone() -> pd.DataFrame:
    from datasets import load_dataset

    tone = load_dataset("kurry/sp500_tone_dataset", split="train").to_pandas()
    tone["symbol"] = tone["symbol"].str.strip().str.upper()
    tone["call_datetime"] = pd.to_datetime(tone["date"])
    tone = tone.rename(columns={"year": "fiscal_year", "quarter": "fiscal_quarter"})
    keys = ["symbol", "fiscal_year", "fiscal_quarter", "call_datetime"]
    return tone.drop_duplicates(keys)[[*keys, "tone_dispersion"]]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrds-dir", type=Path, required=True)
    parser.add_argument("--interim-dir", type=Path, default=LOCAL_DATA_DIR / "interim")
    parser.add_argument("--output-dir", type=Path, default=LOCAL_DATA_DIR / "processed")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    data_config = load_yaml(CONFIG_DIR / "data.yaml")
    min_qa_words = int(data_config["documents"]["minimum_qa_tokens"])

    meta_columns = [
        "call_id",
        "symbol",
        "call_datetime",
        "call_date",
        "fiscal_year",
        "fiscal_quarter",
        "prepared_words",
        "qa_words",
        "qa_turns",
        "split_method",
        "split_status",
    ]
    texts = pd.read_parquet(args.interim_dir / "calls_text.parquet", columns=meta_columns)
    mapping = pd.read_parquet(args.wrds_dir / "call_security_map.parquet")
    daily = pd.read_parquet(
        args.wrds_dir / "crsp_daily.parquet", columns=["permno", "date", "ret", "market_cap"]
    )
    market = pd.read_parquet(args.wrds_dir / "crsp_market.parquet", columns=["date", "vwretd"])
    names = pd.read_parquet(
        args.wrds_dir / "crsp_stocknames.parquet", columns=["permno", "nameenddt", "siccd"]
    )

    events = compute_event_outcomes(mapping[["call_id", "call_date", "permno"]], daily, market)
    sic = names.sort_values("nameenddt").groupby("permno")["siccd"].last()

    table = texts.merge(events, on="call_id", how="left")
    table["sector"] = table["permno"].map(sic).map(sic_division)
    table = table.merge(
        load_tone(), on=["symbol", "fiscal_year", "fiscal_quarter", "call_datetime"], how="left"
    )

    flow = [("Transcripts dated 2017-2025", len(table))]
    reasons = pd.Series("", index=table.index)
    rules = [
        ("No CRSP security match", table["permno"].isna()),
        ("Missing event-window return", table["event_status"].ne("ok")),
        ("No reliable Q&A boundary", table["split_status"].ne("ok")),
        (f"Q&A shorter than {min_qa_words} words", table["qa_words"] < min_qa_words),
    ]
    for label, mask in rules:
        new = mask & reasons.eq("")
        reasons[new] = label
        flow.append((label, int(new.sum())))

    eligible = table.loc[reasons.eq("")].copy()
    eligible = eligible.sort_values(
        ["permno", "event_date", "qa_words"], ascending=[True, True, False]
    )
    duplicate = eligible.duplicated(["permno", "event_date"], keep="first")
    flow.append(("Duplicate firm-event date", int(duplicate.sum())))
    reasons[eligible.index[duplicate]] = "Duplicate firm-event date"
    eligible = eligible.loc[~duplicate]

    eligible = add_prior_impact(eligible)
    eligible["year"] = pd.to_datetime(eligible["event_date"]).dt.year
    eligible["log_qa_words"] = np.log(eligible["qa_words"])
    eligible["log_prepared_words"] = np.log1p(eligible["prepared_words"])
    eligible["abs_lag_car_5"] = eligible["lag_car_5"].abs()
    flow.append(("Final call-level sample (2017-2025)", len(eligible)))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    eligible.reset_index(drop=True).to_parquet(args.output_dir / "model_table.parquet", index=False)
    pd.DataFrame(flow, columns=["step", "calls"]).to_csv(
        args.output_dir / "sample_flow.csv", index=False
    )
    table.assign(exclusion=reasons)[["call_id", "symbol", "call_date", "exclusion"]].to_parquet(
        args.output_dir / "exclusions.parquet", index=False
    )
    summary = {
        "flow": flow,
        "by_year": eligible["year"].value_counts().sort_index().to_dict(),
        "firms": int(eligible["permno"].nunique()),
        "tone_coverage": float(eligible["tone_dispersion"].notna().mean()),
        "impact_mean": float(eligible["impact"].mean()),
    }
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
