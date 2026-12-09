#!/usr/bin/env python
"""Fit the descriptive NMF model for the selected K and export interpretation tables."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from nlp_project.config import load_yaml
from nlp_project.features.text import TrainOnlyTfidf, load_counts
from nlp_project.features.topics import fit_nmf, top_term_indices, topic_proportions
from nlp_project.paths import CONFIG_DIR, LOCAL_ARTIFACT_DIR, LOCAL_DATA_DIR

DEV_END_YEAR = 2023


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--k", type=int, required=True)
    parser.add_argument("--processed-dir", type=Path, default=LOCAL_DATA_DIR / "processed")
    parser.add_argument("--interim-dir", type=Path, default=LOCAL_DATA_DIR / "interim")
    parser.add_argument("--output-dir", type=Path, default=LOCAL_ARTIFACT_DIR / "topics")
    parser.add_argument("--top-terms", type=int, default=12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rep = load_yaml(CONFIG_DIR / "topics.yaml")["representation"]
    seed = int(load_yaml(CONFIG_DIR / "data.yaml")["project"]["random_seed"])
    counts, terms = load_counts(str(args.processed_dir / "qa"))
    rows = pd.read_parquet(args.processed_dir / "qa_rows.parquet")
    meta = pd.read_parquet(
        args.interim_dir / "calls_text.parquet", columns=["call_id", "symbol", "call_date"]
    )
    rows = rows.merge(meta, on="call_id", how="left", validate="one_to_one")

    dev = np.flatnonzero(rows["year"].le(DEV_END_YEAR).to_numpy())
    tfidf = TrainOnlyTfidf(
        min_df=rep["minimum_document_frequency"],
        max_df=rep["maximum_document_frequency"],
        max_features=rep["maximum_features"],
        sublinear_tf=rep["sublinear_term_frequency"],
    ).fit(counts, dev)
    x = tfidf.transform(counts)
    model = fit_nmf(x[dev], args.k, seed)
    theta = topic_proportions(model.transform(x))
    vocab = tfidf.vocabulary(terms)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    top = top_term_indices(model.components_, args.top_terms)
    topics = []
    for k in range(args.k):
        rep_rows = np.argsort(-theta[dev, k])[:5]
        examples = rows.iloc[dev[rep_rows]]
        topics.append(
            {
                "topic": k,
                "top_terms": ", ".join(vocab[top[k]]),
                "mean_share_dev": float(theta[dev, k].mean()),
                "representative_calls": "; ".join(
                    f"{r.symbol} {pd.Timestamp(r.call_date).date()}" for r in examples.itertuples()
                ),
            }
        )
    pd.DataFrame(topics).to_csv(args.output_dir / "topics.csv", index=False)

    theta_frame = pd.DataFrame(theta, columns=[f"topic_{k}" for k in range(args.k)])
    theta_frame.insert(0, "call_id", rows["call_id"])
    theta_frame.insert(1, "symbol", rows["symbol"])
    theta_frame.insert(2, "year", rows["year"])
    theta_frame.to_parquet(args.output_dir / "theta.parquet", index=False)
    prevalence = theta_frame.drop(columns=["call_id", "symbol"]).groupby("year").mean()
    prevalence.to_csv(args.output_dir / "prevalence_by_year.csv")

    firm_share = theta_frame.drop(columns=["call_id", "year"]).groupby("symbol").mean()
    concentration = {
        f"topic_{k}": float(
            (firm_share[f"topic_{k}"] / firm_share[f"topic_{k}"].sum()).pow(2).sum()
        )
        for k in range(args.k)
    }
    within_firm = float(
        theta_frame.drop(columns=["call_id", "year"]).groupby("symbol").var().mean().mean()
        / theta_frame.drop(columns=["call_id", "symbol", "year"]).var().mean()
    )
    summary = {
        "k": args.k,
        "dev_documents": len(dev),
        "all_documents": len(rows),
        "vocabulary": len(vocab),
        "reconstruction_iterations": int(model.n_iter_),
        "firm_herfindahl_by_topic": concentration,
        "within_firm_variance_share": within_firm,
    }
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(pd.DataFrame(topics)[["topic", "mean_share_dev", "top_terms"]].to_string())
    print(
        json.dumps({k: v for k, v in summary.items() if k != "firm_herfindahl_by_topic"}, indent=2)
    )


if __name__ == "__main__":
    main()
