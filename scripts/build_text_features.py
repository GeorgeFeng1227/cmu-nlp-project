#!/usr/bin/env python
"""Tokenize eligible Q&A documents once and write inputs for topics and FinBERT."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from nlp_project.config import load_yaml
from nlp_project.features.text import (
    TrainOnlyTfidf,
    build_stop_words,
    count_matrix,
    save_counts,
    speaker_name_tokens,
)
from nlp_project.paths import CONFIG_DIR, LOCAL_DATA_DIR

DEV_END_YEAR = 2023


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--interim-dir", type=Path, default=LOCAL_DATA_DIR / "interim")
    parser.add_argument("--processed-dir", type=Path, default=LOCAL_DATA_DIR / "processed")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rep = load_yaml(CONFIG_DIR / "topics.yaml")["representation"]
    min_words = int(load_yaml(CONFIG_DIR / "data.yaml")["documents"]["minimum_qa_tokens"])
    texts = pd.read_parquet(
        args.interim_dir / "calls_text.parquet",
        columns=["call_id", "call_date", "qa_text", "qa_words", "speakers", "split_status"],
    )
    texts = texts.loc[texts["split_status"].eq("ok") & texts["qa_words"].ge(min_words)]
    texts = texts.assign(year=pd.to_datetime(texts["call_date"]).dt.year).reset_index(drop=True)

    rng = np.random.default_rng(0)
    sample = texts["qa_text"].iloc[
        rng.choice(len(texts), size=min(3000, len(texts)), replace=False)
    ]
    names = speaker_name_tokens(texts["speakers"], sample.tolist())
    stop_words = build_stop_words(names)

    counts, terms = count_matrix(
        texts["qa_text"].tolist(), stop_words, ngram_range=tuple(rep["ngram_range"]), min_df=5
    )
    args.processed_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(args.processed_dir / "qa")
    save_counts(prefix, counts, terms)
    texts[["call_id", "year"]].to_parquet(f"{prefix}_rows.parquet", index=False)

    dev_rows = np.flatnonzero(texts["year"].le(DEV_END_YEAR).to_numpy())
    tfidf = TrainOnlyTfidf(
        min_df=rep["minimum_document_frequency"],
        max_df=rep["maximum_document_frequency"],
        max_features=rep["maximum_features"],
        sublinear_tf=rep["sublinear_term_frequency"],
    ).fit(counts, dev_rows)
    sparse.save_npz(args.processed_dir / "topic_grid_tfidf.npz", tfidf.transform(counts[dev_rows]))
    texts[["call_id", "qa_text"]].to_parquet(
        args.interim_dir / "qa_for_embedding.parquet", index=False
    )

    unigram = np.array([" " not in t for t in terms])
    dev_counts = counts[dev_rows]
    dev_unigram_vocab = int(
        (np.asarray((dev_counts[:, unigram] > 0).sum(axis=0)).ravel() > 0).sum()
    )
    stats = {
        "documents": int(counts.shape[0]),
        "dev_documents": len(dev_rows),
        "name_stop_words": len(names),
        "stop_words_total": len(stop_words),
        "tokens_after_stopwords_unigram_total": int(counts[:, unigram].sum()),
        "candidate_terms_min_df5": int(counts.shape[1]),
        "dev_unigram_vocab_min_df5": dev_unigram_vocab,
        "dev_tfidf_vocab": len(tfidf.columns_),
        "dev_tfidf_unigrams": int(unigram[tfidf.columns_].sum()),
        "dev_tfidf_bigrams": int((~unigram[tfidf.columns_]).sum()),
        "median_tokens_per_doc": float(
            np.median(np.asarray(counts[:, unigram].sum(axis=1)).ravel())
        ),
    }
    (args.processed_dir / "text_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
