#!/usr/bin/env python
"""Run the NMF topic-count grid locally in parallel (same protocol as the Modal app).

Each (K, seed) fit uses a seed-specific random 80% of development-period documents;
held-out reconstruction error is measured on the remaining 20%. Stability compares
topic-term matrices across seeds, i.e. across document subsamples.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import sparse

from nlp_project.config import load_yaml
from nlp_project.features.topics import (
    fit_nmf,
    npmi_coherence,
    relative_reconstruction_error,
    stability,
    topic_diversity,
)
from nlp_project.paths import CONFIG_DIR, LOCAL_ARTIFACT_DIR, LOCAL_DATA_DIR


def fit_one(
    x: sparse.csr_matrix, binary: sparse.csr_matrix, k: int, seed: int, heldout: float
) -> dict:
    rng = np.random.default_rng(seed)
    mask = rng.random(x.shape[0]) < heldout
    started = time.time()
    model = fit_nmf(x[~mask], k, seed)
    result = {
        "k": k,
        "seed": seed,
        "coherence_npmi": npmi_coherence(model.components_, binary, top_n=10),
        "diversity": topic_diversity(model.components_, top_n=15),
        "heldout_error": relative_reconstruction_error(model, x[mask]),
        "train_error": relative_reconstruction_error(model, x[~mask]),
        "iterations": int(model.n_iter_),
        "seconds": round(time.time() - started, 1),
        "components": model.components_.astype(np.float32),
    }
    print(
        f"K={k:>2} seed={seed}: NPMI={result['coherence_npmi']:.3f} "
        f"heldout={result['heldout_error']:.4f} ({result['seconds']}s)",
        flush=True,
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tfidf", type=Path, default=LOCAL_DATA_DIR / "processed" / "topic_grid_tfidf.npz"
    )
    parser.add_argument("--output-dir", type=Path, default=LOCAL_ARTIFACT_DIR / "topic_grid")
    parser.add_argument("--jobs", type=int, default=4)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config = load_yaml(CONFIG_DIR / "topics.yaml")
    ks, seeds = config["nmf"]["topic_counts"], config["nmf"]["seeds"]
    heldout = float(config["evaluation"]["heldout_fraction"])
    x = sparse.load_npz(args.tfidf).tocsr()
    binary = (x > 0).astype(np.float32).tocsr()
    grid = sorted(((k, s) for k in ks for s in seeds), key=lambda pair: -pair[0])
    results = Parallel(n_jobs=args.jobs, backend="loky")(
        delayed(fit_one)(x, binary, k, s, heldout) for k, s in grid
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in ks:
        runs = [r for r in results if r["k"] == k]
        components = [r["components"] for r in runs]
        np.save(args.output_dir / f"components_k{k}.npy", np.stack(components))
        stab = stability(components)
        rows.extend(
            {key: v for key, v in r.items() if key != "components"} | {"stability": stab}
            for r in runs
        )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "grid_runs.csv", index=False)
    summary = frame.groupby("k").agg(["mean", "std"]).drop(columns="seed")
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.to_csv(args.output_dir / "grid_summary.csv")
    cols = ["coherence_npmi_mean", "stability_mean", "diversity_mean", "heldout_error_mean"]
    print(json.dumps(summary[cols].round(4).reset_index().to_dict(orient="records"), indent=2))


if __name__ == "__main__":
    main()
