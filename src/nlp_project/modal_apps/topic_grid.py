"""Parallel NMF topic-count grid on Modal CPUs.

Each (K, seed) task fits NMF on a seed-specific random 80% of development-period
documents and reports held-out reconstruction error on the remaining 20%, NPMI
coherence, and topic diversity. Topic-term matrices are returned so stability can
be measured across seeds (i.e. across document subsamples) locally.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import modal

from nlp_project.modal_apps.common import ARTIFACT_MOUNT, ARTIFACT_VOLUME, CPU_IMAGE

REMOTE_DIR = "topic-grid"
IMAGE = CPU_IMAGE.add_local_python_source("nlp_project")

app = modal.App("nlp-project-topic-grid")


@app.function(
    image=IMAGE,
    cpu=4.0,
    memory=16384,
    timeout=60 * 60,
    volumes={ARTIFACT_MOUNT: ARTIFACT_VOLUME},
)
def fit_one(k: int, seed: int, heldout_fraction: float = 0.2) -> dict:
    import numpy as np
    from scipy import sparse

    from nlp_project.features.topics import (
        fit_nmf,
        npmi_coherence,
        relative_reconstruction_error,
        topic_diversity,
    )

    x = sparse.load_npz(f"{ARTIFACT_MOUNT}/{REMOTE_DIR}/tfidf.npz").tocsr()
    rng = np.random.default_rng(seed)
    heldout = rng.random(x.shape[0]) < heldout_fraction
    started = time.time()
    model = fit_nmf(x[~heldout], k, seed)
    binary = (x > 0).astype(np.float32).tocsr()
    return {
        "k": k,
        "seed": seed,
        "coherence_npmi": npmi_coherence(model.components_, binary, top_n=10),
        "diversity": topic_diversity(model.components_, top_n=15),
        "heldout_error": relative_reconstruction_error(model, x[heldout]),
        "train_error": relative_reconstruction_error(model, x[~heldout]),
        "iterations": int(model.n_iter_),
        "seconds": round(time.time() - started, 1),
        "components": model.components_.astype(np.float32),
    }


@app.local_entrypoint()
def main(
    tfidf_path: str = "data/processed/topic_grid_tfidf.npz",
    output_dir: str = "artifacts/topic_grid",
    topic_counts: str = "5,8,10,12,15,20,25,30",
    seeds: str = "11,23,37,53,71",
) -> None:
    import numpy as np
    import pandas as pd

    from nlp_project.features.topics import stability

    with ARTIFACT_VOLUME.batch_upload(force=True) as batch:
        batch.put_file(tfidf_path, f"/{REMOTE_DIR}/tfidf.npz")

    ks = [int(v) for v in topic_counts.split(",")]
    seed_list = [int(v) for v in seeds.split(",")]
    grid = [(k, s) for k in ks for s in seed_list]
    results = list(fit_one.starmap(grid))

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for k in ks:
        runs = [r for r in results if r["k"] == k]
        components = [r["components"] for r in runs]
        np.save(out / f"components_k{k}.npy", np.stack(components))
        stab = stability(components)
        for r in runs:
            rows.append(
                {key: v for key, v in r.items() if key != "components"} | {"stability": stab}
            )
    frame = pd.DataFrame(rows)
    frame.to_csv(out / "grid_runs.csv", index=False)
    summary = frame.groupby("k").mean(numeric_only=True).drop(columns="seed")
    summary.to_csv(out / "grid_summary.csv")
    print(json.dumps(summary.round(4).reset_index().to_dict(orient="records"), indent=2))
