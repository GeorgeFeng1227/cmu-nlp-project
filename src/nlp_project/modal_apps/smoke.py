"""Remote smoke tests for Modal persistent storage and CPU execution."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from uuid import uuid4

import modal

from nlp_project.modal_apps.common import (
    CPU_IMAGE,
    DATA_MOUNT,
    DATA_VOLUME,
    INGEST_IMAGE,
)

app = modal.App("nlp-project-smoke")


@app.function(
    image=INGEST_IMAGE,
    cpu=1.0,
    memory=1024,
    timeout=10 * 60,
    volumes={DATA_MOUNT: DATA_VOLUME},
)
def storage_smoke(run_id: str) -> dict[str, str]:
    output = Path(DATA_MOUNT) / "smoke" / run_id / "storage.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "run_id": run_id,
        "status": "ok",
        "timestamp": datetime.now(UTC).isoformat(),
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    DATA_VOLUME.commit()
    return {"path": str(output), "status": "ok"}


@app.function(image=CPU_IMAGE, cpu=2.0, memory=4096, timeout=10 * 60)
def cpu_smoke() -> dict[str, object]:
    import numpy as np
    import sklearn
    from sklearn.decomposition import NMF

    rng = np.random.default_rng(42)
    matrix = rng.gamma(shape=2.0, scale=1.0, size=(200, 40))
    model = NMF(n_components=5, init="nndsvda", random_state=42, max_iter=100)
    transformed = model.fit_transform(matrix)
    return {
        "numpy": np.__version__,
        "reconstruction_error": float(model.reconstruction_err_),
        "shape": list(transformed.shape),
        "sklearn": sklearn.__version__,
        "status": "ok",
    }


@app.local_entrypoint()
def main() -> None:
    run_id = f"smoke-{datetime.now(UTC).strftime('%Y%m%dT%H%M%SZ')}-{uuid4().hex[:8]}"
    results: dict[str, object] = {
        "run_id": run_id,
        "storage": storage_smoke.remote(run_id),
        "cpu": cpu_smoke.remote(),
    }
    print(json.dumps(results, indent=2, sort_keys=True))
