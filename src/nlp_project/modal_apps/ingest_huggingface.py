"""Modal entrypoint for immutable Hugging Face transcript ingestion."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from uuid import uuid4

import modal

from nlp_project.config import load_yaml
from nlp_project.data.transcripts import materialize_transcript_snapshot
from nlp_project.modal_apps.common import (
    DATA_MOUNT,
    DATA_VOLUME,
    INGEST_IMAGE,
    MODEL_CACHE_MOUNT,
    MODEL_CACHE_VOLUME,
)
from nlp_project.paths import CONFIG_DIR

app = modal.App("nlp-project-ingest-huggingface")


@app.function(
    image=INGEST_IMAGE,
    cpu=4.0,
    memory=32768,
    timeout=6 * 60 * 60,
    volumes={
        DATA_MOUNT: DATA_VOLUME,
        MODEL_CACHE_MOUNT: MODEL_CACHE_VOLUME,
    },
)
def ingest_transcripts(dataset: str, revision: str | None = None) -> dict[str, object]:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(dataset, revision=revision, files_metadata=True)
    resolved_revision = info.sha
    snapshot = resolved_revision[:12]
    root = Path(DATA_MOUNT) / "raw" / "huggingface"
    final_dir = root / snapshot
    manifest_path = final_dir / "manifest.json"

    if final_dir.exists():
        if not manifest_path.is_file():
            raise RuntimeError(f"Incomplete immutable snapshot already exists: {final_dir}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("dataset") != dataset or manifest.get("revision") != resolved_revision:
            raise RuntimeError(f"Snapshot identity mismatch at {final_dir}")
        return {
            "dataset": dataset,
            "revision": resolved_revision,
            "rows": manifest["rows"],
            "snapshot": snapshot,
            "status": "existing",
        }

    parquet_siblings = sorted(
        [
            sibling
            for sibling in info.siblings
            if sibling.rfilename.endswith(".parquet") and not sibling.rfilename.startswith("refs/")
        ],
        key=lambda sibling: sibling.rfilename,
    )
    if not parquet_siblings:
        raise RuntimeError(
            f"Dataset has no repository Parquet files: {dataset}@{resolved_revision}"
        )

    cache_dir = Path(MODEL_CACHE_MOUNT) / "huggingface" / "datasets"
    source_paths = [
        hf_hub_download(
            repo_id=dataset,
            filename=sibling.rfilename,
            repo_type="dataset",
            revision=resolved_revision,
            cache_dir=cache_dir,
        )
        for sibling in parquet_siblings
    ]
    MODEL_CACHE_VOLUME.commit()

    root.mkdir(parents=True, exist_ok=True)
    staging_dir = root / f".{snapshot}.staging-{uuid4().hex}"
    try:
        manifest = materialize_transcript_snapshot(
            source_paths,
            staging_dir,
            dataset=dataset,
            revision=resolved_revision,
            source_names=[sibling.rfilename for sibling in parquet_siblings],
            source_last_modified=info.last_modified.isoformat() if info.last_modified else None,
        )
        os.rename(staging_dir, final_dir)
        DATA_VOLUME.commit()
    except BaseException:
        if staging_dir.exists():
            shutil.rmtree(staging_dir)
        raise

    return {
        "dataset": dataset,
        "empty_content_rows": manifest["empty_content_rows"],
        "missingness": manifest["missingness"],
        "revision": resolved_revision,
        "rows": manifest["rows"],
        "snapshot": snapshot,
        "status": "created",
        "year_max": manifest["year_max"],
        "year_min": manifest["year_min"],
    }


def _configured_revision(dataset: str) -> str | None:
    config = load_yaml(CONFIG_DIR / "data.yaml")
    transcript_config = config["sources"]["transcripts"]
    if transcript_config["dataset"] == dataset:
        return transcript_config.get("revision")
    return None


@app.local_entrypoint()
def main(
    dataset: str = "kurry/sp500_earnings_transcripts",
    revision: str | None = None,
) -> None:
    pinned_revision = revision or _configured_revision(dataset)
    result = ingest_transcripts.remote(dataset, pinned_revision)
    print(json.dumps(result, indent=2, sort_keys=True))
