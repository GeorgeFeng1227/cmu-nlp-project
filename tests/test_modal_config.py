from pathlib import Path

import yaml

from nlp_project.modal_apps.common import (
    APP_NAME,
    ARTIFACT_MOUNT,
    ARTIFACT_VOLUME_NAME,
    CPU_PACKAGES,
    DATA_MOUNT,
    DATA_VOLUME_NAME,
    GPU_PACKAGES,
    INGEST_PACKAGES,
    MODEL_CACHE_MOUNT,
    MODEL_CACHE_VOLUME_NAME,
    PYTHON_VERSION,
)


def test_modal_names_and_mounts_are_stable() -> None:
    assert APP_NAME == "nlp-project"
    assert DATA_VOLUME_NAME == "nlp-project-data"
    assert ARTIFACT_VOLUME_NAME == "nlp-project-artifacts"
    assert MODEL_CACHE_VOLUME_NAME == "nlp-project-model-cache"
    assert {DATA_MOUNT, ARTIFACT_MOUNT, MODEL_CACHE_MOUNT} == {
        "/data",
        "/artifacts",
        "/model-cache",
    }


def test_modal_image_manifest_matches_code() -> None:
    manifest = yaml.safe_load(Path("configs/modal-images.yaml").read_text(encoding="utf-8"))
    assert manifest["python"] == PYTHON_VERSION
    assert manifest["images"] == {
        "ingest": list(INGEST_PACKAGES),
        "cpu": list(CPU_PACKAGES),
        "gpu": list(GPU_PACKAGES),
    }
