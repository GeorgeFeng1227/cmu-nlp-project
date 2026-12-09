"""Canonical local and remote paths."""

from pathlib import Path, PurePosixPath

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
LOCAL_DATA_DIR = PROJECT_ROOT / "data"
LOCAL_ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
REPORT_DIR = PROJECT_ROOT / "reports"

MODAL_DATA_MOUNT = PurePosixPath("/data")
MODAL_ARTIFACT_MOUNT = PurePosixPath("/artifacts")
MODAL_MODEL_CACHE_MOUNT = PurePosixPath("/model-cache")
