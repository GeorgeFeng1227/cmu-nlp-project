"""Shared Modal volumes, mount points, and pinned images."""

from __future__ import annotations

import modal

APP_NAME = "nlp-project"
PYTHON_VERSION = "3.11"

DATA_VOLUME_NAME = "nlp-project-data"
ARTIFACT_VOLUME_NAME = "nlp-project-artifacts"
MODEL_CACHE_VOLUME_NAME = "nlp-project-model-cache"

DATA_MOUNT = "/data"
ARTIFACT_MOUNT = "/artifacts"
MODEL_CACHE_MOUNT = "/model-cache"

INGEST_PACKAGES = (
    "datasets==4.8.5",
    "huggingface-hub==1.33.0",
    "pandas==2.2.3",
    "pyarrow==23.0.1",
    "PyYAML==6.0.3",
)

CPU_PACKAGES = (
    "gensim==4.4.0",
    "nltk==3.10.4",
    "numpy==1.26.4",
    "pandas==2.2.3",
    "pyarrow==23.0.1",
    "scikit-learn==1.9.1",
    "scipy==1.17.1",
    "statsmodels==0.15.0",
)

GPU_PACKAGES = (
    "accelerate==1.15.0",
    "huggingface-hub==1.33.0",
    "numpy==1.26.4",
    "safetensors==0.8.0",
    "sentence-transformers==5.7.0",
    "torch==2.15.0",
    "transformers==5.0.0",
)

DATA_VOLUME = modal.Volume.from_name(DATA_VOLUME_NAME, create_if_missing=True, version=2)
ARTIFACT_VOLUME = modal.Volume.from_name(ARTIFACT_VOLUME_NAME, create_if_missing=True, version=2)
MODEL_CACHE_VOLUME = modal.Volume.from_name(
    MODEL_CACHE_VOLUME_NAME,
    create_if_missing=True,
    version=2,
)

INGEST_IMAGE = modal.Image.debian_slim(python_version=PYTHON_VERSION).pip_install(*INGEST_PACKAGES)

CPU_IMAGE = modal.Image.debian_slim(python_version=PYTHON_VERSION).pip_install(*CPU_PACKAGES)

GPU_IMAGE = modal.Image.debian_slim(python_version=PYTHON_VERSION).pip_install(*GPU_PACKAGES)
