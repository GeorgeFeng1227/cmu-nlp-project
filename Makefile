.PHONY: install validate test lint format check modal-smoke modal-smoke-gpu ingest-transcripts download-wrds

install:
	python -m pip install --no-deps --editable .

validate:
	python -m nlp_project.cli validate-config --config-dir configs

test:
	python -m pytest

lint:
	python -m ruff check .

format:
	python -m ruff format .

check: validate lint test

modal-smoke:
	modal run -m nlp_project.modal_apps.smoke

modal-smoke-gpu:
	modal run -m nlp_project.modal_apps.smoke_gpu

ingest-transcripts:
	modal run -m nlp_project.modal_apps.ingest_huggingface

download-wrds:
	python scripts/download_wrds.py \
		--call-index data/interim/call_index.parquet \
		--start 2017-01-01 \
		--end 2025-12-31 \
		--output data/raw/wrds/crsp-ciz-20261209-v3
