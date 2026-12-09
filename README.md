# CMU NLP Final Project

Project references:

- [`PROJECT_PLAN.md`](PROJECT_PLAN.md): research design and experimental protocol.
- [`IMPLEMENTATION_PHASES.md`](IMPLEMENTATION_PHASES.md): code-writing order,
  run commands, artifacts, and completion gates.

## Environment setup

Create and activate the Conda environment:

```bash
conda env create --file environment.yml
conda activate nlp-project
```

If `environment.yml` changes later, update the existing environment with:

```bash
conda env update --name nlp-project --file environment.yml --prune
```

Register the environment as a Jupyter kernel:

```bash
python -m ipykernel install --user \
  --name nlp-project \
  --display-name "Python (nlp-project)"
```

Start Jupyter Lab and select **Python (nlp-project)**:

```bash
jupyter lab
```

## Modal setup

The Modal client is installed in the environment. Authentication is a one-time,
interactive step:

```bash
modal setup
modal token info
```

GPU-specific PyTorch and Transformers versions will be pinned in the Modal image
rather than inherited from the local Intel macOS environment.

## Basic checks

```bash
python -c "import numpy, pandas, sklearn, torch, transformers; print('environment OK')"
python -m pip check
pytest
ruff check .
```

## Development workflow

Install the package in editable mode and run the complete local check suite:

```bash
conda activate nlp-project
make install
make check
```

Validate configuration or create a provenance manifest directly:

```bash
nlp-project validate-config --config-dir configs
nlp-project create-manifest \
  --stage smoke \
  --config-dir configs \
  --output artifacts/smoke/manifest.json
```

Run the Modal storage and CPU image smoke test:

```bash
make modal-smoke
```

Run the isolated GPU app when a GPU image check is required. The Modal workspace
must have GPU billing enabled for this command:

```bash
make modal-smoke-gpu
```

## Transcript ingestion

The source revision is pinned in `configs/data.yaml`. Materialize the immutable raw
snapshot and call index on Modal with:

```bash
make ingest-transcripts
```

The command is safe to rerun: it reports an existing completed snapshot and never
overwrites it. Download the lightweight index for WRDS scoping with:

```bash
modal volume get nlp-project-data \
  /raw/huggingface/f3ded372da8d/call_index.parquet \
  data/interim/call_index.parquet
```

## WRDS extraction

With a working local `.pgpass`, download the scoped CRSP CIZ snapshot locally:

```bash
make download-wrds
```

The extractor uses current CIZ tables, maps transcript tickers to PERMNO, requests
only the mapped securities and necessary event-history buffer, and writes checksummed
Parquet files under the Git-ignored `data/raw/wrds/` directory. It never records the
WRDS username or credentials. Do not upload the raw extract to Modal until the
applicable CMU/WRDS/CRSP agreement has been checked for private-cloud storage.

The current validated snapshot is `data/raw/wrds/crsp-ciz-20261209-v3`. If raw
private-cloud storage is not permitted, retain this snapshot locally and upload only
the derived call-level event outcomes produced later in the pipeline.

## Reproducing the report

After the WRDS snapshot and the Hugging Face cache are in place, the full pipeline is:

```bash
python scripts/prepare_text.py            # Q&A split, call index, validation sample
python scripts/build_dataset.py \
  --wrds-dir data/raw/wrds/crsp-ciz-20261209-v3   # CRSP event outcomes and model table
python scripts/build_text_features.py     # count matrix, TF-IDF inputs, text stats
python scripts/run_topic_grid.py          # NMF grid over K (Modal)
python scripts/fit_topics.py --k 10       # topics, prevalence, summary
modal run --detach -m nlp_project.modal_apps.embed_calls --docs-per-task 24
modal volume get nlp-project-model-cache finbert/finbert_features.npz \
  data/processed/finbert_features.npz     # FinBERT features
python scripts/run_experiments.py --n-topics 10
python scripts/build_report_outputs.py --k 10
cd reports/report && tectonic report.tex
```

`run_experiments.py` fits every learned transform (vocabulary, IDF, NMF, scaling,
hyperparameters) inside each chronological fold; `tests/test_leakage.py` checks this.
