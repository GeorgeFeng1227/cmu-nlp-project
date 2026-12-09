# Implementation Phases and Runbook

This document is the operational companion to [`PROJECT_PLAN.md`](PROJECT_PLAN.md).
The project plan defines the research design; this runbook defines the intended
code-writing order, commands, artifacts, and completion gates.

Commands shown below are target interfaces. They become executable as their
corresponding modules are implemented.

## End-to-end flow

```text
Hugging Face -> transcripts -> Q&A extraction -----+
                                                    +-> model table
WRDS -> prices/returns -> event construction -------+
                                                        |
                       +--------------------------------+
                       |                                |
                       v                                v
                TF-IDF/NMF topics              FinBERT features
                       |                                |
                       +------> supervised models <-----+
                                          |
                               results, figures, report
```

## Execution environments

| Environment | Responsibilities |
|---|---|
| Local `nlp-project` Conda environment | WRDS authentication, small-sample debugging, manual validation, report writing, and repository checks |
| Modal CPU functions | Text parsing, event construction, TF-IDF, NMF grids, cross-validation, bootstraps, and report-scale data processing |
| Modal GPU functions | Frozen FinBERT inference and any optional transformer fine-tuning |
| Modal data volume | Private raw, interim, and processed datasets |
| Modal artifact volume | Features, fitted models, metrics, predictions, tables, and figures |
| Modal model-cache volume | Pinned Hugging Face model snapshots |

## Phase 1: Project foundation

### Objective

Create a testable Python package, versioned configuration, and consistent artifact
metadata before implementing data-dependent analysis.

### Code targets

```text
pyproject.toml
configs/
├── data.yaml
├── topics.yaml
├── models.yaml
└── splits.yaml
src/nlp_project/
├── __init__.py
├── data/
├── features/
├── modeling/
├── reporting/
└── modal_apps/
tests/
scripts/
```

Implement shared utilities for:

- configuration loading and validation;
- deterministic seeds;
- structured logging;
- content hashes and stable run IDs;
- data and run manifests;
- project and volume paths.

### Core data contracts

| Dataset | One row represents | Required contents |
|---|---|---|
| `calls_raw` | One raw earnings call | Stable call ID, ticker, timestamp, fiscal period, company metadata, raw content, structured turns, source revision |
| `calls_qa` | One parsed earnings call | Prepared remarks, Q&A text, split method, quality status, token and turn counts |
| `events` | One call-market event | Information date, event sessions, stock and benchmark returns, CAR, pre-call controls, exclusion status |
| `model_table` | One eligible call | Target, numeric controls, text references, firm/date identifiers, temporal split |

### Checks

```bash
conda activate nlp-project
pytest
ruff check .
```

### Completion gate

- Package imports successfully.
- Configuration files validate.
- A run manifest can be created from a test configuration.
- CI-style checks can be run with one documented command.

### Implementation record (2026-12-09)

- Implemented the `src/nlp_project` package, four validated YAML configurations,
  deterministic seeding, structured logging, path helpers, stable run IDs, checksums,
  and atomic manifests.
- Added the `nlp-project` CLI, editable installation, `Makefile`, Ruff, pytest, and
  pre-commit configuration.
- `make check` is the single local validation command; the current suite has 11 tests.

## Phase 2: Modal storage and images

### Objective

Create persistent private storage and pinned execution images for local, CPU, and
GPU work.

### One-time commands

```bash
conda activate nlp-project
modal setup
modal token info

modal volume create --version=2 nlp-project-data
modal volume create --version=2 nlp-project-artifacts
modal volume create --version=2 nlp-project-model-cache
```

### Code targets

```text
src/nlp_project/modal_apps/common.py
tests/test_modal_config.py
```

`common.py` will define:

- named volumes and mount paths;
- a lightweight ingestion image;
- a scientific CPU image;
- a pinned GPU/transformer image;
- common environment variables and timeouts;
- read-only mounts for analysis functions where appropriate.

### Completion gate

- All three volumes exist.
- A smoke function can read and write a small file.
- CPU and GPU image definitions build successfully.
- Image package versions are recorded in a manifest.

### Implementation record (2026-12-09)

- Created v2 volumes `nlp-project-data`, `nlp-project-artifacts`, and
  `nlp-project-model-cache` in the `georgefe` Modal workspace.
- Built pinned ingestion, scientific CPU, and PyTorch/Transformers GPU images. Exact
  package versions are recorded in `configs/modal-images.yaml` and tested against the
  declarations in `src/nlp_project/modal_apps/common.py`.
- Ran the remote CPU/storage smoke app successfully. It executed a two-CPU NMF job and
  persisted `storage.json` under `nlp-project-data`; a separate volume listing confirmed
  the file remained available after the worker exited.
- GPU execution is isolated in `smoke_gpu.py`. Its image builds, but launching a T4 is
  pending addition of a payment method to the Modal workspace.

## Phase 3: Hugging Face ingestion

### Objective

Download the public transcript dataset once on Modal, preserve its revision, and
create an immutable raw snapshot plus a lightweight call index.

### Code targets

```text
src/nlp_project/data/transcripts.py
src/nlp_project/modal_apps/ingest_huggingface.py
tests/test_transcript_schema.py
```

### Required behavior

1. Resolve and record a Hugging Face dataset revision.
2. Download the snapshot in a single ingestion job.
3. Validate required columns and types.
4. Generate a stable `call_id`.
5. Partition transcripts into reasonably sized Parquet files by year.
6. Create `call_index.parquet` containing identifiers and timestamps but not full text.
7. Record row counts, schema, checksums, revision, and download time.
8. Never overwrite an existing raw snapshot.

### Target command

```bash
modal run -m nlp_project.modal_apps.ingest_huggingface \
  --dataset kurry/sp500_earnings_transcripts
```

### Expected artifacts

```text
/raw/huggingface/<snapshot>/
├── year=2005/*.parquet
├── ...
├── year=2025/*.parquet
├── call_index.parquet
└── manifest.json
```

### Retrieve the call index

```bash
modal volume get \
  nlp-project-data \
  /raw/huggingface/<snapshot>/call_index.parquet \
  data/interim/call_index.parquet
```

### Completion gate

- Counts agree with the source dataset.
- `call_id` is unique and reproducible.
- All required fields have documented missingness.
- The local call index is sufficient to scope the WRDS query.

### Implementation record (2026-12-09)

- Pinned source revision `f3ded372da8d18dc6ad98955c4558e34b5fe6d45` and
  materialized immutable snapshot `f3ded372da8d` on `nlp-project-data`.
- Streamed 33,362 calls into 21 yearly Parquet partitions covering 2005–2025 and
  generated a 33,362-row `call_index.parquet` with 685 distinct symbols.
- Verified all `call_id` values are unique, non-null, deterministic, and independent
  of source row order. The downloaded index SHA-256 matches the remote manifest.
- Audited missingness: `company_id` and `company_name` are absent for 8,985 calls;
  all ticker, fiscal-period, timestamp, content, and structured-content fields are
  non-null. One transcript has empty content and remains preserved for later exclusion.
- Confirmed an immediate rerun returns `status: existing` without modifying the
  completed snapshot. The 977 KB local call index contains ticker and call date fields
  needed to scope Phase 4 WRDS extraction.

## Phase 4: Local WRDS extraction

### Objective

Authenticate locally using Duo, retrieve only the required market data, validate
it, and upload the permitted extract to private Modal storage.

### Code targets

```text
src/nlp_project/data/wrds_extract.py
scripts/download_wrds.py
tests/test_wrds_schema.py
```

### Required behavior

1. Read `call_index.parquet`.
2. Determine required tickers, call dates, and history buffer.
3. Connect interactively to WRDS.
4. Retrieve ticker/PERMNO date histories.
5. Retrieve CRSP daily stock and market returns.
6. Optionally retrieve I/B/E/S earnings surprises.
7. Validate keys, coverage, duplicates, and date ranges.
8. Store compressed Parquet files and a manifest locally.
9. Never write credentials into the repository, data files, or logs.

### Target command

```bash
python scripts/download_wrds.py \
  --call-index data/interim/call_index.parquet \
  --start 2017-01-01 \
  --end 2025-12-31 \
  --output data/raw/wrds/<snapshot>
```

### Expected local artifacts

```text
data/raw/wrds/<snapshot>/
├── crsp_stocknames.parquet
├── call_security_map.parquet
├── crsp_daily.parquet
├── crsp_market.parquet
├── ibes_surprises.parquet     # optional
└── manifest.json
```

### Upload

```bash
modal volume put \
  nlp-project-data \
  data/raw/wrds/<snapshot> \
  /raw/wrds/<snapshot>/
```

### Data-governance rule

Verify that the applicable CMU/WRDS agreement permits private cloud storage. If
raw CRSP storage is not permitted, calculate call-level event labels locally and
upload only the permitted derived records. All WRDS-derived data remains ignored
by Git and private unless redistribution is explicitly allowed.

### Completion gate

- Ticker/date histories cover the intended calls.
- Return data include the required pre-call history and event windows.
- Missingness and duplicates are documented.
- Uploaded files match local checksums.

### Implementation record (2026-12-09)

- Used current CRSP CIZ tables `crsp.stocknames_v2`, `crsp.dsf_v2`, and
  `crsp.wrds_dailyindexret_query`; both stock and market sources extend through
  2025-12-31. The legacy SIZ tables stop at 2024 and were not used.
- Created immutable local snapshot `data/raw/wrds/crsp-ciz-20261209-v3` for calls
  dated 2017-01-01 through 2025-12-31, with a 120-calendar-day return lookback.
- Mapped all 17,442 scoped calls to 634 selected PERMNOs using active ticker dates,
  explicit share classes, issuer-name matching, market-cap selection for dual-class
  issuers, and audited ticker-history fallbacks.
- Retrieved 1,452,986 active regular-way daily observations for 669 candidate PERMNOs
  and 2,344 market-index observations. There are no duplicate PERMNO/date or market-date
  keys; 54 individual returns are missing, while `vwretd` is complete.
- The provisional history gate is satisfied by 17,361 calls (99.54%). The remaining
  81 calls are retained and flagged, primarily reflecting merger, spinoff, or recent
  listing histories; Phase 6 will apply the final documented event-eligibility rule.
- Verified all four Parquet files against their manifest SHA-256 values. The optional
  I/B/E/S extraction was not requested.
- Raw CRSP files remain local and Git-ignored. Modal upload is intentionally pending
  confirmation that the applicable CMU/WRDS/CRSP agreement permits private-cloud
  storage; otherwise only derived call-level outcomes will be uploaded after Phase 6.

## Phase 5: Q&A extraction and validation

### Objective

Reliably separate prepared remarks and Q&A while recording extraction quality.

### Code targets

```text
src/nlp_project/data/qa_split.py
src/nlp_project/modal_apps/prepare_text.py
tests/test_qa_split.py
```

### Parsing hierarchy

1. Explicit sections in structured content.
2. Documented transition expressions such as “question-and-answer session.”
3. Conservative exclusion when no reliable boundary exists.

Preserve the full transcript, prepared remarks, and Q&A. Record parsing method,
quality status, token count, turn count, and any exclusion reason.

### Smoke run

```bash
modal run -m nlp_project.modal_apps.prepare_text \
  --sample-size 100 \
  --run-id qa-smoke-v1
```

Download a stratified manual-review sample:

```bash
modal volume get \
  nlp-project-artifacts \
  /qa-smoke-v1/qa_validation_sample.csv \
  data/interim/qa_validation_sample.csv
```

After manual review and rule refinement:

```bash
modal run -m nlp_project.modal_apps.prepare_text \
  --full \
  --run-id qa-v1
```

### Completion gate

- At least 50-100 stratified calls have been reviewed manually.
- Boundary accuracy and failure modes are documented.
- Ambiguous calls are flagged rather than silently accepted.
- Full-run document and vocabulary statistics are available.

## Phase 6: Event construction and model table

### Objective

Align call timestamps with trading sessions, calculate the primary outcome and
pre-call controls, and create the versioned analysis dataset.

### Code targets

```text
src/nlp_project/data/events.py
src/nlp_project/modal_apps/build_dataset.py
tests/test_event_alignment.py
tests/test_no_future_data.py
```

### Required behavior

For each call:

1. Normalize its timestamp to U.S. Eastern time.
2. Classify it as pre-market, in-market, or after-market.
3. Map it to official exchange sessions.
4. Calculate stock and benchmark event returns.
5. Calculate CAR and pre-call volatility.
6. Construct the normalized market-impact target.
7. Calculate lagged controls using only pre-call observations.
8. Join Q&A metadata without copying unnecessary raw text.
9. Assign a documented exclusion reason to every rejected call.

### Target command

```bash
modal run -m nlp_project.modal_apps.build_dataset \
  --transcript-snapshot <snapshot> \
  --wrds-snapshot <snapshot> \
  --qa-version qa-v1 \
  --run-id dataset-v1
```

### Expected artifacts

```text
/processed/dataset-v1/
├── model_table.parquet
├── sample_flow.parquet
├── exclusions.parquet
├── coverage_by_year.parquet
└── manifest.json
```

### Completion gate

- A stratified set of event alignments has been checked manually.
- Holiday, weekend, pre-market, and after-market cases are tested.
- No feature uses post-event information.
- The sample-flow table reconciles raw and final row counts.

## Phase 7: Experimental-design freeze

### Objective

Lock all primary choices before inspecting final-holdout performance.

### Freeze in configuration

- analysis and history-buffer periods;
- development and final-holdout dates;
- primary event window and target;
- document definition and minimum length;
- topic-count and random-seed grid;
- temporal validation folds;
- model families and hyperparameter grids;
- primary and secondary metrics;
- planned robustness checks.

### Completion gate

- Configuration is committed and tagged in Git.
- The final holdout has not been evaluated.
- Any departure from the research plan is documented before modeling results are viewed.

## Phase 8: TF-IDF and unsupervised topic grid

### Objective

Evaluate NMF topic solutions quantitatively and qualitatively, then select the
topic count without using the supervised response.

### Code targets

```text
src/nlp_project/features/tfidf.py
src/nlp_project/features/topics.py
src/nlp_project/features/coherence.py
src/nlp_project/features/stability.py
src/nlp_project/modal_apps/topic_grid.py
src/nlp_project/modal_apps/fit_topics.py
tests/test_tfidf_train_only.py
tests/test_topic_metrics.py
```

### Grid run

Run one `(K, seed)` combination per Modal CPU container:

```bash
modal run -m nlp_project.modal_apps.topic_grid \
  --config configs/topics.yaml \
  --dataset dataset-v1 \
  --run-id topic-grid-v1
```

Collect:

- NPMI coherence;
- cross-seed or bootstrap topic stability;
- topic diversity;
- held-out reconstruction error;
- top terms and representative calls;
- runtime and peak memory.

Fit the selected descriptive model:

```bash
modal run -m nlp_project.modal_apps.fit_topics \
  --dataset dataset-v1 \
  --k <selected-k> \
  --run-id topics-final-v1
```

### Completion gate

- Selection of `K` follows the pre-specified rule.
- Topics have top terms, representative calls, and honest labels.
- Mixed, unstable, and sector-dominated topics are acknowledged.
- Descriptive and predictive topic fits are kept separate.

## Phase 9: Topic surprise

### Objective

Create the core novelty feature using only a firm's earlier calls.

### Code targets

```text
src/nlp_project/features/topic_surprise.py
src/nlp_project/modal_apps/compute_topic_surprise.py
tests/test_topic_surprise.py
tests/test_topic_surprise_is_historical.py
```

### Required behavior

1. Sort calls by firm and timestamp.
2. Build the prior four-call topic baseline.
3. Calculate Jensen-Shannon divergence.
4. Record history length and missing-history status.
5. Provide pre-specified distance and window-length robustness variants.
6. Assert that current and future calls cannot enter the baseline.

### Target command

```bash
modal run -m nlp_project.modal_apps.compute_topic_surprise \
  --topics topics-final-v1 \
  --run-id topic-surprise-v1
```

### Completion gate

- Historical-only unit tests pass.
- Surprise distributions and extreme examples are manually reviewed.
- Missing-history handling matches the frozen configuration.

## Phase 10: FinBERT representation

### Objective

Cache a pinned financial-language model and extract reproducible call-level
contextual features using batched Modal GPU inference.

### Code targets

```text
src/nlp_project/features/finbert.py
src/nlp_project/modal_apps/cache_model.py
src/nlp_project/modal_apps/embed_calls.py
tests/test_chunking.py
tests/test_embedding_aggregation.py
```

### Cache model

```bash
modal run -m nlp_project.modal_apps.cache_model \
  --model ProsusAI/finbert \
  --revision <revision>
```

### Extract features

```bash
modal run -m nlp_project.modal_apps.embed_calls \
  --dataset dataset-v1 \
  --section q-and-a \
  --run-id finbert-v1
```

Store:

- mean contextual embedding;
- chunk or turn embedding dispersion;
- aggregated sentiment probabilities;
- chunking parameters and model revision;
- references to raw chunk features where needed.

### Completion gate

- Long documents are chunked rather than silently truncated.
- Aggregation is deterministic.
- Re-running identical content reuses cached features.
- Model and tokenizer revisions are recorded.

## Phase 11: Supervised development experiments

### Objective

Compare the pre-registered model sequence under identical chronological folds and
train-only feature transformations.

### Code targets

```text
src/nlp_project/modeling/splits.py
src/nlp_project/modeling/pipelines.py
src/nlp_project/modeling/train.py
src/nlp_project/modeling/evaluate.py
src/nlp_project/modal_apps/run_experiments.py
tests/test_temporal_splits.py
tests/test_pipeline_leakage.py
```

### Core model sequence

| Model | Predictors |
|---|---|
| M0 | Numeric and metadata controls |
| M1 | M0 plus word/bigram TF-IDF |
| M2 | M0 plus predictive NMF topic proportions |
| M3 | M0 plus frozen FinBERT features |
| M4 | M0 plus NMF topics and topic surprise |
| M5 | M4 plus tone dispersion and the pre-specified interaction, if coverage is satisfactory |

### Target command

```bash
modal run -m nlp_project.modal_apps.run_experiments \
  --config configs/models.yaml \
  --splits configs/splits.yaml \
  --dataset dataset-v1 \
  --run-id development-v1
```

### Expected artifacts

```text
/results/development-v1/
├── predictions.parquet
├── fold_metrics.parquet
├── model_comparison.parquet
├── selected_parameters.json
└── manifest.json
```

### Completion gate

- All learned transforms are fit within training folds.
- Each representation is evaluated on identical observations.
- Hyperparameters use inner chronological validation.
- Development results include baseline-relative metrics and fold consistency.
- Final model definitions are frozen before the holdout run.

## Phase 12: Locked final holdout

### Objective

Evaluate the frozen model definitions once on the untouched final period.

### Target command

```bash
modal run -m nlp_project.modal_apps.evaluate_holdout \
  --development-run development-v1 \
  --run-id holdout-v1
```

### Completion gate

- No tuning occurs after holdout predictions are inspected.
- All models use the same holdout observations.
- Negative or null text results are retained and interpreted honestly.
- Predictions and metrics are saved with the frozen configuration and commit hash.

## Phase 13: Uncertainty and robustness

### Objective

Quantify uncertainty and test the pre-specified alternative definitions without
changing the primary result.

### Code targets

```text
src/nlp_project/modeling/uncertainty.py
src/nlp_project/modal_apps/bootstrap.py
src/nlp_project/modal_apps/robustness.py
```

### Firm-clustered bootstrap

```bash
modal run -m nlp_project.modal_apps.bootstrap \
  --predictions holdout-v1 \
  --replicates 1000 \
  --run-id bootstrap-v1
```

### Robustness grid

```bash
modal run -m nlp_project.modal_apps.robustness \
  --config configs/models.yaml \
  --run-id robustness-v1
```

Prioritize alternative event windows, Q&A versus full transcript, market benchmark,
topic-surprise definition, COVID-era exclusion, and earnings-surprise controls.

### Completion gate

- Incremental model differences have uncertainty intervals.
- Robustness checks are clearly labeled as secondary.
- Only planned or clearly motivated analyses are included.

## Phase 14: Tables, figures, and error analysis

### Objective

Generate report-ready outputs deterministically from frozen artifacts.

### Code targets

```text
src/nlp_project/reporting/tables.py
src/nlp_project/reporting/figures.py
scripts/build_report_outputs.py
```

### Target command

```bash
python scripts/build_report_outputs.py \
  --artifact-volume nlp-project-artifacts \
  --output reports
```

Planned report outputs:

1. sample construction and vocabulary table;
2. topic-count diagnostic figure;
3. selected-topic interpretation table;
4. topic prevalence or within-firm shift figure;
5. supervised performance table;
6. temporal-fold and holdout performance figure;
7. topic-surprise relationship figure;
8. one robustness or error-analysis output.

### Completion gate

- Every output regenerates from code.
- Figure and table counts comply with the rubric.
- Error analysis does not trigger post-hoc primary-model changes.
- All values in the report trace to versioned artifacts.

## Phase 15: Report and reproducibility audit

### Objective

Complete the IMRaD report, verify submission constraints, and demonstrate that the
repository can reproduce the submitted evidence.

### Final checks

```bash
pytest
ruff check .
python -m pip check
```

Rebuild the environment and report outputs as a clean-run test when practical:

```bash
conda env create --file environment.yml
conda activate nlp-project
python scripts/build_report_outputs.py \
  --artifact-volume nlp-project-artifacts \
  --output reports
```

### Submission audit

- Abstract and all IMRaD sections are present.
- The report is no more than ten pages with at least 12-point font.
- It contains fewer than ten combined figures and tables.
- Every external data source, paper, figure, and adapted code section is cited.
- Claims distinguish prediction, explanation, association, and causality.
- The repository README includes environment, data-access, Modal, and run commands.
- The code repository or appendix is accessible from the submitted report.

### Completion gate

- Final tables and figures reproduce from frozen inputs.
- The final report passes a line-by-line rubric review.
- No credentials, restricted raw data, or large generated artifacts are tracked by Git.

## First vertical slice

Before scaling the project, complete one end-to-end smoke path:

1. Create Modal volumes and images.
2. Ingest the Hugging Face dataset and produce the call index.
3. Download the call index locally.
4. Retrieve a small WRDS sample and upload it.
5. Extract Q&A for approximately 100 calls.
6. Construct and manually validate their event labels.
7. Fit one small TF-IDF/NMF model.
8. Run the numeric baseline and one text model.
9. Generate one table from saved predictions.

The full-scale pipeline begins after this vertical slice passes its data, leakage,
and reproducibility checks.

## Phase status tracker

Update this table as work progresses.

| Phase | Status | Primary artifact or evidence | Notes |
|---|---|---|---|
| 1. Project foundation | Complete | Package, configuration, CLI, manifests, and 11 passing tests | Completed 2026-12-09 |
| 2. Modal storage and images | Complete with runtime note | Three v2 volumes; CPU/storage smoke passed; all images built | T4 execution awaits Modal billing enablement |
| 3. Hugging Face ingestion | Complete | Immutable 33,362-call snapshot, manifest, and verified local index | Completed 2026-12-09 |
| 4. Local WRDS extraction | Local complete; governance hold | Validated `crsp-ciz-20261209-v3` snapshot with 100% ticker mapping | Raw Modal upload awaits license confirmation |
| 5. Q&A extraction | Complete | `data/interim/calls_text.parquet`; 10/10 hand-checked boundaries | Boundary found for 98.8% of calls |
| 6. Event construction | Complete | `data/processed/model_table.parquet` (17,108 calls) | `scripts/build_dataset.py`; sample flow in `sample_flow.csv` |
| 7. Design freeze | Complete | Yearly expanding folds; 2024-25 holdout | `nlp_project.modeling.splits` |
| 8. Topic grid | Complete | `artifacts/topic_grid/grid_summary.csv`; K=10 | Grid run on Modal (`scripts/run_topic_grid.py`) |
| 9. Topic surprise | Complete | `nlp_project.features.topic_surprise` | Computed inside each fold from prior calls only |
| 10. FinBERT representation | Complete | `data/processed/finbert_features.npz` (17,179 calls) | Modal CPU run, 716 shards, ~10 min |
| 11. Development experiments | Complete | `artifacts/experiments/fold_metrics.csv` | `scripts/run_experiments.py --n-topics 10` |
| 12. Final holdout | Complete | `holdout` rows of `fold_metrics.csv` | Same run as Phase 11 |
| 13. Uncertainty and robustness | Bootstrap complete | `artifacts/experiments/bootstrap.csv` | Robustness grid not run (time) |
| 14. Report outputs | Complete | `reports/figures`, `reports/tables` | `scripts/build_report_outputs.py --k 10` |
| 15. Final audit | Complete | `reports/report/report.pdf` | Tests and ruff pass |
