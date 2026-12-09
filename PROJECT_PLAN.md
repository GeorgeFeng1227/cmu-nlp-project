# NLP Final Project Plan

## Working title

**Questions That Move Markets: Topic Surprise in Earnings-Call Q&A and Post-Call Market Reactions**

## 1. Executive summary

This project studies whether the language used during earnings-call question-and-answer sessions helps explain the magnitude of the market's short-horizon reaction to the call.

The project has two linked components:

1. **Unsupervised task:** discover and evaluate economically meaningful topics in earnings-call Q&A using non-negative matrix factorization (NMF).
2. **Supervised task:** compare several text representations for predicting the magnitude of post-call abnormal returns, using leakage-safe temporal validation.

The main class-project novelty is a **within-firm topic-surprise measure**. For each call, its Q&A topic distribution will be compared with the firm's recent calls. This controls for persistent industry and firm language and asks whether an unusual shift in what analysts and management discuss is associated with a larger market reaction.

The project emphasizes methodological rigor, interpretability, and reproducibility. It does not require text to improve prediction. A carefully validated null result is acceptable and will be reported honestly.

## 2. Motivation

Earnings announcements contain structured numerical information and unstructured managerial communication. Prepared remarks are often scripted, while Q&A forces management to respond to issues selected by analysts. Changes in the subjects discussed, the dispersion of tone, or the contextual language of the answers may reveal uncertainty or information not summarized by the headline earnings number.

The central finance question is:

> Does Q&A language contain incremental information about the size of the market reaction to an earnings call, beyond simple market and document controls?

This is an explanatory and out-of-sample prediction exercise, not a causal study or a claim that the resulting model is a tradable strategy. Public transcripts may become available after part of the price response has already occurred.

Relevant starting references include:

- [Tips and Tells from Managers: How Analysts and the Market Read Between the Lines of Conference Calls](https://www.nber.org/papers/w20991)
- [FinBERT: A Large Language Model for Extracting Information from Financial Text](https://onlinelibrary.wiley.com/doi/10.1111/1911-3846.12832)
- [The Information Content of Tone Dispersion: Evidence from Earnings Conference Call Q&As](https://papers.ssrn.com/sol3/Delivery.cfm/6566038.pdf?abstractid=6566038&mirid=1)

## 3. Research questions and hypotheses

### RQ1: What topics appear in earnings-call Q&A?

- Are the topics economically coherent and stable across model initializations?
- Do Q&A topics capture information beyond broad industry identity?
- How does topic prevalence change over time and across market regimes?

### RQ2: Does Q&A text improve prediction of market-reaction magnitude?

Compare a non-text baseline with models using:

1. word and bigram TF-IDF;
2. NMF topic proportions;
3. frozen FinBERT-based contextual features;
4. a hybrid representation containing topic surprise and tone dispersion.

### RQ3: Is unusual discussion more informative than ordinary topic composition?

The primary novelty hypothesis is:

> Calls whose Q&A topic distribution differs substantially from the same firm's recent calls are followed by larger volatility-normalized abnormal returns.

### Pre-specified hypotheses

- **H1:** At least some NMF topics will be coherent and stable enough to support a defensible finance interpretation.
- **H2:** At least one text representation will reduce out-of-sample prediction error relative to the numeric baseline.
- **H3:** Within-firm topic surprise will add information beyond the current call's raw topic proportions.
- **H4, secondary:** The relationship between topic surprise and market-reaction magnitude will be stronger when Q&A tone dispersion is high.

H2-H4 may be rejected. The analysis and report must not redefine the main outcome or validation period after seeing results merely to obtain a positive finding.

## 4. Course-requirement and rubric mapping

| Requirement | Planned evidence |
|---|---|
| Finance relevance | Earnings calls are major corporate information events; the response is an abnormal equity-market reaction. |
| Clear document definition | One document is the concatenated Q&A portion of one earnings call. Full-call text is a robustness variant. |
| Data description | Report raw and final call counts, firms, date range, token-length distribution, exclusions, and vocabulary size. |
| Unsupervised method | NMF topic model on Q&A TF-IDF features. |
| Choice of topic count | Coherence, stability, diversity, held-out reconstruction, and interpretability evaluated over a fixed grid. |
| Supervised task | Predict continuous market-reaction magnitude; classify large reactions as a secondary robustness task. |
| Two or more text representations | TF-IDF, NMF topic proportions, and contextual FinBERT features. |
| Justification of representations | Lexical, low-dimensional thematic, and contextual semantic representations capture different language properties. |
| Appropriate evaluation | Locked temporal holdout plus expanding-window cross-validation; all learned transformations fit on training data only. |
| Leakage prevention | Event-time alignment, train-only vocabularies/topics/scalers, lagged controls, and prior-call-only topic baselines. |
| Unsupervised results | Topic-selection diagnostics, top terms, representative documents, prevalence, and economic interpretation. |
| Supervised results | Baseline-relative metrics, uncertainty intervals, fold results, ablations, and error analysis. |
| Discussion | Supported claims, null results, transcript-delay caveat, survivorship bias, measurement error, and future work. |
| Submission constraints | Ten pages maximum, 12-point minimum font, no more than nine combined figures/tables, documented repository. |

The Methods section receives the most rubric points, so definitions, data provenance, validation, and leakage controls must be written precisely.

## 5. Data

### 5.1 Transcript data

Primary source:

- [kurry/sp500_earnings_transcripts](https://huggingface.co/datasets/kurry/sp500_earnings_transcripts)

The dataset currently contains approximately 33,400 rows, with transcript dates ranging from 2005 to 2025. Useful fields include ticker, company, year, quarter, timestamp, raw content, and structured speaker turns.

Optional precomputed feature source:

- [kurry/sp500_tone_dataset](https://huggingface.co/datasets/kurry/sp500_tone_dataset)

This dataset contains a call-level `tone_dispersion` measure and matching identifiers. It may be used as a supplementary engineered feature after its construction and merge quality are documented. It will not be used as the supervised target.

### 5.2 Price and market data

Preferred hierarchy:

1. CRSP through WRDS, using adjusted daily returns and an appropriate value-weighted market return;
2. another reliable adjusted-price source with SPY as the benchmark;
3. Yahoo Finance only as a reproducible fallback, with caching and explicit missing-data checks.

Preferred quantitative control, if accessible without destabilizing the project:

- standardized unexpected earnings from I/B/E/S or an equivalent earnings-surprise field.

The project remains valid without earnings surprise, but conclusions must then say “incremental to pre-call market and document controls,” not “incremental to earnings fundamentals.”

### 5.3 Analysis period

Proposed periods:

- **History buffer:** 2017-2019, used to construct prior-call topic baselines and lagged features.
- **Development and cross-validation:** 2020-2023.
- **Locked final holdout:** 2024-2025, subject to data coverage and model-checkpoint timing.

The exact dates will be frozen after the data audit and before the main model comparison. If the final years have materially incomplete price or transcript coverage, use the latest complete calendar year as the holdout and document the decision.

### 5.4 Unit of observation

One observation is one firm earnings call with:

- a valid call timestamp;
- a reliably identified Q&A section;
- at least a pre-specified minimum number of Q&A tokens;
- sufficient price history to calculate lagged controls and the event response;
- no duplicate firm/date/call record.

One **text document** is the concatenation of the Q&A speaker turns for that call. The report will state this definition verbatim and report how many documents remain after each exclusion.

### 5.5 Q&A extraction

Extraction priority:

1. use explicit section markers in the raw or structured transcript;
2. detect operator transitions such as “question-and-answer session” with a documented regular expression;
3. validate a stratified manual sample across years and firms;
4. exclude calls for which the boundary is ambiguous rather than silently treating the full call as Q&A.

Prepared remarks and full-call text will be retained for robustness comparisons. Speaker-role classification into analysts and executives is optional and should be used only if it reaches high manual-validation accuracy.

### 5.6 Event-time alignment

Normalize timestamps to U.S. Eastern time and align them with the exchange calendar.

- **Before market open:** the first information-response interval begins at the previous close.
- **After market close:** the first response interval begins at that day's close.
- **During market hours:** exclude from the primary analysis or analyze separately.
- **Weekend or holiday timestamps:** map using the official trading calendar, not calendar-day arithmetic.

Manually verify at least 50 stratified events, including daylight-saving changes, holidays, pre-market calls, and after-market calls.

## 6. Outcomes and controls

### 6.1 Primary response

Let `CAR_[0,+1]` be the firm's cumulative return minus the benchmark cumulative return over the first complete post-call trading session or the pre-specified two-session event window.

The primary target is market-impact magnitude normalized by recent firm volatility:

\[
y_i = \log\left(1 + \frac{|CAR_{i,[0,+1]}|}{\sigma_{i,\text{pre}} + \epsilon}\right),
\]

where `sigma_pre` is calculated exclusively from returns observed before the call, for example the prior 60 trading days.

This outcome focuses on how strongly the market reacts, regardless of direction. It is more closely aligned with topic novelty and disagreement than raw signed returns.

### 6.2 Secondary outcomes

- signed `CAR_[0,+1]` regression;
- positive versus non-positive CAR classification;
- “large reaction” classification using a threshold determined only from each training fold;
- alternative event windows such as `[0]` and `[0,+2]`.

Only the primary outcome will drive the main conclusion. Secondary outcomes are robustness checks, not a search for a favorable label.

### 6.3 Numeric and metadata controls

Mandatory baseline controls:

- lagged 5-day firm return;
- pre-call 20- or 60-day realized volatility;
- market return over a pre-call window;
- transcript and Q&A length;
- call timing category;
- year and fiscal-quarter indicators;
- missing-history indicator when appropriate.

Preferred additions:

- earnings surprise;
- market capitalization or size bucket;
- sector indicator;
- recent trading volume or liquidity proxy.

Every feature must be available before or at the call. Post-event quantities cannot appear among the predictors.

## 7. Text preprocessing

Maintain two pipelines because sparse lexical models and contextual transformers require different preprocessing.

### 7.1 TF-IDF/NMF preprocessing

- lowercase text;
- tokenize words consistently;
- remove punctuation-only and numeric-only tokens, while testing whether meaningful financial-number placeholders help;
- remove standard English stop words and a documented earnings-call boilerplate list;
- preserve economically meaningful words such as `million`, `billion`, `margin`, and `guidance` unless ablation results justify otherwise;
- use unigrams and selected bigrams;
- set `min_df`, `max_df`, and `max_features` inside the training pipeline;
- consider lemmatization as a robustness choice, not an automatic improvement.

Do not remove words after inspecting their relationship with the response. Stop-word decisions should be based on semantic relevance and corpus frequency.

### 7.2 FinBERT preprocessing

- preserve normal casing and punctuation expected by the tokenizer;
- split Q&A into speaker turns or coherent token chunks;
- respect the model's token limit rather than truncating every call to its beginning;
- cache chunk-level outputs keyed by model version and text hash;
- aggregate chunk embeddings using length-weighted mean and dispersion statistics;
- separately aggregate positive, neutral, and negative probabilities if sentiment outputs are used.

The model will initially be frozen. Fine-tuning is a stretch experiment because the core comparison is about text representations, not maximizing a transformer benchmark.

## 8. Unsupervised learning task

### 8.1 Model

Fit NMF to the Q&A TF-IDF document-term matrix:

\[
X \approx WH,
\]

where rows of `W` are document-topic proportions and rows of `H` describe topic-term weights.

NMF is preferred for the primary topic model because:

- it operates naturally on the nonnegative TF-IDF representation;
- its additive components are usually interpretable;
- HW2 established a working baseline;
- it is directly covered by the course.

LDA may be included as a sensitivity analysis, but it should not displace careful evaluation of the main NMF model.

### 8.2 Topic-count selection

Evaluate a fixed grid such as:

```text
K = 5, 8, 10, 12, 15, 20, 25, 30
```

For each `K`, evaluate:

1. **Topic coherence:** NPMI or another lecture-covered coherence measure over the top terms.
2. **Stability:** match topics across seeds or bootstrap samples using cosine similarity and the Hungarian algorithm.
3. **Topic diversity:** fraction of unique terms among all topic top-term lists.
4. **Held-out reconstruction:** error on development documents transformed by a training-fitted NMF model.
5. **Interpretability:** blinded or rubric-based human review of top terms and representative calls.

Choose the smallest `K` on the coherence/stability/interpretability Pareto frontier. Do not select `K` using the supervised response.

### 8.3 Topic interpretation

For each selected topic, report:

- top weighted words and bigrams;
- the most representative calls;
- a short finance-grounded label;
- prevalence by year and, if available, sector;
- whether the topic mainly reflects industry identity, a cross-industry issue, or generic boilerplate.

Keep an “unclear/mixed” label when warranted instead of forcing every component into a polished narrative.

### 8.4 Descriptive versus predictive topic models

Two fits serve different purposes:

- **Descriptive model:** fit on the complete analysis corpus after the outcome design is locked, used for final topic interpretation.
- **Predictive model:** refit inside every training fold, used for honest supervised evaluation.

The report must not use full-corpus topic features in held-out supervised predictions.

## 9. Topic surprise: core novelty

Let `theta_i` be the normalized NMF topic vector for firm `f` at call `t`. Define the firm's historical topic baseline using only previous calls:

\[
\bar{\theta}_{f,t-1} = \frac{1}{L}\sum_{\ell=1}^{L}\theta_{f,t-\ell},
\]

where `L` is initially four prior calls.

Define topic surprise using Jensen-Shannon divergence:

\[
Surprise_{f,t} = JSD(\theta_{f,t}, \bar{\theta}_{f,t-1}).
\]

Why this is useful:

- raw NMF topics may mostly identify a firm's industry;
- comparison with the firm's own history removes much persistent vocabulary;
- unusual discussion is plausibly more informative than ordinary topic composition;
- the feature directly connects the unsupervised and supervised tasks.

Robustness variants:

- cosine distance instead of Jensen-Shannon divergence;
- previous one call versus trailing four-call mean;
- sector-history baseline when a firm lacks sufficient prior calls;
- topic-specific positive and negative deviations rather than a single scalar.

For the primary analysis, calls without sufficient history should either be excluded or receive an explicitly modeled missing-history indicator. Current or future calls must never contribute to the baseline.

## 10. Supervised learning task

### 10.1 Model families

Use a regularized linear model as the primary estimator for every representation. This keeps the comparison focused on representations and gives interpretable coefficients.

- Ridge or elastic-net regression for the continuous primary outcome.
- Logistic regression for the secondary classification outcome.
- Gradient boosting on low-dimensional features as an optional nonlinear robustness model.

### 10.2 Pre-registered model sequence

| ID | Predictors | Purpose |
|---|---|---|
| M0 | Numeric and metadata controls | No-text baseline |
| M1 | M0 + word/bigram TF-IDF | Sparse lexical representation |
| M2 | M0 + NMF topic proportions | Low-dimensional thematic representation |
| M3 | M0 + frozen FinBERT features | Contextual financial-language representation |
| M4 | M0 + NMF topics + topic surprise | Test the core novelty |
| M5 | M0 + NMF topics + surprise + tone dispersion + pre-specified interaction | Hybrid explanatory model |

M0-M4 form the core analysis. M5 is included only if tone-dispersion coverage and provenance are satisfactory.

### 10.3 Ablations

Pre-specified ablations:

- full transcript versus Q&A only;
- raw topic proportions versus topic surprise;
- TF-IDF unigrams versus unigrams plus bigrams;
- FinBERT mean embedding versus embedding plus dispersion statistics;
- with and without earnings surprise, if available.

Avoid a large unstructured model search. Every additional model should answer a specific methodological or finance question.

## 11. Validation and leakage prevention

### 11.1 Temporal evaluation

Use expanding-window validation for development:

```text
Train through 2020 -> validate 2021
Train through 2021 -> validate 2022
Train through 2022 -> validate 2023
```

After all feature definitions, model families, and hyperparameter grids are frozen, refit on the development period and evaluate once on the locked 2024-2025 holdout.

If coverage requires different dates, retain the same structure: multiple chronological development folds followed by one untouched final period.

### 11.2 Train-only transformations

Within every fold, fit only on training data:

- stop-word frequency decisions and vocabulary;
- TF-IDF weights;
- NMF components;
- scalers and dimensionality reduction;
- imputation rules;
- model hyperparameters;
- classification thresholds.

Frozen pretrained FinBERT weights may be used as a feature extractor, but the exact checkpoint, release timing, and limitation of pretrained knowledge will be disclosed.

### 11.3 Hyperparameter selection

Use an inner chronological split or nested time-series cross-validation for:

- regularization strength;
- elastic-net mixing parameter;
- sparse vocabulary settings;
- optional embedding dimensionality reduction;
- nonlinear model settings, if used.

The final holdout cannot be used to tune any of these choices.

### 11.4 Dependence and uncertainty

Calls from the same firm are not independent. Report uncertainty using at least one of:

- bootstrap resampling clustered by firm;
- firm-clustered regression standard errors for explanatory regressions;
- performance variation across chronological folds.

Compare models using paired prediction errors on the same held-out observations.

## 12. Evaluation metrics

### 12.1 Primary continuous task

Primary metric:

- mean absolute error on the volatility-normalized log impact target.

Secondary metrics:

- out-of-sample `R^2` relative to M0;
- root mean squared error;
- Spearman correlation between predicted and observed impact;
- top-versus-bottom predicted-impact portfolio spread as descriptive evidence, not a trading claim.

### 12.2 Classification robustness task

- ROC-AUC;
- precision-recall AUC for imbalanced large-reaction labels;
- balanced accuracy;
- log loss and calibration plot.

Accuracy alone is insufficient.

### 12.3 Incremental-value reporting

For every text model, report:

- absolute performance;
- change relative to M0;
- uncertainty interval for the change;
- fold-by-fold consistency;
- final-holdout performance;
- computational cost and representation dimension.

## 13. Error analysis and interpretation

Inspect the largest held-out errors without changing the primary model afterward.

Questions for error analysis:

- Are errors concentrated in particular years, sectors, or call-time categories?
- Are very short or extremely long Q&A sessions problematic?
- Does the model fail during macroeconomic shocks?
- Are topic-surprise errors driven by firms with limited history?
- Are high-impact events related to information outside the transcript?

Interpretability outputs:

- top positive and negative TF-IDF coefficients, with caution about correlated terms;
- topic coefficients and marginal relationships;
- representative high-surprise and low-surprise calls;
- topic-shift decompositions for selected calls;
- embedding-model interpretation limited to aggregate tone or similarity unless a validated attribution method is used.

## 14. Robustness checks

Prioritized checks:

1. alternative event windows;
2. Q&A versus full transcript;
3. alternative market benchmark;
4. topic-surprise distance and history length;
5. exclusion of calls during trading hours;
6. winsorization or robust loss for extreme market reactions;
7. with and without COVID-era observations;
8. sector-stratified results if sector metadata are reliable;
9. exclusion of the shortest Q&A documents;
10. earnings-surprise controls when available.

Only the most informative checks should appear in the main ten-page report. The remainder can be included in the repository or appendix.

## 15. Expected limitations

- Transcript availability may lag the actual call, so this is not necessarily a real-time trading strategy.
- Abnormal returns are noisy and reflect simultaneous non-call news.
- The transcript dataset may contain survivorship or coverage bias and should not automatically be described as historical S&P 500 membership.
- Q&A boundary and speaker-role extraction introduce measurement error.
- A frozen language model may contain pretraining knowledge unavailable at some historical dates.
- Topic labels require human interpretation and are not ground truth.
- NMF topic identities can vary with sample period and initialization.
- Daily returns are a coarse measurement of reactions to calls held at different times.
- Predictive associations do not establish that language causes market reactions.

These limitations should shape the claims, not be relegated to a generic final paragraph.

## 16. Report plan and visual budget

Target no more than eight combined figures and tables, leaving one slot for an unexpected essential result.

| Item | Type | Purpose |
|---|---|---|
| 1 | Table | Sample construction, document count, firms, vocabulary, and exclusions |
| 2 | Figure | Topic-count diagnostics: coherence, stability, diversity, and reconstruction |
| 3 | Table | Selected topics, top terms, labels, and representative calls |
| 4 | Figure | Topic prevalence or representative within-firm topic shifts over time |
| 5 | Table | Main supervised performance with baseline-relative changes and intervals |
| 6 | Figure | Chronological fold and final-holdout performance |
| 7 | Figure | Topic surprise versus normalized market reaction, with uncertainty |
| 8 | Table or figure | Focused robustness or error-analysis result |

Suggested page allocation:

- Abstract: 0.25-0.4 page
- Introduction: 1.0-1.25 pages
- Methods: 3.25-3.75 pages
- Results: 2.75-3.25 pages
- Discussion and limitations: 1.25-1.5 pages
- References and remaining material: fit within the ten-page total required by the course

The abstract should explicitly summarize the problem, data, methods, main quantitative result, and conclusion.

## 17. Repository and implementation design

Proposed structure:

```text
cmu-nlp-project/
├── PROJECT_PLAN.md
├── README.md
├── pyproject.toml
├── .gitignore
├── configs/
│   ├── data.yaml
│   ├── topics.yaml
│   └── models.yaml
├── data/
│   ├── raw/          # ignored; immutable downloaded snapshots
│   ├── interim/      # ignored; parsed calls and cached prices
│   └── processed/    # ignored; analysis-ready features/labels
├── src/
│   └── nlp_project/
│       ├── data/
│       │   ├── transcripts.py
│       │   ├── prices.py
│       │   ├── qa_split.py
│       │   └── events.py
│       ├── features/
│       │   ├── preprocess.py
│       │   ├── tfidf.py
│       │   ├── topics.py
│       │   ├── topic_surprise.py
│       │   └── finbert.py
│       ├── modeling/
│       │   ├── splits.py
│       │   ├── train.py
│       │   ├── evaluate.py
│       │   └── uncertainty.py
│       └── reporting/
│           ├── figures.py
│           └── tables.py
├── modal/
│   └── embed_calls.py
├── scripts/
│   ├── make_dataset.py
│   ├── fit_topics.py
│   ├── run_experiments.py
│   └── build_report_outputs.py
├── tests/
│   ├── test_qa_split.py
│   ├── test_event_alignment.py
│   ├── test_topic_surprise.py
│   └── test_no_future_data.py
├── notebooks/
│   ├── 01_data_audit.ipynb
│   ├── 02_topic_interpretation.ipynb
│   └── 03_error_analysis.ipynb
└── reports/
    ├── figures/
    ├── tables/
    └── report/
```

Core transformations and experiments belong in tested Python modules and scripts. Notebooks are for auditing, interpretation, and report exploration rather than the only executable implementation.

## 18. Modal compute plan

Use local computation for parsing, sparse TF-IDF, NMF prototypes, and tests. Use Modal for expensive, embarrassingly parallel work:

- batched FinBERT tokenization and inference on GPU;
- chunk-level embedding extraction;
- topic-model stability runs across seeds and `K` values;
- bootstrap evaluation;
- optional transformer fine-tuning after the core experiment is complete.

Modal jobs should:

- pin the container image and dependency versions;
- use deterministic seeds where supported;
- read immutable input snapshots;
- write versioned artifacts rather than overwrite results;
- cache embeddings by content hash and model revision;
- record model name, revision, parameters, runtime, and hardware;
- be resumable after interruption.

Do not recompute contextual embeddings inside every cross-validation fold. Extract frozen document features once, while ensuring that any learned aggregation, scaling, or dimensionality reduction is fit within folds.

## 19. Reproducibility and provenance

Every final result should be traceable to:

- a data snapshot identifier and download date;
- raw-to-processed row counts;
- a configuration file;
- a Git commit;
- a random seed;
- a model/checkpoint revision;
- a script command;
- a generated artifact with metadata.

Repository requirements:

- no raw licensed data or secrets in Git;
- `.env` and WRDS credentials ignored;
- source citations in README and report;
- comments or attribution for adapted code;
- environment lock file;
- one command or documented sequence to rebuild each final table and figure;
- a data dictionary and sample schema when raw data cannot be redistributed.

## 20. Quality gates

### Gate A: data integrity

- Q&A extraction manually validated.
- Event timestamps and market-session mapping manually validated.
- Duplicate and missing-data rules frozen.
- Sample-flow table generated automatically.

### Gate B: unsupervised validity

- `K` evaluated rather than asserted.
- Stability checked across seeds or bootstraps.
- Representative documents reviewed.
- Mixed or sector-only topics acknowledged.

### Gate C: supervised validity

- Final holdout untouched until design freeze.
- Every learned text transformation fit only on training data.
- Topic history uses only earlier calls.
- Metrics compared on identical held-out observations.
- Uncertainty reported for incremental performance.

### Gate D: reproducibility

- Clean-environment pipeline run succeeds.
- Tests for event alignment and future-data leakage pass.
- Final report outputs regenerate from scripts.
- README contains exact commands and data-access instructions.

### Gate E: report compliance

- Abstract and all IMRaD sections present.
- Every rubric item mapped to report text or an output.
- Ten-page and 12-point-font limits verified.
- Fewer than ten combined tables and figures.
- All external material cited.
- Code repository link is accessible and documented.

## 21. Failure and fallback rules

- If fewer than 80% of candidate calls have reliable Q&A boundaries, use full transcripts as the primary document and Q&A as a validated subset analysis.
- If price matching or event alignment has unacceptable missingness, narrow the date range or use a more reliable market-data source before changing the research question.
- If NMF topics are dominated by sectors, retain the honest finding and emphasize within-firm topic surprise; also test stronger domain stop words and sector-stratified interpretation using pre-specified rules.
- If topic stability is poor, reduce `K`, increase minimum document frequency, or use a consensus topic solution. Do not present unstable labels as substantive findings.
- If contextual embeddings add no value, report the result and compare their computational cost with simpler representations.
- If no text model beats the baseline, focus the Discussion on market efficiency, label noise, transcript timing, and the difference between interpretable themes and predictive value.
- If the earnings-call outcome pipeline is fundamentally infeasible, the approved backup is FOMC statements merged with the [San Francisco Fed U.S. Monetary Policy Event-Study Database](https://www.frbsf.org/research-and-insights/data-and-indicators/us-monetary-policy-event-study-database/). This pivot should happen only after documenting the blocking data issue.

## 22. Work phases

### Phase 1: repository and data contract

- Initialize the package, configuration, tests, and ignored data directories.
- Freeze schemas for transcripts, events, controls, and model-ready records.
- Download and fingerprint data snapshots.

### Phase 2: data audit and label construction

- Parse Q&A sections and validate them manually.
- Match prices and calculate event outcomes.
- Produce the sample-flow table and event-alignment tests.
- Freeze the analysis period and primary outcome.

### Phase 3: unsupervised analysis

- Build TF-IDF features.
- Run the `K`/seed grid.
- Select and interpret the descriptive topic model.
- Implement prior-call-only topic surprise.

### Phase 4: contextual representation

- Run frozen FinBERT inference on Modal.
- Cache and validate chunk-level and call-level features.
- Document compute and checkpoint provenance.

### Phase 5: supervised evaluation

- Run M0-M4 with nested chronological validation.
- Lock the final model settings.
- Evaluate once on the final holdout.
- Calculate clustered uncertainty and pre-specified ablations.

### Phase 6: interpretation and robustness

- Perform error analysis.
- Run prioritized robustness checks.
- Select only decision-relevant figures and tables for the report.

### Phase 7: report and reproducibility audit

- Draft Methods before interpreting final results.
- Complete IMRaD report and abstract.
- Rebuild all artifacts from a clean environment.
- Audit against the rubric and submission constraints.

## 23. Definition of done

The project is complete when:

1. the document, outcome, event window, and analysis sample are precisely defined;
2. topic count is selected with quantitative and qualitative evidence;
3. at least three text representations are evaluated against the same non-text baseline;
4. chronological validation and leakage tests are implemented;
5. topic surprise is computed using prior firm calls only;
6. final-holdout results include uncertainty and honest interpretation;
7. the report contains no unsupported causal or trading claims;
8. all rubric requirements and submission restrictions are explicitly satisfied;
9. the repository can regenerate the final tables and figures from documented commands.

## 24. Decisions to confirm before implementation

1. Which price source will be primary: CRSP/WRDS or a public adjusted-price source?
2. Is I/B/E/S or another earnings-surprise source readily available?
3. Should the primary modeling period be 2020-2025, or should it be extended earlier for a larger sample?
4. Should the final report emphasize prediction of market-impact magnitude, with return direction only as robustness?
5. Which team member owns data validation, unsupervised modeling, supervised evaluation, and report integration?

Unless these answers materially change feasibility, the default choices in this document should be used so implementation can proceed without repeated redesign.
