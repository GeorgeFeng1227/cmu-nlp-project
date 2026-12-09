"""Fold-specific feature blocks; every learned transform is fit on training rows only."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import sparse

from nlp_project.features.text import TrainOnlyTfidf
from nlp_project.features.topic_surprise import topic_surprise
from nlp_project.features.topics import fit_nmf, topic_proportions

NUMERIC_CONTROLS = [
    "prior_impact",
    "log_sigma_pre",
    "lag_car_5",
    "abs_lag_car_5",
    "mkt_ret_5",
    "mkt_vol_20",
    "log_mcap",
    "log_qa_words",
    "log_prepared_words",
    "log_qa_turns",
]
CATEGORICAL_CONTROLS = ["fiscal_quarter", "sector"]


def _standardize(train: np.ndarray, other: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.nanmean(train, axis=0)
    std = np.nanstd(train, axis=0)
    std = np.where(std > 0, std, 1.0)
    train = np.where(np.isnan(train), mean, train)
    other = np.where(np.isnan(other), mean, other)
    return (train - mean) / std, (other - mean) / std


@dataclass
class FoldFeatures:
    """Feature blocks for one (train, evaluation) split of the model table."""

    blocks: dict[str, tuple[np.ndarray | sparse.csr_matrix, np.ndarray | sparse.csr_matrix]]
    extras: dict[str, object] = field(default_factory=dict)


def prepare_table(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table["log_sigma_pre"] = np.log(table["sigma_pre"])
    table["log_qa_turns"] = np.log1p(table["qa_turns"])
    return table


def build_fold_features(
    table: pd.DataFrame,
    counts: sparse.csr_matrix,
    finbert: np.ndarray | None,
    train: np.ndarray,
    evaluate: np.ndarray,
    *,
    tfidf_params: dict,
    n_topics: int,
    seed: int,
) -> FoldFeatures:
    blocks: dict[str, tuple] = {}

    numeric = table[NUMERIC_CONTROLS].to_numpy(dtype=float)
    indicator = table[["prior_impact"]].isna().to_numpy(dtype=float)
    num_tr, num_ev = _standardize(numeric[train], numeric[evaluate])
    dummies = pd.get_dummies(table[CATEGORICAL_CONTROLS].astype(str), drop_first=True)
    dummies = dummies.loc[:, dummies[train].any(axis=0)].to_numpy(dtype=float)
    blocks["controls"] = (
        np.hstack([num_tr, indicator[train], dummies[train]]),
        np.hstack([num_ev, indicator[evaluate], dummies[evaluate]]),
    )

    tfidf = TrainOnlyTfidf(**tfidf_params).fit(counts, np.flatnonzero(train))
    x_all = tfidf.transform(counts)
    blocks["tfidf"] = (x_all[train], x_all[evaluate])

    nmf = fit_nmf(x_all[train], n_topics, seed)
    theta = topic_proportions(nmf.transform(x_all))
    blocks["topics"] = _standardize(theta[train], theta[evaluate])

    surprise = topic_surprise(table[["permno", "event_date"]], theta)
    has_history = surprise["topic_surprise"].notna().to_numpy()
    s_raw = surprise["topic_surprise"].to_numpy()[:, None]
    s_tr, s_ev = _standardize(s_raw[train], s_raw[evaluate])
    blocks["surprise"] = (
        np.hstack([s_tr, (~has_history[train]).astype(float)[:, None]]),
        np.hstack([s_ev, (~has_history[evaluate]).astype(float)[:, None]]),
    )

    tone = table[["tone_dispersion"]].to_numpy(dtype=float)
    t_tr, t_ev = _standardize(tone[train], tone[evaluate])
    blocks["tone"] = (
        np.hstack([t_tr, np.isnan(tone[train]).astype(float), t_tr * s_tr]),
        np.hstack([t_ev, np.isnan(tone[evaluate]).astype(float), t_ev * s_ev]),
    )

    if finbert is not None:
        blocks["finbert"] = _standardize(finbert[train], finbert[evaluate])

    return FoldFeatures(
        blocks=blocks,
        extras={
            "tfidf": tfidf,
            "nmf": nmf,
            "theta": theta,
            "surprise": surprise,
        },
    )


def design(
    features: FoldFeatures, block_names: list[str], scale: float
) -> tuple[np.ndarray | sparse.csr_matrix, np.ndarray | sparse.csr_matrix]:
    """Stack blocks; text blocks are multiplied by ``scale`` (a relative penalty)."""
    parts_tr, parts_ev = [], []
    for name in block_names:
        tr, ev = features.blocks[name]
        factor = 1.0 if name == "controls" else scale
        parts_tr.append(tr * factor)
        parts_ev.append(ev * factor)
    if any(sparse.issparse(p) for p in parts_tr):
        return sparse.hstack(parts_tr).tocsr(), sparse.hstack(parts_ev).tocsr()
    return np.hstack(parts_tr), np.hstack(parts_ev)
