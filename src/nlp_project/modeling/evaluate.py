"""Out-of-sample metrics and firm-clustered bootstrap intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def regression_metrics(y: np.ndarray, pred: np.ndarray, train_mean: float) -> dict[str, float]:
    sse = float(np.sum((y - pred) ** 2))
    sst = float(np.sum((y - train_mean) ** 2))
    return {
        "mae": float(np.mean(np.abs(y - pred))),
        "rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
        "r2_oos": 1.0 - sse / sst,
        "spearman": float(spearmanr(y, pred).statistic),
    }


def clustered_bootstrap_delta(
    frame: pd.DataFrame,
    model: str,
    baseline: str = "M0",
    *,
    replicates: int = 1000,
    seed: int = 42,
) -> dict[str, float]:
    """Bootstrap the change in MAE and R^2_oos versus the baseline, resampling firms.

    ``frame`` holds one row per (call, model) with columns permno, call_id, model,
    y, pred, train_mean.
    """
    wide = frame.pivot_table(
        index=["call_id", "permno", "y", "train_mean"], columns="model", values="pred"
    )
    wide = wide.reset_index()
    y = wide["y"].to_numpy()
    mu = wide["train_mean"].to_numpy()
    err_m = wide[model].to_numpy() - y
    err_b = wide[baseline].to_numpy() - y
    firms = wide["permno"].to_numpy()
    unique, inverse = np.unique(firms, return_inverse=True)
    groups = [np.flatnonzero(inverse == g) for g in range(len(unique))]

    def stats(idx: np.ndarray) -> tuple[float, float]:
        d_mae = np.mean(np.abs(err_m[idx])) - np.mean(np.abs(err_b[idx]))
        sst = np.sum((y[idx] - mu[idx]) ** 2)
        d_r2 = (np.sum(err_b[idx] ** 2) - np.sum(err_m[idx] ** 2)) / sst
        return d_mae, d_r2

    point = stats(np.arange(len(y)))
    rng = np.random.default_rng(seed)
    draws = np.empty((replicates, 2))
    for b in range(replicates):
        picked = rng.integers(0, len(groups), len(groups))
        draws[b] = stats(np.concatenate([groups[g] for g in picked]))
    low, high = np.percentile(draws, [2.5, 97.5], axis=0)
    return {
        "delta_mae": point[0],
        "delta_mae_low": low[0],
        "delta_mae_high": high[0],
        "delta_r2": point[1],
        "delta_r2_low": low[1],
        "delta_r2_high": high[1],
        "p_mae_not_better": float(np.mean(draws[:, 0] >= 0)),
    }
