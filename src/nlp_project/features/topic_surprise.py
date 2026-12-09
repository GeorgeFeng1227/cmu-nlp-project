"""Within-firm topic surprise computed from a firm's earlier calls only."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon


def topic_surprise(
    keys: pd.DataFrame,
    theta: np.ndarray,
    *,
    history: int = 4,
    min_history: int = 2,
) -> pd.DataFrame:
    """Jensen-Shannon divergence between each call and the mean of its prior calls.

    ``keys`` must contain ``permno`` and ``event_date`` aligned row-for-row with
    ``theta``. The current call and all later calls are excluded from its baseline.
    """
    if len(keys) != len(theta):
        raise ValueError("keys and theta must have the same number of rows")
    surprise = np.full(len(keys), np.nan)
    history_count = np.zeros(len(keys), dtype=int)
    frame = keys[["permno", "event_date"]].reset_index(drop=True)
    for _, rows in frame.groupby("permno"):
        order = rows.sort_values("event_date").index.to_numpy()
        for position, row in enumerate(order):
            prior = order[max(0, position - history) : position]
            history_count[row] = len(prior)
            if len(prior) < min_history:
                continue
            baseline = theta[prior].mean(axis=0)
            surprise[row] = jensenshannon(theta[row], baseline, base=2) ** 2
    return pd.DataFrame({"topic_surprise": surprise, "surprise_history": history_count})
