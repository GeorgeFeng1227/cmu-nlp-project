"""Chronological outer folds and the inner validation split used for tuning."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

FIRST_MODEL_YEAR = 2018


@dataclass(frozen=True)
class Fold:
    name: str
    train_years: tuple[int, int]
    test_years: tuple[int, int]

    def masks(self, years: pd.Series) -> tuple[np.ndarray, np.ndarray]:
        train = years.between(*self.train_years).to_numpy()
        test = years.between(*self.test_years).to_numpy()
        return train, test

    def inner(self) -> Fold:
        """Hold out the last training year to choose hyperparameters."""
        start, end = self.train_years
        return Fold(f"{self.name}_inner", (start, end - 1), (end, end))


def outer_folds(splits_config: dict) -> list[Fold]:
    folds = []
    for fold in splits_config["development_folds"]:
        train_end = pd.Timestamp(fold["train_end"]).year
        test = pd.Timestamp(fold["validation_start"]).year
        folds.append(Fold(fold["name"], (FIRST_MODEL_YEAR, train_end), (test, test)))
    holdout = splits_config["final_holdout"]
    start, end = pd.Timestamp(holdout["start"]).year, pd.Timestamp(holdout["end"]).year
    folds.append(Fold("holdout", (FIRST_MODEL_YEAR, start - 1), (start, end)))
    return folds
