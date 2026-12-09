"""Random-state controls shared across local and remote execution."""

from __future__ import annotations

import os
import random
from typing import Any

import numpy as np


def seed_everything(seed: int, *, include_torch: bool = False) -> dict[str, Any]:
    """Seed supported random number generators and return the applied state."""
    if seed < 0:
        raise ValueError("seed must be non-negative")

    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    state: dict[str, Any] = {"python": seed, "numpy": seed}

    if include_torch:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        state["torch"] = seed
    return state
