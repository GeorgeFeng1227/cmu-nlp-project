import random

import numpy as np
import pytest

from nlp_project.reproducibility import seed_everything


def test_seed_everything_is_repeatable() -> None:
    seed_everything(42)
    first = (random.random(), np.random.random())
    seed_everything(42)
    second = (random.random(), np.random.random())
    assert first == second


def test_negative_seed_is_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        seed_everything(-1)
