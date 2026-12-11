"""Utility helpers for the project."""
import random

import numpy as np

SEED = 123


def set_seed(seed: int = SEED) -> None:
    """Seed Python's and NumPy's random number generators for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
