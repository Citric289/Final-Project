import random

import numpy as np

SEED = 123


def set_seed(seed: int = SEED) -> None:
    """Set the random seeds."""
    random.seed(seed)
    np.random.seed(seed)
