"""Small numerical helpers used by fitness calculations."""

import numpy as np


def squash(value, factor) -> float:
    """
    Squash 'value' using tanh(value/factor) and scale it back by 'factor'.
    """
    y = np.tanh(value / factor) * factor
    return float(y)
