"""Resist model: constant threshold."""

import numpy as np

DEFAULT_THRESHOLD = 0.3


def printed(intensity: np.ndarray, threshold: float = DEFAULT_THRESHOLD,
            dose: float = 1.0) -> np.ndarray:
    """True where the resist gets enough light to print: dose * I >= threshold."""
    return dose * np.asarray(intensity) >= threshold
