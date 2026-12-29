"""Masks used for golden files: fixed reference images every backend must reproduce."""

import numpy as np

from .mask import contact_array, l_shape, lines_spaces

GOLDEN_DX = 8.0  # nm


def golden_masks() -> dict[str, np.ndarray]:
    """name -> mask. Simulated with default optics and source (sigma 0.5)."""
    dx = GOLDEN_DX
    return {
        "lines160": lines_spaces(320, dx, pitch=160),
        "contacts": contact_array(256, dx, size=96, pitch=256),
        "lshape": l_shape(256, dx, width=80, arm=1200),
    }
