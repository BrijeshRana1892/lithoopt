"""Aerial image by Abbe's method: one coherent image per source point, intensities added."""

import numpy as np

from .pupil import DEFAULT_OPTICS, Optics, frequency_grid, pupil
from .source import conventional


def aerial_image(mask: np.ndarray, dx: float, optics: Optics = DEFAULT_OPTICS,
                 source: np.ndarray | None = None) -> np.ndarray:
    """Light intensity on the wafer for a mask.

    mask:   2D array, 1 = clear, 0 = chrome. dx: pixel size in nm.
    source: (K, 2) array of source points in sigma units; default conventional sigma 0.5.
    Returns a 2D intensity array, normalized so a fully clear mask gives 1.0.
    """
    mask = np.asarray(mask, dtype=float)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    if source is None:
        source = conventional(0.5)

    fx, fy = frequency_grid(mask.shape, dx)
    spectrum = np.fft.fft2(mask)  # diffraction orders of the mask: computed once
    image = np.zeros(mask.shape)
    for sx, sy in source:
        # Light from one direction: only the orders that land inside the (shifted) lens survive.
        field = np.fft.ifft2(spectrum * pupil(fx, fy, optics, shift=(sx, sy)))
        # Different directions don't interfere, so add intensities |E|^2, not fields.
        image += np.abs(field) ** 2
    return image / len(source)
