"""Measurements on aerial images."""

import numpy as np

from .resist import DEFAULT_THRESHOLD


def contrast(intensity: np.ndarray) -> float:
    """(Imax - Imin) / (Imax + Imin): 1 = perfect black/white, 0 = flat gray."""
    hi, lo = float(np.max(intensity)), float(np.min(intensity))
    return (hi - lo) / (hi + lo)


def printed_widths(row: np.ndarray, dx: float,
                   threshold: float = DEFAULT_THRESHOLD) -> np.ndarray:
    """Widths in nm of each printed segment along a 1D cut (the CDs).

    Finds where the intensity crosses the threshold and interpolates linearly between
    pixels for sub-pixel accuracy. The row is treated as periodic, like the FFT.
    """
    row = np.asarray(row, dtype=float)
    dark = np.flatnonzero(row < threshold)
    if dark.size in (0, row.size):  # all printed or nothing printed: no edges
        return np.array([])
    r = np.roll(row, -dark[0])  # start at a dark pixel so no segment is split
    n = r.size
    widths, start = [], None
    for i in range(n):
        a, b = r[i], r[(i + 1) % n]
        if a < threshold <= b:  # rising edge between pixel i and i+1
            start = i + (threshold - a) / (b - a)
        elif a >= threshold > b and start is not None:  # falling edge
            end = i + (threshold - a) / (b - a)
            widths.append((end - start) * dx)
            start = None
    return np.array(widths)
