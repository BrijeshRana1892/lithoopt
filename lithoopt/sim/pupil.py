"""Optics settings and the pupil (the lens as a frequency filter)."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Optics:
    wavelength: float = 193.0  # nm, ArF laser
    na: float = 1.35           # numerical aperture (water immersion)

    @property
    def cutoff(self) -> float:
        """Highest spatial frequency the lens passes: NA / wavelength, in 1/nm."""
        return self.na / self.wavelength


DEFAULT_OPTICS = Optics()


def frequency_grid(shape: tuple[int, int], dx: float) -> tuple[np.ndarray, np.ndarray]:
    """Spatial frequencies (1/nm) of each FFT bin, in the same order np.fft.fft2 uses.

    Returns fx with shape (1, nx) and fy with shape (ny, 1); they broadcast to 2D.
    """
    ny, nx = shape
    fx = np.fft.fftfreq(nx, d=dx)[None, :]
    fy = np.fft.fftfreq(ny, d=dx)[:, None]
    return fx, fy


def pupil(fx: np.ndarray, fy: np.ndarray, optics: Optics,
          shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    """1.0 where the lens passes light, 0.0 where it does not.

    shift = (sx, sy) is a source point in sigma units (fractions of NA). Tilted light
    slides the mask's spectrum sideways by shift * cutoff; we slide the pupil window
    the other way instead, which gives the same intensity.
    """
    sx, sy = shift
    fc = optics.cutoff
    inside = (fx + sx * fc) ** 2 + (fy + sy * fc) ** 2 <= fc ** 2
    return inside.astype(float)
