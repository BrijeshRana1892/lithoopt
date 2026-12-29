"""Illumination source shapes, as lists of points.

Each point (sx, sy) is one direction the light comes from, in sigma units:
(0, 0) = straight down; a point at distance 1 from the center = tilted to the lens's
edge angle (sin(theta) = NA). All points have equal weight.
"""

import numpy as np


def _grid_points(radius: float, step: float) -> np.ndarray:
    """All points of a square grid with spacing `step` within `radius` of the center."""
    k = int(np.ceil(radius / step))
    i, j = np.meshgrid(np.arange(-k, k + 1), np.arange(-k, k + 1))
    return np.stack([i.ravel() * step, j.ravel() * step], axis=1)


def conventional(sigma: float, step: float = 0.1) -> np.ndarray:
    """A filled disk of radius sigma. sigma = 0 means coherent light: one point."""
    if not 0 <= sigma <= 1:
        raise ValueError("sigma must be between 0 and 1")
    if sigma == 0:
        return np.zeros((1, 2))
    pts = _grid_points(sigma, step)
    r = np.hypot(pts[:, 0], pts[:, 1])
    return pts[r <= sigma + 1e-9]


def annular(sigma_in: float, sigma_out: float, step: float = 0.1) -> np.ndarray:
    """A ring between sigma_in and sigma_out: light only from tilted directions."""
    if not 0 <= sigma_in < sigma_out <= 1:
        raise ValueError("need 0 <= sigma_in < sigma_out <= 1")
    pts = _grid_points(sigma_out, step)
    r = np.hypot(pts[:, 0], pts[:, 1])
    return pts[(r <= sigma_out + 1e-9) & (r >= sigma_in - 1e-9)]
