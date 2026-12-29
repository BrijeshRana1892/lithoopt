"""Mask generators.

A mask is a 2D float array: 1.0 = clear glass (light passes), 0.0 = chrome (blocked).
Array index [row, col] = [y, x]. Pixel i covers positions [i*dx, (i+1)*dx) in nm.
Plots use origin="lower", so row 0 is drawn at the bottom.
"""

import numpy as np


def _px(length_nm: float, dx: float) -> int:
    """Convert a length in nm to a whole number of pixels (snapped to the grid)."""
    return int(round(length_nm / dx))


def lines_spaces(n: int, dx: float, pitch: float, duty: float = 0.5) -> np.ndarray:
    """Vertical lines repeating along x.

    pitch: line + space width in nm.
    duty:  clear fraction of each period (0.5 = equal lines and spaces).
    Its Fourier transform only has frequencies m / pitch: the diffraction orders.
    """
    x = np.arange(n) * dx
    row = ((x % pitch) < duty * pitch).astype(float)
    return np.tile(row, (n, 1))


def contact_array(n: int, dx: float, size: float, pitch: float) -> np.ndarray:
    """Square clear holes of side `size` nm on a square grid of `pitch` nm."""
    x = np.arange(n) * dx
    open_1d = (x % pitch) < size
    return (open_1d[:, None] & open_1d[None, :]).astype(float)


def l_shape(n: int, dx: float, width: float = 80.0, arm: float = 1200.0) -> np.ndarray:
    """A clear L-shaped wire, centered: vertical arm plus horizontal arm at the bottom.

    width: wire width in nm. arm: length of each arm in nm.
    """
    w, a = _px(width, dx), _px(arm, dx)
    if a > n:
        raise ValueError("arm longer than the grid")
    m = np.zeros((n, n))
    c = (n - a) // 2
    m[c:c + a, c:c + w] = 1.0  # vertical arm
    m[c:c + w, c:c + a] = 1.0  # horizontal arm (bottom, since row 0 is drawn at the bottom)
    return m


def from_png(path: str, threshold: float = 0.5) -> np.ndarray:
    """Load a PNG as a binary mask: bright pixels = clear (1), dark = chrome (0).

    Each image pixel becomes one mask pixel; pass the pixel size (dx) separately
    when you simulate. The image is flipped so it looks the same in our plots.
    """
    import matplotlib.image as mpimg

    img = mpimg.imread(path)
    if img.ndim == 3:  # RGB or RGBA: average the color channels, ignore alpha
        img = img[..., :3].mean(axis=2)
    return np.flipud(img > threshold).astype(float)
