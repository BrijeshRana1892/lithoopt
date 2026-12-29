"""Step 3a: the step 1 algorithm on the GPU with CuPy.

CuPy arrays live in GPU memory and mirror the NumPy API; cupy.fft calls cuFFT.
Install on an NVIDIA machine with:  pip install cupy-cuda12x
"""

import numpy as np

from ..backends import BackendUnavailable
from ..sim.pupil import DEFAULT_OPTICS, Optics
from ..sim.source import conventional

try:
    import cupy as cp
except ImportError as e:  # no CuPy on this machine (e.g. a Mac)
    cp, _IMPORT_ERROR = None, e


def check_available() -> None:
    if cp is None:
        raise BackendUnavailable(f"CuPy is not installed: {_IMPORT_ERROR}")
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            raise BackendUnavailable("no CUDA device found")
    except cp.cuda.runtime.CUDARuntimeError as e:
        raise BackendUnavailable(f"CUDA runtime error: {e}") from e


def aerial_image(mask: np.ndarray, dx: float, optics: Optics = DEFAULT_OPTICS,
                 source: np.ndarray | None = None, batch: int = 16) -> np.ndarray:
    """Same result as lithoopt.sim.abbe.aerial_image, computed in float32 on the GPU."""
    check_available()
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    ny, nx = mask.shape
    source = conventional(0.5) if source is None else np.asarray(source, dtype=float)
    fc = optics.cutoff

    # Frequencies stay float64 so the pupil edge hits the same FFT bins as the reference.
    fx = cp.asarray(np.fft.fftfreq(nx, dx))[None, None, :]
    fy = cp.asarray(np.fft.fftfreq(ny, dx))[None, :, None]

    spectrum = cp.fft.fft2(cp.asarray(mask).astype(cp.complex64))  # copy in once
    image = cp.zeros((ny, nx), dtype=cp.float32)
    for start in range(0, len(source), batch):  # a batch of source points per FFT call
        pts = cp.asarray(source[start:start + batch])
        sx, sy = pts[:, 0, None, None], pts[:, 1, None, None]
        pupils = (fx + sx * fc) ** 2 + (fy + sy * fc) ** 2 <= fc ** 2
        fields = cp.fft.ifft2(spectrum[None] * pupils, axes=(-2, -1))
        image += (fields.real ** 2 + fields.imag ** 2).sum(axis=0)
    return cp.asnumpy(image / len(source))  # copy out once
