"""Step 3b backend: hand-written CUDA kernels + cuFFT (csrc/aerial.cu), via pybind11.

Build first on an NVIDIA machine:  bash scripts/build_cuda.sh
"""

import threading
from collections import OrderedDict

import numpy as np

from ..backends import BackendUnavailable
from ..sim.pupil import DEFAULT_OPTICS, Optics
from ..sim.source import conventional

try:
    from . import _lithoopt_cuda as _ext
except ImportError as e:  # not built, or no CUDA on this machine
    _ext, _IMPORT_ERROR = None, e

FIELD_BUDGET_BYTES = 512 * 2**20  # GPU memory for one batch of complex fields
_CACHE_SIZE = 8
_cache: "OrderedDict[tuple, object]" = OrderedDict()
_lock = threading.Lock()


def check_available() -> None:
    if _ext is None:
        raise BackendUnavailable(
            f"CUDA extension not built ({_IMPORT_ERROR}); run scripts/build_cuda.sh on an NVIDIA machine")
    if _ext.device_count() < 1:
        raise BackendUnavailable("no CUDA device found")


def device_count() -> int:
    return 0 if _ext is None else _ext.device_count()


def mem_used(device: int = 0) -> int:
    """Bytes in use on the GPU (all processes), from cudaMemGetInfo."""
    free_b, total_b = _ext.mem_get_info(device)
    return total_b - free_b


def choose_batch(shape: tuple[int, int], num_points: int) -> int:
    """How many source points to transform per cuFFT call within the memory budget."""
    per_field = shape[0] * shape[1] * 8  # complex64
    return max(1, min(num_points, FIELD_BUDGET_BYTES // per_field))


def make_simulator(shape: tuple[int, int], num_points: int = 81, device: int = 0):
    """A new simulator (own buffers, plans and CUDA stream). Use one per worker thread."""
    check_available()
    return _ext.AerialSimulator(shape[0], shape[1], choose_batch(shape, num_points), device)


def _cached_simulator(shape, num_points, device):
    key = (tuple(shape), choose_batch(shape, num_points), device)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
        sim = _ext.AerialSimulator(shape[0], shape[1], key[1], device)  # plan creation: slow, once
        _cache[key] = sim
        while len(_cache) > _CACHE_SIZE:
            _cache.popitem(last=False)
        return sim


def clear_cache() -> None:
    """Free all cached simulators (their GPU memory and cuFFT plans) right away.

    close() frees the memory even if something still refers to a simulator object:
    a tool like compute-sanitizer keeps Python stack frames (and so their local
    variables) alive, and then dropping our reference alone would free nothing.
    Do not call this while other threads are simulating through aerial_image().
    """
    with _lock:
        for sim in _cache.values():
            sim.close()
        _cache.clear()


def run(sim, mask: np.ndarray, dx: float, optics: Optics = DEFAULT_OPTICS,
        source: np.ndarray | None = None) -> np.ndarray:
    source = conventional(0.5) if source is None else np.asarray(source, dtype=float)
    return sim.run(np.ascontiguousarray(mask, dtype=np.float32), float(dx), float(optics.cutoff),
                   np.ascontiguousarray(source, dtype=np.float64))


def aerial_image(mask: np.ndarray, dx: float, optics: Optics = DEFAULT_OPTICS,
                 source: np.ndarray | None = None, device: int = 0) -> np.ndarray:
    """Same result as lithoopt.sim.abbe.aerial_image, computed in float32 on GPU `device`."""
    check_available()
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    source = conventional(0.5) if source is None else np.asarray(source, dtype=float)
    sim = _cached_simulator(mask.shape, len(source), device)
    return run(sim, mask, dx, optics, source)
