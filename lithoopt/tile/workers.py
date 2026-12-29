"""Worker functions for the tiler: one per thread, bound to a backend and device."""

import functools
from typing import Callable

import numpy as np

from ..backends import get_aerial_image
from ..sim.pupil import DEFAULT_OPTICS, Optics
from ..sim.source import conventional


def parse_gpus(spec: str) -> list[int]:
    """'all' -> every CUDA device; '0,1' -> [0, 1]."""
    if spec == "all":
        from ..gpu import cuda_backend
        return list(range(cuda_backend.device_count()))
    return [int(g) for g in spec.split(",") if g != ""]


def make_workers(backend: str, tile_size: int, dx: float, optics: Optics = DEFAULT_OPTICS,
                 source: np.ndarray | None = None, gpus: list[int] | None = None,
                 per_gpu: int = 2, cpu_workers: int = 1) -> list[Callable[[np.ndarray], np.ndarray]]:
    """Functions tile_mask -> tile_image.

    cuda: `per_gpu` workers on each GPU in `gpus`. Each has its own simulator (buffers,
          cuFFT plans, CUDA stream), so while one worker copies a tile the other computes.
    other backends: `cpu_workers` copies of the backend's aerial_image.
    """
    source = conventional(0.5) if source is None else np.asarray(source, dtype=float)
    if backend == "cuda":
        from ..gpu import cuda_backend
        gpus = gpus if gpus else [0]
        workers = []
        for g in gpus:
            for _ in range(per_gpu):
                sim = cuda_backend.make_simulator((tile_size, tile_size), len(source), device=g)
                fn = functools.partial(cuda_backend.run, sim, dx=dx, optics=optics, source=source)
                fn.device = g  # type: ignore[attr-defined]  (used for memory reporting)
                workers.append(fn)
        return workers
    aerial = get_aerial_image(backend)
    return [functools.partial(aerial, dx=dx, optics=optics, source=source)
            for _ in range(cpu_workers)]
