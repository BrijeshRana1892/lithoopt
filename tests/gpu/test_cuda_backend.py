"""CUDA-extension details beyond the shared physics tests (needs an NVIDIA GPU).

Skipped where the extension is not built, e.g. on macOS.
"""

import numpy as np
import pytest

from lithoopt.backends import BackendUnavailable
from lithoopt.gpu import cuda_backend
from lithoopt.sim import aerial_image, conventional

try:
    cuda_backend.check_available()
except BackendUnavailable as e:
    pytest.skip(f"CUDA backend unavailable: {e}", allow_module_level=True)


def test_close_frees_memory_and_blocks_later_runs():
    mask = np.zeros((128, 128))
    mask[:, 40:60] = 1
    source = conventional(0.5)
    sim = cuda_backend.make_simulator(mask.shape, len(source))
    image = cuda_backend.run(sim, mask, 8.0, source=source)
    assert np.abs(image - aerial_image(mask, 8.0, source=source)).max() < 1e-4
    assert sim.device_bytes > 0

    sim.close()
    assert sim.closed and sim.device_bytes == 0
    sim.close()  # a second close is harmless
    with pytest.raises(RuntimeError, match="closed"):
        cuda_backend.run(sim, mask, 8.0, source=source)


def test_clear_cache_closes_simulators_still_referenced_elsewhere():
    mask = np.zeros((64, 64))
    cuda_backend.aerial_image(mask, 8.0)
    held = list(cuda_backend._cache.values())  # an outside reference, like a profiler's
    cuda_backend.clear_cache()
    assert held and all(sim.closed for sim in held)
    cuda_backend.aerial_image(mask, 8.0)  # the cache makes a fresh simulator
    cuda_backend.clear_cache()
