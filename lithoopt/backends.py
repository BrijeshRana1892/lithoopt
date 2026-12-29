"""Pick a simulator backend by name.

Every backend module provides the same function:
    aerial_image(mask, dx, optics=DEFAULT_OPTICS, source=None) -> 2D numpy array
so tests, the tiler and the web app can swap them freely.
"""

import importlib

BACKENDS = {
    "numpy": "lithoopt.sim.abbe",          # step 1: float64 reference (ground truth)
    "cupy": "lithoopt.gpu.cupy_backend",    # step 3a: CuPy (cuFFT under the hood)
    "cuda": "lithoopt.gpu.cuda_backend",    # step 3b: hand-written CUDA C++ + cuFFT
    "torch": "lithoopt.opt.torch_model",    # step 5a: differentiable PyTorch model
}

# Allowed max |difference| against the float64 reference, per backend.
TOLERANCE = {"numpy": 1e-9, "cupy": 1e-4, "cuda": 1e-4, "torch": 1e-4}


class BackendUnavailable(RuntimeError):
    """The backend's libraries or hardware are missing on this machine."""


def get_aerial_image(name: str):
    """Return the aerial_image function of backend `name`."""
    if name not in BACKENDS:
        raise ValueError(f"unknown backend {name!r}; choose from {sorted(BACKENDS)}")
    try:
        module = importlib.import_module(BACKENDS[name])
    except ImportError as e:
        raise BackendUnavailable(f"backend {name!r} is not available: {e}") from e
    check = getattr(module, "check_available", None)
    if check is not None:
        check()  # raises BackendUnavailable if, e.g., there is no GPU
    return module.aerial_image


def available_backends() -> list[str]:
    """Names of the backends that work on this machine."""
    names = []
    for name in BACKENDS:
        try:
            get_aerial_image(name)
            names.append(name)
        except BackendUnavailable:
            pass
    return names
