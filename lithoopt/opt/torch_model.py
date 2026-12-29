"""Step 5a: the aerial image model in PyTorch, so gradients come for free (autograd).

torch.fft runs on cuFFT on NVIDIA GPUs, on the Apple GPU via MPS, or on the CPU.
Device: LITHOOPT_DEVICE env var (cpu, cuda, mps) or auto: cuda, then mps, then cpu.
"""

import os

import numpy as np
import torch

from ..sim.pupil import DEFAULT_OPTICS, Optics, frequency_grid, pupil
from ..sim.source import conventional


def default_device() -> torch.device:
    name = os.environ.get("LITHOOPT_DEVICE")
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def half_source(source: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Halve the work with an exact symmetry.

    For a real mask and a pupil symmetric about its center, the field for source point -s
    is the complex conjugate mirror of the field for +s, so both give the same intensity.
    Keep one point of each (+s, -s) pair with weight 2 (the center point keeps weight 1).
    If the source is not point-symmetric, return it unchanged.
    """
    pts = np.asarray(source, dtype=float)
    keys = {tuple(np.round(p, 12)) for p in pts}
    if any(tuple(np.round(-p, 12)) not in keys for p in pts):
        return pts, np.ones(len(pts))
    keep, weight = [], []
    for sx, sy in pts:
        if sx == 0 and sy == 0:
            keep.append((sx, sy)); weight.append(1.0)
        elif sy > 0 or (sy == 0 and sx > 0):
            keep.append((sx, sy)); weight.append(2.0)
    return np.array(keep), np.array(weight)


class LithoModel(torch.nn.Module):
    """mask (..., H, W) -> aerial intensity (..., H, W). Differentiable in the mask."""

    def __init__(self, shape: tuple[int, int], dx: float, optics: Optics = DEFAULT_OPTICS,
                 source: np.ndarray | None = None, device: torch.device | str | None = None,
                 dtype: torch.dtype = torch.float32, use_symmetry: bool = True):
        super().__init__()
        source = conventional(0.5) if source is None else np.asarray(source, dtype=float)
        points, weights = half_source(source) if use_symmetry else (source, np.ones(len(source)))
        fx, fy = frequency_grid(shape, dx)
        # Pupils built in float64 by the step 1 code: exactly the same bins as the reference.
        pupils = np.stack([pupil(fx, fy, optics, shift=(sx, sy)) for sx, sy in points])
        device = default_device() if device is None else torch.device(device)
        self.register_buffer("pupils", torch.tensor(pupils, dtype=dtype, device=device))
        self.register_buffer("weights", torch.tensor(weights / weights.sum(), dtype=dtype, device=device))
        self.shape = tuple(shape)
        self.complex_dtype = torch.complex128 if dtype == torch.float64 else torch.complex64

    def forward(self, mask: torch.Tensor) -> torch.Tensor:
        spectrum = torch.fft.fft2(mask.to(self.complex_dtype))
        fields = torch.fft.ifft2(spectrum.unsqueeze(-3) * self.pupils)  # one field per point
        intensity = fields.real ** 2 + fields.imag ** 2
        return (intensity * self.weights[:, None, None]).sum(dim=-3)


_models: dict = {}


def get_model(shape, dx, optics=DEFAULT_OPTICS, source=None, device=None,
              dtype=torch.float32) -> LithoModel:
    """Cached model (building pupils takes time)."""
    source = conventional(0.5) if source is None else np.asarray(source, dtype=float)
    device = default_device() if device is None else torch.device(device)
    key = (tuple(shape), float(dx), optics, source.tobytes(), str(device), dtype)
    if key not in _models:
        if len(_models) > 16:
            _models.clear()
        _models[key] = LithoModel(shape, dx, optics, source, device, dtype)
    return _models[key]


def aerial_image(mask: np.ndarray, dx: float, optics: Optics = DEFAULT_OPTICS,
                 source: np.ndarray | None = None, device=None) -> np.ndarray:
    """Backend interface: same result as lithoopt.sim.abbe.aerial_image (float32)."""
    mask = np.asarray(mask, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError("mask must be a 2D array")
    model = get_model(mask.shape, dx, optics, source, device)
    with torch.no_grad():
        out = model(torch.as_tensor(mask, device=model.pupils.device))
    return out.cpu().numpy()
