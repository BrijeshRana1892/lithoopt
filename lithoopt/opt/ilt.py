"""Step 5b: inverse lithography (ILT) - optimize every mask pixel by gradient descent.

mask  = sigmoid(beta * theta)          theta = the knobs, one per pixel
I     = model(mask)                    aerial image (differentiable)
print = sigmoid(alpha * (I - t))       smooth stand-in for the hard threshold
loss  = sum (print - target)^2  +  area_penalty * sum mask

Why the area penalty: Adam scales each pixel's step by that pixel's own gradient size, so
pixels far from any feature (which barely affect the print, through faint optical ripples)
still take full-size steps and the mask fills with speckles. The penalty keeps a pixel
chrome unless glass there clearly helps the print. On the 20 test clips, 0.03 removed all
far-field speckles (6123 -> 0 px) without hurting print quality (XOR ratio 0.311 -> 0.310).
"""

from contextlib import nullcontext
from typing import Callable, ContextManager

import torch

from ..sim.resist import DEFAULT_THRESHOLD
from .torch_model import LithoModel

ALPHA, BETA, LR, AREA_PENALTY = 50.0, 4.0, 0.5, 0.03


def optimize(target: torch.Tensor, model: LithoModel, iters: int = 150,
             init_mask: torch.Tensor | None = None, threshold: float = DEFAULT_THRESHOLD,
             lr: float = LR, alpha: float = ALPHA, beta: float = BETA,
             area_penalty: float = AREA_PENALTY,
             callback: Callable[[int, float], None] | None = None,
             lock: ContextManager | None = None) -> torch.Tensor:
    """Binary mask(s) that print `target` (shape (H, W) or (B, H, W), values 0/1).

    init_mask: starting mask probabilities (e.g. from the U-Net); default = the target.
    lock: optional lock held during each iteration, so other threads can share the GPU
          between iterations (used by the web app).
    Clips in a batch are independent: Adam's update is per pixel.
    """
    target = target.to(model.pupils.device, model.pupils.dtype)
    start = target if init_mask is None else init_mask.to(target.device, target.dtype)
    start = start.clamp(0.02, 0.98)
    theta = (torch.log(start / (1 - start)) / beta).detach().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    for i in range(iters):
        with lock if lock is not None else nullcontext():
            opt.zero_grad()
            mask = torch.sigmoid(beta * theta)
            image = model(mask)
            loss = ((torch.sigmoid(alpha * (image - threshold)) - target) ** 2).sum() \
                + area_penalty * mask.sum()
            loss.backward()
            opt.step()
            loss_value = loss.item()
        if callback is not None:
            callback(i + 1, loss_value)
    return (theta.detach() > 0).to(target.dtype)  # sigmoid(beta*theta) > 0.5


def xor_error(mask: torch.Tensor, target: torch.Tensor, model: LithoModel,
              threshold: float = DEFAULT_THRESHOLD) -> torch.Tensor:
    """Pixels where the print of a binary mask differs from the target (per clip)."""
    with torch.no_grad():
        image = model(mask.to(model.pupils.device, model.pupils.dtype))
        printed = image >= threshold
        return (printed != (target.to(printed.device) > 0.5)).sum(dim=(-2, -1))
