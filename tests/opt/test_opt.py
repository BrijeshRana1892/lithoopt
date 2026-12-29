"""Step 5 building blocks: torch model, symmetry trick, gradients, ILT, clips, U-Net."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lithoopt.opt.clips import MARGIN_PX, make_clips, holdout_clips  # noqa: E402
from lithoopt.opt.ilt import optimize, xor_error  # noqa: E402
from lithoopt.opt.torch_model import LithoModel, half_source  # noqa: E402
from lithoopt.opt.unet import UNet  # noqa: E402
from lithoopt.sim import aerial_image, annular, conventional  # noqa: E402

DX = 8.0


def test_half_source_keeps_one_of_each_pair():
    pts, w = half_source(conventional(0.5))
    assert len(pts) == 41 and w.sum() == 81


def test_asymmetric_source_is_left_alone():
    pts = np.array([[0.1, 0.0], [0.2, 0.1]])
    kept, w = half_source(pts)
    assert np.array_equal(kept, pts) and np.all(w == 1)


@pytest.mark.parametrize("source", [conventional(0.5), annular(0.5, 0.8)])
def test_symmetry_trick_is_exact(source):
    rng = np.random.default_rng(0)
    mask = torch.tensor((rng.random((48, 48)) > 0.6).astype(float))
    full = LithoModel((48, 48), DX, source=source, device="cpu", dtype=torch.float64, use_symmetry=False)
    half = LithoModel((48, 48), DX, source=source, device="cpu", dtype=torch.float64)
    assert torch.abs(full(mask) - half(mask)).max() < 1e-12
    assert np.abs(half(mask).numpy() - aerial_image(mask.numpy(), DX, source=source)).max() < 1e-12


def test_gradient_matches_finite_difference():
    torch.manual_seed(1)
    model = LithoModel((16, 16), DX, device="cpu", dtype=torch.float64)
    m = torch.rand(16, 16, dtype=torch.float64, requires_grad=True)
    weight = torch.rand(16, 16, dtype=torch.float64)
    (model(m) * weight).sum().backward()
    eps, i, j = 1e-6, 5, 7
    mp, mm = m.detach().clone(), m.detach().clone()
    mp[i, j] += eps
    mm[i, j] -= eps
    fd = float(((model(mp) - model(mm)) * weight).sum()) / (2 * eps)
    assert abs(float(m.grad[i, j]) - fd) < 1e-6 * max(1.0, abs(fd))


def test_ilt_lowers_loss_and_returns_binary_mask():
    model = LithoModel((64, 64), DX, device="cpu")
    target = torch.zeros(64, 64)
    target[20:30, 15:50] = 1  # one 80 nm wire
    losses = []
    mask = optimize(target, model, iters=40, callback=lambda i, loss: losses.append(loss))
    assert set(mask.unique().tolist()) <= {0.0, 1.0}
    assert losses[-1] < losses[0]
    assert xor_error(mask, target, model) <= xor_error(target, target, model)


def test_clips_respect_margin_and_are_reproducible():
    clips = make_clips(5, seed=3)
    assert clips.shape == (5, 256, 256) and clips.dtype == np.uint8
    assert clips[:, :MARGIN_PX].sum() == 0 and clips[:, -MARGIN_PX:].sum() == 0
    assert clips[:, :, :MARGIN_PX].sum() == 0 and clips[:, :, -MARGIN_PX:].sum() == 0
    assert np.array_equal(holdout_clips(), holdout_clips())


def test_unet_output_shape():
    net = UNet(base=4, depth=3)
    assert net(torch.zeros(2, 1, 64, 64)).shape == (2, 1, 64, 64)
