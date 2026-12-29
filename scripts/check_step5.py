"""Step 5 pass/fail check (see SPEC.md).

Run from the project folder after building the dataset and training the U-Net:
    python -m lithoopt.opt.dataset && python -m lithoopt.opt.train
    python scripts/check_step5.py
Prints PASS/FAIL per row; exits 1 if any row fails.
"""

import os
import subprocess
import sys
import time

import numpy as np
import torch

from lithoopt.opt.clips import holdout_clips
from lithoopt.opt.ilt import ALPHA, BETA, optimize, xor_error
from lithoopt.opt.torch_model import LithoModel, get_model
from lithoopt.opt.unet import load_unet, predict
from lithoopt.sim.resist import DEFAULT_THRESHOLD

DX = 8.0
UNET_PATH = os.path.join("models", "unet.pt")
OUT = os.path.join("out", "step5")


def report(row, ok, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {row}: {detail}", flush=True)
    return ok


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def gradient_check() -> float:
    """Worst relative error of autograd vs central finite differences (float64, CPU)."""
    torch.manual_seed(0)
    model = LithoModel((32, 32), DX, device="cpu", dtype=torch.float64)
    target = (torch.rand(32, 32, dtype=torch.float64) > 0.7).double()
    theta = (0.5 * torch.randn(32, 32, dtype=torch.float64)).requires_grad_(True)

    def loss_of(t):
        image = model(torch.sigmoid(BETA * t))
        return ((torch.sigmoid(ALPHA * (image - DEFAULT_THRESHOLD)) - target) ** 2).sum()

    loss_of(theta).backward()
    worst, eps = 0.0, 1e-6
    for k in torch.randperm(32 * 32)[:10].tolist():
        i, j = divmod(k, 32)
        tp, tm = theta.detach().clone(), theta.detach().clone()
        tp[i, j] += eps
        tm[i, j] -= eps
        fd = (float(loss_of(tp)) - float(loss_of(tm))) / (2 * eps)
        ad = float(theta.grad[i, j])
        worst = max(worst, abs(ad - fd) / max(abs(fd), 1e-8))
    return worst


def save_examples(targets, masks_ilt, masks_unet, model):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    blue, orange, text2 = "#257de0", "#f47230", "#666666"
    os.makedirs(OUT, exist_ok=True)
    rows = [("uncorrected mask", targets[:3]), ("ILT mask", masks_ilt[:3]), ("U-Net mask", masks_unet[:3])]
    fig, axes = plt.subplots(3, 3, figsize=(9, 9), dpi=120)
    for r, (name, masks) in enumerate(rows):
        printed = (model(masks.to(model.pupils.device)) >= DEFAULT_THRESHOLD).cpu().numpy()
        for c in range(3):
            ax = axes[r, c]
            ax.imshow(masks[c].cpu().numpy(), cmap=ListedColormap(["#ffffff", "#d9d9d9"]),
                      origin="lower", interpolation="nearest")
            ax.contour(printed[c].astype(float), levels=[0.5], colors=blue, linewidths=1.5)
            ax.contour(targets[c].cpu().numpy(), levels=[0.5], colors=orange, linewidths=1, linestyles="--")
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.set_ylabel(name, color=text2)
    fig.suptitle("gray = mask, blue = printed edge, dashed orange = target", color=text2)
    fig.savefig(os.path.join(OUT, "examples.png"), bbox_inches="tight")
    plt.close(fig)


def main() -> int:
    results = []
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests/sim", "--backend=torch"],
                       capture_output=True, text=True)
    summary = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr.strip()[-200:]
    results.append(report("5a torch backend matches golden (pytest --backend=torch)",
                          r.returncode == 0, summary))

    worst = gradient_check()
    results.append(report("5b gradient check (float64, 10 pixels)", worst < 1e-4,
                          f"worst relative error {worst:.1e} (<1e-4)"))

    model = get_model((256, 256), DX)
    device = model.pupils.device
    targets = torch.tensor(holdout_clips(), dtype=torch.float32, device=device)
    base = xor_error(targets, targets, model).cpu().numpy()
    masks_ilt = optimize(targets, model, iters=150)
    ilt = xor_error(masks_ilt, targets, model).cpu().numpy()
    ratio_ilt = np.median(ilt) / np.median(base)
    results.append(report("5c ILT on 20 test clips", ratio_ilt <= 0.5,
                          f"median XOR {np.median(ilt):.0f} vs uncorrected {np.median(base):.0f}: "
                          f"{ratio_ilt:.2f}x (<=0.5x)"))

    if not os.path.exists(UNET_PATH):
        for row in ("5d", "5e", "5f"):
            results.append(report(row, False, f"{UNET_PATH} missing: run python -m lithoopt.opt.train"))
        return 1
    unet = load_unet(UNET_PATH, device)
    prob = predict(unet, targets)
    masks_unet = (prob > 0.5).float()
    un = xor_error(masks_unet, targets, model).cpu().numpy()
    ratio_un = np.median(un) / np.median(base)
    results.append(report("5d U-Net on test clips", ratio_un <= 0.7,
                          f"median XOR {np.median(un):.0f} vs uncorrected {np.median(base):.0f}: "
                          f"{ratio_un:.2f}x (<=0.7x)"))

    masks_warm = optimize(targets, model, iters=20, init_mask=prob)
    warm = xor_error(masks_warm, targets, model).cpu().numpy()
    ratio_warm = np.median(warm) / np.median(ilt)
    results.append(report("5e U-Net + 20 ILT iterations", ratio_warm <= 1.1,
                          f"median XOR {np.median(warm):.0f} vs full ILT {np.median(ilt):.0f}: "
                          f"{ratio_warm:.2f}x (<=1.1x)"))

    one = targets[:1]
    predict(unet, one); sync(device)  # warm-up
    t = time.perf_counter()
    for k in range(20):
        predict(unet, targets[k:k + 1])
    sync(device)
    t_unet = (time.perf_counter() - t) / 20
    t = time.perf_counter()
    optimize(one, model, iters=150)
    sync(device)
    t_ilt = time.perf_counter() - t
    results.append(report("5f U-Net inference vs full ILT, per clip", t_ilt / t_unet >= 20,
                          f"U-Net {t_unet * 1000:.1f} ms, ILT {t_ilt:.2f} s: {t_ilt / t_unet:.0f}x (>=20x) on {device}"))

    save_examples(targets, masks_ilt, masks_unet, model)
    print(f"examples: {os.path.join(OUT, 'examples.png')}")
    ok = all(results)
    print("STEP 5:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
