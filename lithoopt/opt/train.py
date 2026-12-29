"""Step 5d: train the U-Net on (target, ILT mask) pairs.

    python -m lithoopt.opt.train --data data/ilt_dataset.npz --out models/unet.pt

Split by clip: first 80% train, next 10% validation (picks the best epoch), last 10% test.
Augmentation: random 90-degree rotations and mirrors. These are free extra examples because
the optics are symmetric (disk source), so a rotated target needs the rotated mask.
"""

import argparse
import os
import time

import numpy as np
import torch
from torch import nn

from .torch_model import default_device
from .unet import UNet, save_unet


def splits(n: int) -> tuple[slice, slice, slice]:
    a, b = int(0.8 * n), int(0.9 * n)
    return slice(0, a), slice(a, b), slice(b, n)


def augment(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    k = int(torch.randint(0, 4, (1,)))
    x, y = torch.rot90(x, k, (-2, -1)), torch.rot90(y, k, (-2, -1))
    if torch.rand(1) < 0.5:
        x, y = x.flip(-1), y.flip(-1)
    return x, y


def evaluate(model, loss_fn, x, y, batch=32):
    model.eval()
    total, correct = 0.0, 0.0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            logits = model(x[i:i + batch])
            total += float(loss_fn(logits, y[i:i + batch])) * len(logits)
            correct += float(((logits > 0) == (y[i:i + batch] > 0.5)).float().mean()) * len(logits)
    return total / len(x), correct / len(x)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/ilt_dataset.npz")
    p.add_argument("--out", default="models/unet.pt")
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--base", type=int, default=16)
    a = p.parse_args()

    torch.manual_seed(0)
    device = default_device()
    data = np.load(a.data)
    x = torch.tensor(data["targets"], dtype=torch.float32).unsqueeze(1).to(device)
    y = torch.tensor(data["masks"], dtype=torch.float32).unsqueeze(1).to(device)
    tr, va, te = splits(len(x))
    print(f"{len(x)} pairs: train {tr.stop}, val {va.stop - va.start}, test {te.stop - te.start}; "
          f"device {device}", flush=True)

    model = UNet(base=a.base).to(device)
    print(f"U-Net parameters: {sum(q.numel() for q in model.parameters()) / 1e6:.2f} M", flush=True)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.BCEWithLogitsLoss()
    xt, yt = x[tr], y[tr]
    best = float("inf")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    t0 = time.perf_counter()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(len(xt), device=device)
        running = 0.0
        for i in range(0, len(xt), a.batch):
            idx = order[i:i + a.batch]
            xb, yb = augment(xt[idx], yt[idx])
            opt.zero_grad()
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            running += loss.item() * len(idx)
        sched.step()
        val_loss, val_acc = evaluate(model, loss_fn, x[va], y[va])
        mark = ""
        if val_loss < best:
            best = val_loss
            save_unet(model, a.out, {"epoch": epoch, "val_loss": val_loss})
            mark = "  (saved)"
        print(f"epoch {epoch:2d}  train {running / len(xt):.4f}  val {val_loss:.4f}  "
              f"val pixel acc {val_acc * 100:.2f}%  {time.perf_counter() - t0:.0f} s{mark}", flush=True)
    print(f"best val loss {best:.4f}; wrote {a.out}")


if __name__ == "__main__":
    main()
