"""Step 5c: build (target, ILT mask) pairs for training the U-Net.

    python -m lithoopt.opt.dataset --count 2000 --out data/ilt_dataset.npz

Work is saved in chunks (data/chunks/), so an interrupted run resumes where it stopped.
Chunk i uses clip seed 10000 + i, so no clip comes from the test-set seed.
"""

import argparse
import glob
import os
import time

import numpy as np
import torch

from .clips import make_clips
from .ilt import optimize
from .torch_model import get_model

DX = 8.0
SEED_BASE = 10000


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=2000)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--out", default="data/ilt_dataset.npz")
    a = p.parse_args()

    chunk_dir = os.path.join(os.path.dirname(a.out) or ".", "chunks")
    os.makedirs(chunk_dir, exist_ok=True)
    chunks = (a.count + a.batch - 1) // a.batch
    model = get_model((256, 256), DX)
    print(f"{a.count} clips in {chunks} chunks of {a.batch} on {model.pupils.device}", flush=True)

    t0, done_now = time.perf_counter(), 0
    for i in range(chunks):
        path = os.path.join(chunk_dir, f"chunk_{i:04d}.npz")
        if os.path.exists(path):
            continue
        targets = make_clips(a.batch, seed=SEED_BASE + i)
        masks = optimize(torch.tensor(targets, dtype=torch.float32), model, iters=a.iters)
        np.savez_compressed(path, targets=targets, masks=masks.cpu().numpy().astype(np.uint8))
        done_now += 1
        rate = (time.perf_counter() - t0) / done_now
        left = sum(not os.path.exists(os.path.join(chunk_dir, f"chunk_{j:04d}.npz")) for j in range(chunks))
        print(f"chunk {i + 1}/{chunks}  {rate:.1f} s/chunk  ~{left * rate / 60:.0f} min left", flush=True)

    files = sorted(glob.glob(os.path.join(chunk_dir, "chunk_*.npz")))[:chunks]
    parts = [np.load(f) for f in files]
    targets = np.concatenate([q["targets"] for q in parts])[:a.count]
    masks = np.concatenate([q["masks"] for q in parts])[:a.count]
    np.savez_compressed(a.out, targets=targets, masks=masks)
    print(f"wrote {a.out}: {len(targets)} pairs", flush=True)


if __name__ == "__main__":
    main()
