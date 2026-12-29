"""Tiled simulation from the command line.

    python -m lithoopt.tile --layout big.npy --gpus 0,1 --tile 1024 --halo 256 --out image.npy
    python -m lithoopt.tile --random 4096 --backend numpy --out image.npy
"""

import argparse
import time

import numpy as np

from .layout import random_layout
from .tiler import simulate_tiled
from .workers import make_workers, parse_gpus


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--layout", help=".npy file, 1 = clear")
    src.add_argument("--random", type=int, metavar="N", help="random N x N layout instead")
    p.add_argument("--backend", default="cuda")
    p.add_argument("--gpus", default="0", help="'all' or comma list, cuda backend only")
    p.add_argument("--tile", type=int, default=1024, help="core size in px")
    p.add_argument("--halo", type=int, default=256, help="halo in px")
    p.add_argument("--dx", type=float, default=8.0)
    p.add_argument("--out", required=True)
    a = p.parse_args()

    layout = np.load(a.layout) if a.layout else random_layout(a.random)
    gpus = parse_gpus(a.gpus) if a.backend == "cuda" else None
    workers = make_workers(a.backend, a.tile + 2 * a.halo, a.dx, gpus=gpus)
    t = time.perf_counter()
    image = simulate_tiled(layout, workers, core=a.tile, halo=a.halo)
    print(f"{layout.shape[0]} x {layout.shape[1]} px with {len(workers)} worker(s): "
          f"{time.perf_counter() - t:.1f} s")
    np.save(a.out, image)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
