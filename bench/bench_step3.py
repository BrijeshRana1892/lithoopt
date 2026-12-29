"""Step 3 row 3b: time the NumPy reference against a GPU backend.

    python bench/bench_step3.py                  # 2048 x 2048, sigma 0.5 (81 points), cuda backend
    python bench/bench_step3.py --backend cupy
    python bench/bench_step3.py --small          # tiny run for compute-sanitizer (row 3c)
    nsys profile -o step3 python bench/bench_step3.py --skip-numpy   # where does GPU time go?

GPU time = a warm run (cuFFT plans already made) including copying the mask in and the
image out. Exits 1 if the speedup is below 20x or results differ by more than 1e-4.
"""

import argparse
import sys
import time

import numpy as np

from lithoopt.backends import get_aerial_image
from lithoopt.sim import aerial_image as numpy_aerial_image
from lithoopt.sim import conventional

DX = 8.0


def random_layout(n: int, seed: int = 0) -> np.ndarray:
    """Random Manhattan wires (80 nm wide), about 20% density."""
    rng = np.random.default_rng(seed)
    m = np.zeros((n, n))
    while m.mean() < 0.2:
        length = int(rng.integers(20, 150))
        y, x = rng.integers(0, n - length, 2)
        if rng.random() < 0.5:
            m[y:y + 10, x:x + length] = 1
        else:
            m[y:y + length, x:x + 10] = 1
    return m


def best_time(fn, repeats: int) -> float:
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t)
    return min(times)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--size", type=int, default=2048)
    p.add_argument("--backend", default="cuda", choices=["cuda", "cupy", "torch"])
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--small", action="store_true", help="256 x 256, no NumPy timing")
    p.add_argument("--skip-numpy", action="store_true")
    a = p.parse_args()
    if a.small:
        a.size, a.repeats, a.skip_numpy = 256, 1, True

    gpu = get_aerial_image(a.backend)
    mask = random_layout(a.size)
    source = conventional(0.5)
    print(f"mask {a.size} x {a.size}, {len(source)} source points, backend {a.backend}")

    gpu_image = gpu(mask, DX, source=source)  # warm-up: creates cuFFT plans
    t_gpu = best_time(lambda: gpu(mask, DX, source=source), a.repeats)
    print(f"GPU   ({a.backend}): {t_gpu * 1000:9.1f} ms")

    ok = True
    if not a.skip_numpy:
        t = time.perf_counter()
        ref = numpy_aerial_image(mask, DX, source=source)
        t_np = time.perf_counter() - t
        err = float(np.abs(np.asarray(gpu_image) - ref).max())
        speedup = t_np / t_gpu
        print(f"NumPy (float64):  {t_np * 1000:9.1f} ms")
        print(f"speedup {speedup:.1f}x (need >= 20x), max |dI| = {err:.1e} (need <= 1e-4)")
        ok = speedup >= 20 and err <= 1e-4
        print("ROW 3b:", "PASS" if ok else "FAIL")

    if a.backend == "cuda":
        from lithoopt.gpu import cuda_backend
        before, cached = cuda_backend.mem_used(), len(cuda_backend._cache)
        cuda_backend.clear_cache()  # free GPU memory so compute-sanitizer sees no leaks
        freed = (before - cuda_backend.mem_used()) / 2**20
        print(f"freed {cached} cached simulator(s): {freed:.1f} MB of GPU memory released")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
