"""Step 4 pass/fail check (see SPEC.md).

    python scripts/check_step4.py                          # rows 4a, 4b with the NumPy backend
    python scripts/check_step4.py --backend cuda --gpus all  # all rows (4c-4e need CUDA GPUs)

Exit code: 0 all rows ran and passed, 1 a row failed, 3 no failures but some rows not run.
"""

import argparse
import os
import sys
import time

import numpy as np

from lithoopt.backends import get_aerial_image
from lithoopt.sim import DEFAULT_THRESHOLD, conventional
from lithoopt.tile import make_workers, random_layout, simulate_tiled
from lithoopt.tile.workers import parse_gpus

DX = 8.0
CORE = 1024
HALOS = [0, 32, 64, 128, 256]
OUT = os.path.join("out", "step4")


def report(row: str, ok: bool | None, detail: str) -> bool | None:
    tag = {True: "PASS", False: "FAIL", None: "NOT RUN"}[ok]
    print(f"{tag:7s} {row}: {detail}", flush=True)
    return ok


def plot_sweep(halos, max_err, rms_err, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    text, text2, blue, orange = "#191919", "#666666", "#257de0", "#f47230"
    fig, ax = plt.subplots(figsize=(6, 4), dpi=150)
    for errs, color, name in ((max_err, blue, "max |ΔI|"), (rms_err, orange, "RMS |ΔI|")):
        ax.plot(halos, errs, color=color, lw=2, marker="o", ms=6, label=name)
        ax.annotate(name, (halos[-1], errs[-1]), xytext=(6, 0), textcoords="offset points",
                    va="center", color=text, fontsize=9)
    for level, label, x, dy, va in ((2e-2, "4a max limit", 40, -3, "top"),
                                    (2e-3, "4a RMS limit", 160, 3, "bottom")):
        ax.axhline(level, color=text2, lw=1, ls="--")
        ax.annotate(label, (x, level), xytext=(0, dy), textcoords="offset points",
                    color=text2, fontsize=8, va=va)
    ax.set_yscale("log")
    ax.set_xticks(halos)
    ax.set_xlabel(f"halo (px; 128 px = {128 * DX / 1000:.2f} µm)", color=text2)
    ax.set_ylabel("tiled vs single-shot error", color=text2)
    ax.set_title("Seam error falls as the halo grows", color=text, loc="left", fontsize=11)
    ax.tick_params(colors=text2, labelsize=8)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlim(halos[0] - 10, halos[-1] + 45)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def seam_rows(backend: str, gpus: list[int] | None) -> list[bool | None]:
    """Rows 4a and 4b: tiled vs single-shot on a 4096 x 4096 layout."""
    layout = random_layout(4096, seed=4)
    print(f"layout 4096 x 4096, density {layout.mean():.2f}, backend {backend}", flush=True)
    t = time.perf_counter()
    ref = np.asarray(get_aerial_image(backend)(layout.astype(np.float32), DX), dtype=np.float32)
    print(f"  single-shot: {time.perf_counter() - t:.0f} s", flush=True)
    inner = (slice(256, -256), slice(256, -256))  # ignore the outer 256 px border
    ref_in = ref[inner]

    max_err, rms_err, mismatch = [], [], []
    for halo in HALOS:
        t = time.perf_counter()
        workers = make_workers(backend, CORE + 2 * halo, DX, gpus=gpus)
        tiled = simulate_tiled(layout, workers, core=CORE, halo=halo)[inner]
        d = np.abs(tiled - ref_in)
        max_err.append(float(d.max()))
        rms_err.append(float(np.sqrt(np.mean(d.astype(np.float64) ** 2))))
        mismatch.append(float(np.mean((tiled >= DEFAULT_THRESHOLD) != (ref_in >= DEFAULT_THRESHOLD))))
        print(f"  halo {halo:3d} px ({halo * DX / 1000:.2f} um): max {max_err[-1]:.2e}  "
              f"RMS {rms_err[-1]:.2e}  printed mismatch {mismatch[-1] * 100:.3f}%  "
              f"({time.perf_counter() - t:.0f} s)", flush=True)

    os.makedirs(OUT, exist_ok=True)
    plot_path = os.path.join(OUT, "halo_sweep.png")
    plot_sweep(HALOS, max_err, rms_err, plot_path)

    i = HALOS.index(256)
    ok_a = max_err[i] < 2e-2 and rms_err[i] < 2e-3 and mismatch[i] < 1e-3
    falls = all(b < a for a, b in zip(rms_err, rms_err[1:]))
    ok_b = max_err[0] > 0.1 and falls
    return [
        report("4a tiled vs single-shot, halo 256", ok_a,
               f"max {max_err[i]:.2e} (<2e-2), RMS {rms_err[i]:.2e} (<2e-3), "
               f"printed mismatch {mismatch[i] * 100:.3f}% (<0.1%)"),
        report("4b halo 0 shows seams, error falls with halo", ok_b,
               f"halo-0 max {max_err[0]:.2f} (>0.1); RMS falls every step: {falls}; plot {plot_path}"),
    ]


def multi_gpu_rows(gpus: list[int]) -> list[bool | None]:
    """Rows 4c-4e: need the cuda backend; 4c/4d need 2 GPUs."""
    from lithoopt.gpu import cuda_backend

    source = conventional(0.5)

    def run(layout, devices):
        workers = make_workers("cuda", CORE + 512, DX, source=source, gpus=devices)
        peak = {d: 0 for d in devices}

        def sample(index, _count):
            d = workers[index].device
            peak[d] = max(peak[d], cuda_backend.mem_used(d))

        t = time.perf_counter()
        image = simulate_tiled(layout, workers, core=CORE, halo=256, on_tile=sample)
        seconds = time.perf_counter() - t
        del workers
        return image, seconds, peak

    rows = []
    big = random_layout(16384, seed=5)
    if len(gpus) >= 2:
        img1, t1, _ = run(big, gpus[:1])
        img2, t2, _ = run(big, gpus[:2])
        diff = float(np.abs(img1 - img2).max())
        rows.append(report("4c 16384^2: 1 GPU vs 2 GPUs", diff <= 1e-6, f"max |dI| = {diff:.1e}"))
        rows.append(report("4d 2-GPU speedup", t1 / t2 >= 1.6,
                           f"1 GPU {t1:.1f} s, 2 GPUs {t2:.1f} s, speedup {t1 / t2:.2f}x (>=1.6x)"))
        del img1, img2
    else:
        rows.append(report("4c 16384^2: 1 GPU vs 2 GPUs", None, f"needs 2 GPUs, found {len(gpus)}"))
        rows.append(report("4d 2-GPU speedup", None, f"needs 2 GPUs, found {len(gpus)}"))

    _, _, peak8 = run(random_layout(8192, seed=6), gpus[:1])
    _, _, peak16 = run(big, gpus[:1])
    d = gpus[0]
    change = abs(peak16[d] - peak8[d]) / peak8[d]
    rows.append(report("4e peak GPU memory: 8192^2 vs 16384^2", change < 0.10,
                       f"{peak8[d] / 2**20:.0f} MB vs {peak16[d] / 2**20:.0f} MB "
                       f"({change * 100:.1f}% change, <10%)"))
    return rows


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--backend", default="numpy")
    p.add_argument("--gpus", default="all", help="cuda backend: 'all' or '0,1'")
    a = p.parse_args()

    gpus = parse_gpus(a.gpus) if a.backend == "cuda" else None
    rows = seam_rows(a.backend, gpus)
    if a.backend == "cuda" and gpus:
        rows += multi_gpu_rows(gpus)
    else:
        for r in ("4c 16384^2: 1 GPU vs 2 GPUs", "4d 2-GPU speedup", "4e peak GPU memory"):
            rows.append(report(r, None, "needs the cuda backend on NVIDIA GPUs"))

    if any(r is False for r in rows):
        print("STEP 4: FAIL")
        return 1
    if any(r is None for r in rows):
        print("STEP 4: INCOMPLETE (rows not run)")
        return 3
    print("STEP 4: PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
