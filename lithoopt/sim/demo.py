"""Step 1 demo: simulate an L-shaped wire and save three pictures.

Run from the project folder:  python -m lithoopt.sim.demo
Pictures go to out/step1/.
"""

import os
import time

import matplotlib

matplotlib.use("Agg")  # draw to files, no window
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .abbe import aerial_image
from .mask import l_shape
from .metrics import printed_widths
from .resist import DEFAULT_THRESHOLD, printed

# Colors: dataviz reference palette, light mode.
TEXT, TEXT_2 = "#191919", "#666666"
SERIES_1, SERIES_2 = "#257de0", "#f47230"  # blue, orange
CHROME, GLASS = "#3a3a3a", "#ffffff"
BLUES = LinearSegmentedColormap.from_list(  # one hue, light (low) -> dark (high)
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])


def _center_line(a: np.ndarray, start: int, width: int, axis: int) -> np.ndarray:
    """Average of the middle 1 or 2 rows/columns of a feature `width` pixels wide."""
    lo, hi = start + (width - 1) // 2, start + width // 2 + 1
    return a[:, lo:hi].mean(axis=1) if axis == 1 else a[lo:hi, :].mean(axis=0)


def _style(ax, title):
    ax.set_title(title, color=TEXT, fontsize=11, loc="left")
    ax.set_xlabel("x (µm)", color=TEXT_2)
    ax.set_ylabel("y (µm)", color=TEXT_2)
    ax.tick_params(colors=TEXT_2, labelsize=8)
    for s in ax.spines.values():
        s.set_color("#cccccc")


def run_demo(outdir: str = "out/step1", n: int = 512, dx: float = 8.0,
             width: float = 80.0, arm: float = 1200.0) -> dict:
    t0 = time.perf_counter()
    mask = l_shape(n, dx, width, arm)
    image = aerial_image(mask, dx)  # default optics: 193 nm, NA 1.35, sigma 0.5
    sim_seconds = time.perf_counter() - t0
    prints = printed(image)

    # Measurements on the vertical arm.
    w, a = round(width / dx), round(arm / dx)
    c = (n - a) // 2
    mid_row = _center_line(image, c + a // 2, 1, axis=0)  # horizontal cut at mid-height
    centre_col = _center_line(image, c, w, axis=1)        # vertical cut along the arm
    cd = printed_widths(mid_row, dx)
    length = printed_widths(centre_col, dx)

    # Zoom to the L plus a 400 nm margin. Coordinates of pixel centers, in µm.
    m = round(400 / dx)
    lo, hi = c - m, c + a + m
    um = lambda i: i * dx / 1000
    extent = [um(lo), um(hi), um(lo), um(hi)]
    centers = (np.arange(lo, hi) + 0.5) * dx / 1000
    crop = lambda arr: arr[lo:hi, lo:hi]

    os.makedirs(outdir, exist_ok=True)
    files = []

    fig, ax = plt.subplots(figsize=(5, 4.6), dpi=150)
    ax.imshow(crop(mask), cmap=ListedColormap([CHROME, GLASS]), origin="lower",
              extent=extent, vmin=0, vmax=1, interpolation="nearest")
    ax.legend(handles=[Patch(facecolor=GLASS, edgecolor=TEXT_2, label="clear glass (1)"),
                       Patch(facecolor=CHROME, label="chrome (0)")],
              loc="upper right", fontsize=8, frameon=True)
    _style(ax, f"Mask: L-shape, {width:.0f} nm wire")
    files.append(os.path.join(outdir, "mask.png"))
    fig.savefig(files[-1], bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    im = ax.imshow(crop(image), cmap=BLUES, origin="lower", extent=extent, vmin=0,
                   interpolation="nearest")
    ax.contour(centers, centers, crop(image), levels=[DEFAULT_THRESHOLD],
               colors=SERIES_2, linewidths=2)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("intensity (clear mask = 1)", color=TEXT_2)
    cb.ax.tick_params(colors=TEXT_2, labelsize=8)
    ax.legend(handles=[Line2D([], [], color=SERIES_2, lw=2,
                              label=f"threshold I = {DEFAULT_THRESHOLD}")],
              loc="upper right", fontsize=8)
    _style(ax, "Aerial image (σ = 0.5)")
    files.append(os.path.join(outdir, "aerial.png"))
    fig.savefig(files[-1], bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4.6), dpi=150)
    ax.imshow(crop(prints), cmap=ListedColormap(["#ffffff", SERIES_1]), origin="lower",
              extent=extent, vmin=0, vmax=1, interpolation="nearest")
    ax.contour(centers, centers, crop(mask), levels=[0.5], colors=SERIES_2, linewidths=2)
    ax.legend(handles=[Patch(facecolor=SERIES_1, label=f"printed (I ≥ {DEFAULT_THRESHOLD})"),
                       Line2D([], [], color=SERIES_2, lw=2, label="target (mask edge)")],
              loc="upper right", fontsize=8)
    _style(ax, "Printed pattern vs target")
    files.append(os.path.join(outdir, "printed.png"))
    fig.savefig(files[-1], bbox_inches="tight")
    plt.close(fig)

    return {
        "seconds": time.perf_counter() - t0,
        "sim_seconds": sim_seconds,
        "peak_intensity": float(image.max()),
        "cd_nm": float(cd[0]) if cd.size == 1 else None,
        "arm_length_nm": float(length[0]) if length.size == 1 else None,
        "drawn_width_nm": w * dx,
        "drawn_arm_nm": a * dx,
        "files": files,
    }


if __name__ == "__main__":
    s = run_demo()
    print(f"simulation {s['sim_seconds']:.2f} s, total {s['seconds']:.2f} s")
    print(f"peak intensity {s['peak_intensity']:.3f}")
    print(f"CD at mid-arm: {s['cd_nm']:.1f} nm (drawn {s['drawn_width_nm']:.0f} nm)")
    print(f"printed arm length: {s['arm_length_nm']:.1f} nm (drawn {s['drawn_arm_nm']:.0f} nm)")
    print("wrote", ", ".join(s["files"]))
