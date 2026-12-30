"""Make the README images. Every picture is real LithoOpt output.

    python scripts/make_readme_art.py        # writes docs/readme/hero.png and opc.png
    python scripts/make_readme_art.py --text "Any words" --out banner.png   # banner only

hero.png: the word "LithoOpt" drawn as a mask (8 nm pixels), imaged by the step 1
NumPy simulator at the default optics. The glow is the aerial image (light
intensity on the wafer); the blue line is where the resist prints (I = 0.3).
Styled like an electron-microscope picture, with a data bar and a scale bar.

opc.png: the word "Litho" with ~50 nm strokes, near the resolution limit, printed
before and after mask correction by the step 5 ILT optimizer.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
from PIL import Image, ImageDraw, ImageFont

from lithoopt.opt.ilt import optimize, xor_error
from lithoopt.opt.torch_model import get_model
from lithoopt.sim import DEFAULT_OPTICS, DEFAULT_THRESHOLD, aerial_image

OUT = os.path.join("docs", "readme")
DX = 8.0  # nm per pixel

# Palette: dark wafer, amber light (like a fab's yellow safelight), and the web
# app's colors for printed (blue) and target (orange).
WAFER = "#0f0e13"
BAR = "#050507"
BAR_TEXT = "#c9c2b2"
PRINTED_EDGE = "#6fb4ff"
PRINTED_FILL = "#257de0"
TARGET = "#f47230"
CHROME = "#262930"
GLASS = "#ece8de"
LIGHT = LinearSegmentedColormap.from_list(
    "safelight", [WAFER, "#2b1c08", "#7a4a0c", "#d88a14", "#ffc54d", "#fff3cf"])
FONT = fm.findfont(fm.FontProperties(family="DejaVu Sans", weight="bold"))


def word_mask(text: str, size: int, pad: int) -> np.ndarray:
    """Rasterize `text` as a binary mask: 1 = glass (light passes), 0 = chrome."""
    font = ImageFont.truetype(FONT, size)
    left, top, right, bottom = font.getbbox(text)
    w, h = right - left + 2 * pad, bottom - top + 2 * pad
    img = Image.new("L", (w, h), 0)
    ImageDraw.Draw(img).text((pad - left, pad - top), text, fill=255, font=font)
    return np.flipud(np.asarray(img) > 127).astype(float)  # flip: row 0 at the bottom


def reticle_marks(ax, shape, color="#8d8676"):
    """Small crosshairs in the corners, like the alignment marks on a photomask."""
    h, w = shape
    arm = 0.035 * h
    for x, y in ((0.03 * w, 0.06 * h), (0.97 * w, 0.06 * h), (0.03 * w, 0.94 * h), (0.97 * w, 0.94 * h)):
        ax.plot([x - arm, x + arm], [y, y], color=color, lw=0.8)
        ax.plot([x, x], [y - arm, y + arm], color=color, lw=0.8)


def hero(text="LithoOpt", path=os.path.join(OUT, "hero.png")):
    mask = word_mask(text, size=104, pad=44)
    image = aerial_image(mask, DX)  # step 1 NumPy simulator: the ground truth
    h, w = mask.shape
    bar = 0.14  # data bar height, as a fraction of the figure

    fig = plt.figure(figsize=(8, 8 * h / w / (1 - bar)), dpi=200, facecolor=BAR)
    ax = fig.add_axes([0, bar, 1, 1 - bar])
    ax.imshow(image, cmap=LIGHT, origin="lower", interpolation="bicubic", vmin=0, vmax=image.max())
    ax.contour(image, levels=[DEFAULT_THRESHOLD], colors=PRINTED_EDGE, linewidths=0.9)
    reticle_marks(ax, mask.shape)
    ax.set_axis_off()

    # Data bar, like the strip under an electron-microscope image.
    bx = fig.add_axes([0, 0, 1, bar], facecolor=BAR)
    bx.set_xlim(0, 1); bx.set_ylim(0, 1); bx.set_axis_off()
    o = DEFAULT_OPTICS
    bx.text(0.02, 0.5, f"Aerial image    λ = {o.wavelength:.0f} nm    NA = {o.na}    σ = 0.5    "
            f"resist threshold = {DEFAULT_THRESHOLD}    pixel = {DX:.0f} nm",
            color=BAR_TEXT, fontsize=6.2, va="center")
    scale_nm = 500
    frac = scale_nm / (w * DX)
    x1 = 0.97
    bx.plot([x1 - frac, x1], [0.42, 0.42], color=BAR_TEXT, lw=1.6, solid_capstyle="butt")
    bx.text(x1 - frac / 2, 0.72, f"{scale_nm} nm", color=BAR_TEXT, fontsize=6, ha="center", va="center")
    fig.savefig(path, facecolor=BAR)
    plt.close(fig)
    print(f"{path}: {w} x {h} px mask = {w * DX / 1000:.2f} x {h * DX / 1000:.2f} µm")


def opc():
    target_np = word_mask("Litho", size=40, pad=30)
    h, w = target_np.shape
    model = get_model((h, w), DX)
    device = model.pupils.device
    target = torch.tensor(target_np, dtype=torch.float32, device=device)[None]
    corrected = optimize(target, model, iters=300)
    xor_before = int(xor_error(target, target, model)[0])
    xor_after = int(xor_error(corrected, target, model)[0])
    printed_before = (model(target) >= DEFAULT_THRESHOLD)[0].cpu().numpy()
    printed_after = (model(corrected) >= DEFAULT_THRESHOLD)[0].cpu().numpy()
    corrected_np = corrected[0].cpu().numpy()

    # The simulation needs empty margin around the word (light spreads ~1 um);
    # the picture does not, so crop to the shapes plus a few pixels.
    ys, xs = np.nonzero((target_np + corrected_np + printed_before) > 0)
    m = 6
    crop = np.s_[max(ys.min() - m, 0):ys.max() + m + 1, max(xs.min() - m, 0):xs.max() + m + 1]
    target_np, corrected_np = target_np[crop], corrected_np[crop]
    printed_before, printed_after = printed_before[crop], printed_after[crop]
    h, w = target_np.shape

    panels = [
        ("The mask you draw", "mask", target_np),
        (f"What prints: {xor_before} pixels wrong", "print", printed_before),
        ("The mask the optimizer draws", "mask", corrected_np),
        (f"What prints now: {xor_after} pixels wrong", "print", printed_after),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(8, 8 * h / w * 1.16), dpi=200, facecolor=BAR,
                             gridspec_kw={"wspace": 0.03, "hspace": 0.16})
    mask_cmap = ListedColormap([CHROME, GLASS])
    print_cmap = ListedColormap([WAFER, PRINTED_FILL])
    for ax, (title, kind, data) in zip(axes.flat, panels):
        cmap = mask_cmap if kind == "mask" else print_cmap
        ax.imshow(data, cmap=cmap, origin="lower", interpolation="nearest", vmin=0, vmax=1)
        if kind == "print":
            ax.contour(target_np, levels=[0.5], colors=TARGET, linewidths=0.9)
        ax.set_title(title, color=BAR_TEXT, fontsize=6.5, loc="left", pad=3)
        ax.set_axis_off()
    fig.savefig(os.path.join(OUT, "opc.png"), facecolor=BAR, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print(f"opc: {w} x {h} px, XOR {xor_before} -> {xor_after} ({xor_after / xor_before:.2f}x) on {device}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", help="render only a banner of this text")
    ap.add_argument("--out", default="banner.png", help="where to save that banner")
    args = ap.parse_args()
    if args.text:
        hero(args.text, args.out)
    else:
        os.makedirs(OUT, exist_ok=True)
        hero()
        opc()
