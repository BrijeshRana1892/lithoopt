"""Layout clips for mask optimization: 256 x 256 px (2048 nm) with 80 nm wires.

Shapes: horizontal wires, vertical wires and L-shapes, at least 200 nm from the clip edge
and at least 80 nm apart (closer gaps would be below the resolution limit).
"""

import numpy as np

CLIP_PX = 256
WIRE_PX = 10      # 80 nm at 8 nm pixels
MARGIN_PX = 25    # 200 nm
SPACING_PX = 10   # 80 nm
TEST_SEED = 2026  # the fixed 20-clip test set; dataset seeds are different


def _shape_rects(rng, n):
    """Rectangles (y0, y1, x0, x1) of one random shape, inside the margin."""
    length = int(rng.integers(20, 100))
    kind = rng.integers(0, 3)
    lo, hi = MARGIN_PX, n - MARGIN_PX
    if kind == 0:  # horizontal wire
        y, x = rng.integers(lo, hi - WIRE_PX), rng.integers(lo, hi - length)
        return [(y, y + WIRE_PX, x, x + length)]
    if kind == 1:  # vertical wire
        y, x = rng.integers(lo, hi - length), rng.integers(lo, hi - WIRE_PX)
        return [(y, y + length, x, x + WIRE_PX)]
    # L-shape: two arms sharing a corner, in one of 4 orientations
    arm2 = int(rng.integers(20, 100))
    y, x = rng.integers(lo, hi - length), rng.integers(lo, hi - arm2)
    right = rng.random() < 0.5
    bottom = rng.random() < 0.5
    vx = x if not right else x + arm2 - WIRE_PX
    hy = y if bottom else y + length - WIRE_PX
    return [(y, y + length, vx, vx + WIRE_PX), (hy, hy + WIRE_PX, x, x + arm2)]


def random_clip(rng: np.random.Generator, n: int = CLIP_PX, max_shapes: int = 8) -> np.ndarray:
    clip = np.zeros((n, n), dtype=np.uint8)
    placed = 0
    for _ in range(300):
        rects = _shape_rects(rng, n)
        s = SPACING_PX
        if any(clip[max(0, y0 - s):y1 + s, max(0, x0 - s):x1 + s].any() for y0, y1, x0, x1 in rects):
            continue  # too close to an existing shape
        for y0, y1, x0, x1 in rects:
            clip[y0:y1, x0:x1] = 1
        placed += 1
        if placed == max_shapes:
            break
    return clip


def make_clips(count: int, seed: int, n: int = CLIP_PX) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.stack([random_clip(rng, n) for _ in range(count)])


def holdout_clips() -> np.ndarray:
    """The fixed 20-clip test set (never used for training)."""
    return make_clips(20, TEST_SEED)
