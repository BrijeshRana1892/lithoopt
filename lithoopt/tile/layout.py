"""Synthetic big layouts: seeded random Manhattan wires."""

import numpy as np


def random_layout(n: int, seed: int = 0, density: float = 0.2, width_px: int = 10,
                  min_len_px: int = 20, max_len_px: int = 150) -> np.ndarray:
    """An n x n uint8 layout (1 = clear) of random horizontal/vertical wires.

    Wires are width_px wide (10 px = 80 nm at 8 nm pixels). Wires are added until the
    clear fraction reaches `density` (overlaps make it a little lower than the drawn area).
    uint8 keeps big layouts small: 16384^2 px = 256 MB.
    """
    rng = np.random.default_rng(seed)
    max_len_px = max(min_len_px + 1, min(max_len_px, n // 2))  # wires must fit small layouts
    m = np.zeros((n, n), dtype=np.uint8)
    target = density * n * n
    drawn = 0
    while True:
        # Draw a chunk of wires, then measure the real density (overlaps don't count twice).
        for _ in range(max(1, int((target - drawn) / (width_px * max_len_px)) + 1)):
            length = int(rng.integers(min_len_px, max_len_px))
            y, x = rng.integers(0, n - max(length, width_px), 2)
            if rng.random() < 0.5:
                m[y:y + width_px, x:x + length] = 1
            else:
                m[y:y + length, x:x + width_px] = 1
        drawn = int(m.sum(dtype=np.int64))
        if drawn >= target:
            return m
