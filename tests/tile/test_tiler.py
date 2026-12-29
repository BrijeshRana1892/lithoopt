"""Tiling logic on small layouts (fast, runs on any machine)."""

import numpy as np
import pytest

from lithoopt.sim import aerial_image
from lithoopt.tile import Tile, cut, make_tiles, make_workers, random_layout, simulate_tiled

DX = 8.0


def test_tiles_cover_layout_exactly_once():
    cover = np.zeros((300, 250), dtype=int)
    for t in make_tiles(cover.shape, 64):
        cover[t.y0:t.y0 + t.h, t.x0:t.x0 + t.w] += 1
    assert np.all(cover == 1)


def test_cut_pads_with_chrome_outside_layout():
    layout = np.ones((10, 10), dtype=np.uint8)
    window = cut(layout, Tile(0, 0, 4, 4), core=4, halo=2)
    assert window.shape == (8, 8)
    assert window[:2].sum() == 0 and window[:, :2].sum() == 0  # halo above/left is outside
    assert np.all(window[2:, 2:] == 1)


def test_single_tile_without_halo_equals_single_shot():
    layout = random_layout(128, seed=1)
    tiled = simulate_tiled(layout, make_workers("numpy", 128, DX), core=128, halo=0)
    assert np.abs(tiled - aerial_image(layout, DX)).max() < 1e-6  # float32 output


def test_more_workers_same_answer():
    layout = random_layout(256, seed=2)
    one = simulate_tiled(layout, make_workers("numpy", 96, DX, cpu_workers=1), core=64, halo=16)
    three = simulate_tiled(layout, make_workers("numpy", 96, DX, cpu_workers=3), core=64, halo=16)
    assert np.array_equal(one, three)


def test_halo_removes_seams():
    layout = random_layout(256, seed=3)
    ref = aerial_image(layout.astype(float), DX)[48:-48, 48:-48]
    err = {}
    for halo in (0, 48):
        tiled = simulate_tiled(layout, make_workers("numpy", 64 + 2 * halo, DX), core=64, halo=halo)
        err[halo] = np.abs(tiled[48:-48, 48:-48] - ref).max()
    assert err[0] > 0.1 > 3 * err[48]


def test_worker_error_is_raised():
    def broken(_tile):
        raise RuntimeError("GPU on fire")
    with pytest.raises(RuntimeError, match="GPU on fire"):
        simulate_tiled(np.zeros((64, 64)), [broken], core=32, halo=0)
