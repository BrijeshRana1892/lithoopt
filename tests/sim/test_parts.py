"""Unit tests for the simulator's building blocks (NumPy only)."""

import numpy as np
import pytest

from lithoopt.sim import (Optics, annular, contact_array, contrast, conventional, from_png,
                          l_shape, lines_spaces, printed, printed_widths)
from lithoopt.sim.pupil import frequency_grid, pupil


# --- source ---------------------------------------------------------------

def test_coherent_source_is_one_point():
    assert conventional(0.0).tolist() == [[0.0, 0.0]]


def test_default_source_has_81_points():
    assert len(conventional(0.5)) == 81  # grid points with i^2 + j^2 <= 25


def test_source_is_point_symmetric():
    pts = conventional(0.5)
    a = {tuple(np.round(p, 9)) for p in pts}
    b = {tuple(np.round(-p, 9)) for p in pts}
    assert a == b


def test_annular_has_no_points_inside_sigma_in():
    pts = annular(0.6, 0.9)
    r = np.hypot(pts[:, 0], pts[:, 1])
    assert len(pts) > 0 and r.min() >= 0.6 - 1e-9 and r.max() <= 0.9 + 1e-9


@pytest.mark.parametrize("bad", [lambda: conventional(1.2), lambda: annular(0.8, 0.5)])
def test_bad_source_rejected(bad):
    with pytest.raises(ValueError):
        bad()


# --- pupil ----------------------------------------------------------------

def test_frequency_grid_matches_numpy():
    fx, fy = frequency_grid((6, 8), dx=8.0)
    assert np.allclose(fx.ravel(), np.fft.fftfreq(8, 8.0))
    assert np.allclose(fy.ravel(), np.fft.fftfreq(6, 8.0))


def test_pupil_cutoff_is_na_over_lambda():
    optics = Optics()
    f = np.array([[0.99, 1.01]]) * optics.cutoff
    assert pupil(f, np.zeros((1, 1)), optics).tolist() == [[1.0, 0.0]]


def test_shifted_pupil_moves_window():
    optics = Optics()
    f = np.array([[-1.4, -0.6, 0.4]]) * optics.cutoff
    # shift +0.5: passes where |f + 0.5 fc| <= fc, i.e. f in [-1.5 fc, 0.5 fc]
    assert pupil(f, np.zeros((1, 1)), optics, shift=(0.5, 0)).tolist() == [[1.0, 1.0, 1.0]]
    # shift -0.5: passes where |f - 0.5 fc| <= fc, i.e. f in [-0.5 fc, 1.5 fc]
    assert pupil(f, np.zeros((1, 1)), optics, shift=(-0.5, 0)).tolist() == [[0.0, 0.0, 1.0]]


# --- masks ----------------------------------------------------------------

def test_lines_spaces_duty():
    m = lines_spaces(320, 8.0, pitch=160, duty=0.25)
    assert m.shape == (320, 320) and m.mean() == pytest.approx(0.25)


def test_contact_array_open_fraction():
    m = contact_array(256, 8.0, size=96, pitch=256)
    assert m.mean() == pytest.approx((96 / 256) ** 2)


def test_l_shape_area_and_error():
    m = l_shape(256, 8.0, width=80, arm=1200)
    w, a = 10, 150
    assert m.sum() == 2 * w * a - w * w
    with pytest.raises(ValueError):
        l_shape(64, 8.0, arm=1200)


def test_png_roundtrip(tmp_path):
    import matplotlib.pyplot as plt

    mask = l_shape(64, 8.0, width=80, arm=320)
    path = tmp_path / "m.png"
    plt.imsave(path, np.flipud(mask), cmap="gray")  # PNGs store the top row first
    assert np.array_equal(from_png(str(path)), mask)


# --- resist and metrics ------------------------------------------------------

def test_more_dose_never_shrinks_print():
    rng = np.random.default_rng(1)
    image = rng.random((32, 32))
    low, high = printed(image, 0.3, dose=1.0), printed(image, 0.3, dose=1.2)
    assert np.all(high[low])  # everything printed at low dose still prints at high dose
    assert high.sum() >= low.sum()


def test_contrast():
    assert contrast(np.array([0.25, 0.25])) == 0
    assert contrast(np.array([0.0, 1.0])) == 1


def test_printed_widths_interpolates():
    # Rises 0 -> 0.6 between pixels 2 and 3 (crosses 0.3 at 2.5), falls back between 6 and 7.
    row = np.array([0, 0, 0, 0.6, 0.6, 0.6, 0.6, 0, 0, 0])
    assert printed_widths(row, dx=8.0, threshold=0.3) == pytest.approx([8.0 * 4.0])


def test_printed_widths_handles_wraparound_and_edge_cases():
    row = np.array([0.6, 0.6, 0, 0, 0, 0.6])  # segment wraps from the end to the start
    assert printed_widths(row, 1.0, 0.3) == pytest.approx([3.0])
    assert printed_widths(np.ones(5), 1.0, 0.3).size == 0
    assert printed_widths(np.zeros(5), 1.0, 0.3).size == 0
