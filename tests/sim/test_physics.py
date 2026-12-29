"""Physics laws every correct simulator must obey (step 1 rows 1a-1d and more)."""

import numpy as np

from lithoopt.sim import contrast, conventional, lines_spaces

N, DX = 320, 8.0  # 2560 nm holds whole periods of 80, 128 and 160 nm
COHERENT = conventional(0.0)
SIGMA_05 = conventional(0.5)


def test_clear_mask_gives_one(aerial, tol):
    image = np.asarray(aerial(np.ones((N, N)), DX, source=SIGMA_05))
    assert np.abs(image - 1).max() < tol


def test_dark_mask_gives_zero(aerial, tol):
    image = np.asarray(aerial(np.zeros((N, N)), DX, source=SIGMA_05))
    assert np.abs(image).max() < tol


def test_pitch_below_coherent_limit_is_flat(aerial, tol):
    # 128 nm < lambda/NA = 143 nm: the +-1 orders miss the lens; only order 0 (0.5) passes.
    image = np.asarray(aerial(lines_spaces(N, DX, 128), DX, source=COHERENT))
    assert image.max() - image.min() < tol
    assert abs(image.mean() - 0.25) < tol


def test_pitch_above_coherent_limit_resolves(aerial):
    image = np.asarray(aerial(lines_spaces(N, DX, 160), DX, source=COHERENT))
    assert contrast(image) > 0.9


def test_off_axis_light_rescues_small_pitch(aerial):
    image = np.asarray(aerial(lines_spaces(N, DX, 128), DX, source=SIGMA_05))
    assert contrast(image) > 0.3


def test_pitch_below_partial_coherence_limit_is_flat(aerial, tol):
    # 80 nm < lambda / (NA (1 + sigma)) = 95 nm: even tilted light cannot catch two orders.
    image = np.asarray(aerial(lines_spaces(N, DX, 80), DX, source=SIGMA_05))
    assert image.max() - image.min() < tol
    assert abs(image.mean() - 0.25) < tol


def test_matches_three_beam_formula(aerial, tol):
    # Coherent, pitch 160 nm: only orders -1, 0, +1 pass, so
    # E(x) = c0 + 2 Re(c1 exp(i 2 pi x / p)), with c_m the Fourier coefficients of one period.
    pitch = 160
    mask = lines_spaces(N, DX, pitch)
    image = np.asarray(aerial(mask, DX, source=COHERENT))
    period = mask[0, : int(pitch / DX)]
    c = np.fft.fft(period) / period.size
    x = np.arange(N) * DX
    field = c[0] + 2 * np.real(c[1] * np.exp(2j * np.pi * x / pitch))
    assert np.abs(image[0] - np.abs(field) ** 2).max() < tol
    # Lines run along y, so every row is the same.
    assert np.abs(image - image[0]).max() < tol


def test_intensity_never_negative(aerial, tol):
    rng = np.random.default_rng(0)
    mask = (rng.random((64, 64)) > 0.6).astype(float)
    assert np.asarray(aerial(mask, DX, source=SIGMA_05)).min() > -tol
