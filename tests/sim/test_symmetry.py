"""Moving, mirroring or rotating the mask must move, mirror or rotate the image the same way."""

import numpy as np
import pytest

from lithoopt.sim import conventional

DX = 8.0
SIGMA_05 = conventional(0.5)  # a disk: unchanged by mirror and 90-degree rotation


@pytest.fixture(scope="module")
def mask_and_image(aerial):
    rng = np.random.default_rng(3)
    mask = (rng.random((64, 64)) > 0.7).astype(float)
    return mask, np.asarray(aerial(mask, DX, source=SIGMA_05))


def test_shift(aerial, tol, mask_and_image):
    mask, image = mask_and_image
    moved = np.asarray(aerial(np.roll(mask, (5, 9), axis=(0, 1)), DX, source=SIGMA_05))
    assert np.abs(moved - np.roll(image, (5, 9), axis=(0, 1))).max() < tol


def test_mirror(aerial, tol, mask_and_image):
    mask, image = mask_and_image
    mirrored = np.asarray(aerial(mask[:, ::-1], DX, source=SIGMA_05))
    assert np.abs(mirrored - image[:, ::-1]).max() < tol


def test_rotate_90(aerial, tol, mask_and_image):
    mask, image = mask_and_image
    rotated = np.asarray(aerial(np.rot90(mask), DX, source=SIGMA_05))
    assert np.abs(rotated - np.rot90(image)).max() < tol
