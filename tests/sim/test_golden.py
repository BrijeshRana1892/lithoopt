"""Regression: every backend must reproduce the saved NumPy reference images."""

import os

import numpy as np
import pytest

from lithoopt.sim.examples import GOLDEN_DX, golden_masks

GOLDEN_DIR = os.path.join(os.path.dirname(__file__), "..", "golden")


@pytest.mark.parametrize("name", sorted(golden_masks()))
def test_matches_golden(aerial, tol, name):
    expected = np.load(os.path.join(GOLDEN_DIR, f"{name}.npy"))
    image = np.asarray(aerial(golden_masks()[name], GOLDEN_DX))
    assert image.shape == expected.shape
    assert np.abs(image - expected).max() < tol
