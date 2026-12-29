"""Write the golden reference images with the NumPy simulator.

Run from the project folder:  python scripts/make_golden.py
Only re-run this on purpose (for example after a deliberate physics change), because the
golden files are what catch accidental changes.
"""

import os

import numpy as np

from lithoopt.sim import aerial_image
from lithoopt.sim.examples import GOLDEN_DX, golden_masks

OUT = os.path.join("tests", "golden")

if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for name, mask in golden_masks().items():
        image = aerial_image(mask, GOLDEN_DX)
        path = os.path.join(OUT, f"{name}.npy")
        np.save(path, image)
        print(f"wrote {path}  shape {image.shape}  max {image.max():.4f}")
