"""Step 1 pass/fail check (see SPEC.md).

Run from the project folder:  python scripts/check_step1.py
Prints PASS or FAIL per row and exits with code 1 if any row fails.
"""

import os
import sys

import numpy as np

from lithoopt.sim import aerial_image, contrast, conventional, lines_spaces
from lithoopt.sim.demo import run_demo

N, DX = 320, 8.0  # 2560 nm: a whole number of 128 nm and 160 nm periods, so no wrap error
COHERENT = conventional(0.0)  # light straight down only
SIGMA_05 = conventional(0.5)  # default source, 81 points


def report(name: str, ok: bool, detail: str) -> bool:
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")
    return ok


def main() -> int:
    results = []

    image = aerial_image(np.ones((N, N)), DX, source=SIGMA_05)
    err = np.abs(image - 1).max()
    results.append(report("1a clear mask gives I = 1", err < 1e-9, f"max |I - 1| = {err:.1e}"))

    image = aerial_image(lines_spaces(N, DX, pitch=128), DX, source=COHERENT)
    spread, mean = image.max() - image.min(), image.mean()
    results.append(report(
        "1b pitch 128 nm, coherent: flat at 0.25",
        spread < 1e-9 and abs(mean - 0.25) < 1e-9,
        f"max - min = {spread:.1e}, mean = {mean:.9f}"))

    image = aerial_image(lines_spaces(N, DX, pitch=160), DX, source=COHERENT)
    c = contrast(image)
    results.append(report("1c pitch 160 nm, coherent: contrast > 0.9", c > 0.9, f"contrast = {c:.3f}"))

    image = aerial_image(lines_spaces(N, DX, pitch=128), DX, source=SIGMA_05)
    c = contrast(image)
    results.append(report("1d pitch 128 nm, sigma 0.5: contrast > 0.3", c > 0.3, f"contrast = {c:.3f}"))

    s = run_demo()
    files_ok = len(s["files"]) == 3 and all(os.path.exists(f) for f in s["files"])
    results.append(report(
        "1e 512x512 L-shape demo: < 10 s and 3 PNGs",
        s["seconds"] < 10 and files_ok,
        f"{s['seconds']:.2f} s, wrote {', '.join(s['files'])}"))

    print()
    print(f"Demo numbers: CD at mid-arm {s['cd_nm']:.1f} nm (drawn {s['drawn_width_nm']:.0f}), "
          f"printed arm length {s['arm_length_nm']:.1f} nm (drawn {s['drawn_arm_nm']:.0f}), "
          f"peak intensity {s['peak_intensity']:.3f}")
    ok = all(results)
    print("STEP 1:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
