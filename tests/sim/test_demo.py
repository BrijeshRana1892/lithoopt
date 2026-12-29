"""The step 1 demo runs and gives physically sensible numbers."""

import os

from lithoopt.sim.demo import run_demo


def test_demo_writes_pictures_and_sane_numbers(tmp_path):
    s = run_demo(outdir=str(tmp_path))
    assert len(s["files"]) == 3 and all(os.path.exists(f) for f in s["files"])
    assert 60 < s["cd_nm"] < 110                         # an 80 nm wire prints near 80 nm
    assert s["arm_length_nm"] < s["drawn_arm_nm"]        # line ends pull back
    assert s["seconds"] < 10
