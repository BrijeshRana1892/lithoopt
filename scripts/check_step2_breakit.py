"""Step 2 row 2d: plant each bug, confirm the tests catch it, then restore the code.

Run from the project folder:  python scripts/check_step2_breakit.py
The original files are always restored, even if this script is interrupted by an error.
"""

import subprocess
import sys

BUGS = [
    ("pupil radius x 1.1", "lithoopt/sim/pupil.py",
     "<= fc ** 2", "<= (1.1 * fc) ** 2"),
    ("forget to divide by the number of source points", "lithoopt/sim/abbe.py",
     "return image / len(source)", "return image"),
    ("|E| instead of |E|^2", "lithoopt/sim/abbe.py",
     "np.abs(field) ** 2", "np.abs(field)"),
]


def run_tests() -> tuple[bool, str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-x", "tests/sim"],
                       capture_output=True, text=True)
    lines = [ln for ln in r.stdout.splitlines() if ln.startswith("FAILED")]
    return r.returncode != 0, lines[0] if lines else ""


def main() -> int:
    ok_all = True
    for name, path, old, new in BUGS:
        original = open(path).read()
        if original.count(old) != 1:
            print(f"FAIL  {name}: could not find the line to break in {path}")
            ok_all = False
            continue
        try:
            with open(path, "w") as f:
                f.write(original.replace(old, new))
            caught, first = run_tests()
        finally:
            with open(path, "w") as f:
                f.write(original)
        print(f"{'PASS' if caught else 'FAIL'}  bug '{name}': "
              f"{'caught by ' + first.split(' - ')[0].removeprefix('FAILED ') if caught else 'NOT caught'}")
        ok_all &= caught
    clean, _ = run_tests()
    print(f"{'PASS' if not clean else 'FAIL'}  code restored, tests green again")
    return 0 if ok_all and not clean else 1


if __name__ == "__main__":
    sys.exit(main())
