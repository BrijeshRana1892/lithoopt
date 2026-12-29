"""Step 6 pass/fail check (see SPEC.md).

Run from the project folder:  python scripts/check_step6.py
Needs once:  python -m playwright install chromium
"""

import subprocess
import sys

ROWS = [
    ("6a /api/simulate matches the library on the golden masks",
     ["tests/web", "-k", "simulate_matches_library"]),
    ("6b headless browser: L-shape, Simulate < 3 s, Optimize lowers XOR",
     ["-m", "e2e", "tests/e2e", "-s"]),
    ("6c bad input gets a readable 4xx and the server keeps running",
     ["tests/web", "-k", "rejected or keeps_working"]),
]


def main() -> int:
    ok_all = True
    for name, args in ROWS:
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", *args],
                           capture_output=True, text=True)
        lines = r.stdout.strip().splitlines()
        details = [ln for ln in lines if ln.startswith(("simulate 512", "XOR "))]
        summary = lines[-1] if lines else r.stderr.strip()[-200:]
        ok = r.returncode == 0
        ok_all &= ok
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {summary}" + (f" ({'; '.join(details)})" if details else ""))
    print("STEP 6:", "PASS" if ok_all else "FAIL")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
