"""Run the step 3 and step 4 GPU checks on a free Kaggle GPU (2 x T4) from this Mac.

What it does:
  1. Packs the committed code (git HEAD, without models/) into a .tar.gz.
  2. Writes a small Kaggle "script" kernel that unpacks the code and runs
     scripts/run_gpu_checks.sh; the code travels inside the kernel itself,
     so the GitHub repo can stay private.
  3. Pushes it as a private kernel on "GPU T4 x2", waits for it to finish,
     and downloads the log and out/ folder into out/kaggle/.

One-time setup: a Kaggle account with a verified phone number (needed for
GPU and internet in kernels), then install the CLI and log in once with:
    pip install kaggle && kaggle auth login
Usage:
    python scripts/kaggle_gpu_run.py --user <kaggle-username>
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KAGGLE = os.path.join(os.path.dirname(sys.executable), "kaggle")
SLUG = "lithoopt-gpu-checks"

# The script that runs on Kaggle. BUNDLE is replaced with the base64 code archive.
RUNNER = r'''
import base64, io, os, shutil, subprocess, sys, tarfile

BUNDLE = "@BUNDLE@"
src = "/tmp/lithoopt"
with tarfile.open(fileobj=io.BytesIO(base64.b64decode(BUNDLE)), mode="r:gz") as tar:
    tar.extractall(src)

env = dict(os.environ, PYTHON=sys.executable,
           PATH="/usr/local/cuda/bin:" + os.environ.get("PATH", ""))
with open("/kaggle/working/gpu_checks.log", "w") as log:
    proc = subprocess.Popen(["bash", "scripts/run_gpu_checks.sh"], cwd=src, env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
    code = proc.wait()
    log.write(f"\nEXIT CODE {code}\n")
print("EXIT CODE", code)
if os.path.isdir(os.path.join(src, "out")):
    shutil.copytree(os.path.join(src, "out"), "/kaggle/working/out", dirs_exist_ok=True)
'''


def kaggle(*args, check=True):
    r = subprocess.run([KAGGLE, *args], capture_output=True, text=True)
    if check and r.returncode != 0:
        sys.exit(f"kaggle {' '.join(args)} failed:\n{r.stdout}{r.stderr}")
    return r.stdout + r.stderr


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True, help="your Kaggle username")
    ap.add_argument("--timeout-min", type=int, default=90, help="give up waiting after this long")
    args = ap.parse_args()
    kernel_id = f"{args.user}/{SLUG}"

    # 1. Pack the code: HEAD plus uncommitted edits to tracked files ("git stash create"
    #    makes a commit of the working tree without touching it). New untracked files
    #    are NOT included: git add them first.
    stash = subprocess.run(["git", "stash", "create"], cwd=ROOT, capture_output=True,
                           text=True, check=True).stdout.strip()
    ref = stash or "HEAD"
    archive = subprocess.run(["git", "archive", "--format=tar.gz", ref, "--", ".", ":!models"],
                             cwd=ROOT, capture_output=True, check=True).stdout
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()
    head += " + uncommitted edits" if stash else ""

    # 2. Write the kernel folder.
    folder = os.path.join(ROOT, "build", "kaggle")
    os.makedirs(folder, exist_ok=True)
    with open(os.path.join(folder, "runner.py"), "w") as f:
        f.write(RUNNER.replace("@BUNDLE@", base64.b64encode(archive).decode()))
    meta = {
        "id": kernel_id, "title": SLUG, "code_file": "runner.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    }
    with open(os.path.join(folder, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # 3. Push on GPU T4 x2 and wait.
    print(f"pushing commit {head} ({len(archive) / 1e3:.0f} kB) to {kernel_id} on GPU T4 x2")
    print(kaggle("kernels", "push", "-p", folder, "--accelerator", "NvidiaTeslaT4").strip())
    start = time.time()
    status = ""
    while time.time() - start < args.timeout_min * 60:
        time.sleep(30)
        status = kaggle("kernels", "status", kernel_id, check=False).strip()
        print(f"  {(time.time() - start) / 60:4.1f} min  {status}", flush=True)
        if any(word in status.lower() for word in ("complete", "error", "cancel")):
            break
    out = os.path.join(ROOT, "out", "kaggle")
    os.makedirs(out, exist_ok=True)
    print(kaggle("kernels", "output", kernel_id, "-p", out, "--force", check=False).strip())
    log = os.path.join(out, "gpu_checks.log")
    if os.path.exists(log):
        print(open(log).read())
    else:
        print(f"no gpu_checks.log; see the kernel log in {out}")
    return 0 if "complete" in status.lower() else 1


if __name__ == "__main__":
    sys.exit(main())
