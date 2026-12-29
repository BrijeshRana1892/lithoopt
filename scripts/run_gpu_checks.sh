#!/usr/bin/env bash
# Steps 3 and 4 checks on an NVIDIA machine, e.g. a free Kaggle notebook
# (Settings -> Accelerator -> "GPU T4 x2") or Colab (1 GPU: step 4 rows 4c/4d need 2).
#
# In a notebook cell:
#   !git clone <your repo> lithoopt && cd lithoopt && bash scripts/run_gpu_checks.sh
set -uo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
"$PY" -m pip install -q -e . pytest cupy-cuda12x || "$PY" -m pip install -q -e . pytest

nvidia-smi -L
bash scripts/build_cuda.sh || { echo "BUILD FAILED"; exit 1; }

status=0
echo "== 3a (CuPy warm-up, optional)";  "$PY" -m pytest -q tests/sim --backend=cupy || true
echo "== 3a";  "$PY" -m pytest -q tests/sim --backend=cuda || status=1
echo "== 3a (extra: CUDA extension unit tests)";  "$PY" -m pytest -q tests/gpu || status=1
echo "== 3b";  "$PY" bench/bench_step3.py --backend cuda || status=1
echo "== 3c";  mkdir -p out/step3
compute-sanitizer --tool memcheck --leak-check full \
  "$PY" bench/bench_step3.py --small > out/step3/sanitizer.txt 2>&1
grep -v "^=========     Host Frame" out/step3/sanitizer.txt | tail -n 40   # full log in out/step3/sanitizer.txt
grep -q "ERROR SUMMARY: 0 errors" out/step3/sanitizer.txt || status=1
echo "== 4";   "$PY" scripts/check_step4.py --backend cuda --gpus all || status=1
exit $status
