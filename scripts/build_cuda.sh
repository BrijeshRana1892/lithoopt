#!/usr/bin/env bash
# Build the step 3b CUDA extension. Needs an NVIDIA GPU machine with the CUDA toolkit (nvcc).
# Run from anywhere:  bash scripts/build_cuda.sh
set -euo pipefail
cd "$(dirname "$0")/.."
PY="${PYTHON:-python}"
"$PY" -m pip install -q pybind11 "cmake>=3.24"
cmake -S lithoopt/gpu -B build/gpu -DCMAKE_BUILD_TYPE=Release \
  -DPython_EXECUTABLE="$(command -v "$PY")" \
  -Dpybind11_DIR="$("$PY" -m pybind11 --cmakedir)"
cmake --build build/gpu -j
ls -l lithoopt/gpu/_lithoopt_cuda*.so
