# Step 3b build: CUDA kernels + cuFFT + pybind11 binding.
# Use scripts/build_cuda.sh (it passes the Python and pybind11 paths).
cmake_minimum_required(VERSION 3.24)
project(lithoopt_cuda LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(CMAKE_CUDA_ARCHITECTURES native)  # compile for the GPU(s) in this machine
endif()

find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
find_package(pybind11 CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)

pybind11_add_module(_lithoopt_cuda MODULE NO_EXTRAS csrc/binding.cpp csrc/aerial.cu)
target_link_libraries(_lithoopt_cuda PRIVATE CUDA::cudart CUDA::cufft)
# Put the built module next to cuda_backend.py so `from . import _lithoopt_cuda` finds it.
set_target_properties(_lithoopt_cuda PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}")
