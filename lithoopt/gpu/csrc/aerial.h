// Step 3b: aerial image on the GPU with hand-written CUDA kernels + cuFFT.
// Plain C++ interface (no CUDA types), so the pybind11 binding compiles with the
// normal C++ compiler and only aerial.cu goes through nvcc.
#pragma once

#include <cstddef>
#include <memory>

namespace lithoopt {

class AerialSimulator {
 public:
  // Allocates GPU buffers and cuFFT plans for ny x nx images, transforming `batch`
  // source points per inverse FFT call, on GPU number `device`.
  AerialSimulator(int ny, int nx, int batch, int device);
  ~AerialSimulator();
  AerialSimulator(const AerialSimulator&) = delete;
  AerialSimulator& operator=(const AerialSimulator&) = delete;

  // mask: ny*nx floats, row-major (1 = clear, 0 = chrome).
  // source: num_points (sx, sy) pairs in sigma units. dx: pixel size in nm.
  // cutoff: NA / wavelength in 1/nm. out: ny*nx floats, clear mask -> 1.0.
  // Thread-safe (one call at a time per simulator); does not need the Python GIL.
  void run(const float* mask, const double* source, int num_points, double dx,
           double cutoff, float* out);

  // Frees the GPU buffers, pinned host buffers, cuFFT plans and stream right now,
  // like closing a file. Later run() calls throw. Safe to call more than once.
  // Python frees an object only when nothing refers to it any more; close() does not
  // wait for that (e.g. a profiler holding Python stack frames keeps objects alive).
  void close();
  bool closed() const;

  int ny() const;
  int nx() const;
  int batch() const;
  int device() const;
  std::size_t device_bytes() const;  // GPU memory this simulator allocated itself

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

int device_count();
void mem_get_info(int device, std::size_t* free_bytes, std::size_t* total_bytes);

}  // namespace lithoopt
