// Step 3b: Abbe's method with hand-written CUDA kernels + cuFFT.
//
// Same algorithm as lithoopt/sim/abbe.py:
//   spectrum = FFT(mask)                                   (once)
//   for each batch of source points:
//     fields[b] = spectrum * pupil shifted by point b      (kernel apply_pupils)
//     fields    = inverse FFT of every field in the batch  (one batched cuFFT call)
//     image    += sum over b of |fields[b]|^2              (kernel accumulate_intensity)
//   Scale by 1/(npix^2 * K): cuFFT's inverse is unnormalized (NumPy divides by npix),
//   and we average over the K source points.

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

#include "aerial.h"

#define CUDA_CHECK(call)                                                                \
  do {                                                                                  \
    cudaError_t err_ = (call);                                                          \
    if (err_ != cudaSuccess)                                                            \
      throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err_) + \
                               " (" #call ") at " __FILE__ ":" + std::to_string(__LINE__)); \
  } while (0)

#define CUFFT_CHECK(call)                                                               \
  do {                                                                                  \
    cufftResult res_ = (call);                                                          \
    if (res_ != CUFFT_SUCCESS)                                                          \
      throw std::runtime_error("cuFFT error " + std::to_string(static_cast<int>(res_)) + \
                               " (" #call ") at " __FILE__ ":" + std::to_string(__LINE__)); \
  } while (0)

namespace lithoopt {
namespace {

// One thread per pixel: real mask -> complex array (cuFFT C2C wants complex input).
__global__ void real_to_complex(const float* __restrict__ in, cufftComplex* __restrict__ out,
                                size_t n) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i < n) out[i] = make_cuComplex(in[i], 0.0f);
}

// FFT bin -> signed frequency index, in the same order as numpy.fft.fftfreq.
__device__ inline int signed_index(int k, int n) { return k < (n + 1) / 2 ? k : k - n; }

// One thread per (pixel, source point). grid.x/y cover pixels, grid.z the batch.
// The pupil test uses double precision with explicit round-to-nearest operations
// (__dmul_rn/__dadd_rn are never fused into FMA), matching NumPy's float64 arithmetic,
// so exactly the same FFT bins fall inside the lens as in the reference.
__global__ void apply_pupils(const cufftComplex* __restrict__ spectrum,
                             cufftComplex* __restrict__ fields,
                             const double2* __restrict__ shifts, int count, int ny, int nx,
                             double inv_lx, double inv_ly, double fc) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  int b = blockIdx.z;
  if (x >= nx || y >= ny || b >= count) return;
  double fx = __dmul_rn(static_cast<double>(signed_index(x, nx)), inv_lx);
  double fy = __dmul_rn(static_cast<double>(signed_index(y, ny)), inv_ly);
  double gx = __dadd_rn(fx, __dmul_rn(shifts[b].x, fc));
  double gy = __dadd_rn(fy, __dmul_rn(shifts[b].y, fc));
  bool inside = __dadd_rn(__dmul_rn(gx, gx), __dmul_rn(gy, gy)) <= __dmul_rn(fc, fc);
  size_t i = static_cast<size_t>(y) * nx + x;
  fields[static_cast<size_t>(b) * nx * ny + i] = inside ? spectrum[i] : make_cuComplex(0.0f, 0.0f);
}

// One thread per pixel: add |field|^2 of every field in the batch to the image.
__global__ void accumulate_intensity(const cufftComplex* __restrict__ fields,
                                     float* __restrict__ image, int count, size_t npix,
                                     float scale) {
  size_t i = blockIdx.x * static_cast<size_t>(blockDim.x) + threadIdx.x;
  if (i >= npix) return;
  float sum = 0.0f;
  for (int b = 0; b < count; ++b) {
    cufftComplex v = fields[static_cast<size_t>(b) * npix + i];
    sum += v.x * v.x + v.y * v.y;
  }
  image[i] += sum * scale;
}

}  // namespace

struct AerialSimulator::Impl {
  int ny = 0, nx = 0, batch = 0, device = 0;
  size_t npix = 0;
  cudaStream_t stream = nullptr;
  cufftHandle plan_fwd = 0, plan_inv = 0;
  bool have_fwd = false, have_inv = false;
  float* d_mask = nullptr;            // device: real mask
  float* d_image = nullptr;           // device: accumulated intensity
  cufftComplex* d_spectrum = nullptr; // device: FFT of the mask
  cufftComplex* d_fields = nullptr;   // device: batch of fields
  double2* d_shifts = nullptr;        // device: source points
  float* h_in = nullptr;              // pinned host buffers: fast, async copies
  float* h_out = nullptr;
  double2* h_shifts = nullptr;
  int shift_capacity = 0;
  size_t bytes = 0;
  bool closed = false;
  std::mutex mu;

  template <typename T>
  void device_alloc(T** p, size_t n) {
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(p), n * sizeof(T)));
    bytes += n * sizeof(T);
  }

  void release() noexcept {
    cudaSetDevice(device);
    if (have_inv) cufftDestroy(plan_inv);
    if (have_fwd) cufftDestroy(plan_fwd);
    have_inv = have_fwd = false;
    cudaFree(d_mask); cudaFree(d_image); cudaFree(d_spectrum); cudaFree(d_fields);
    cudaFree(d_shifts);
    cudaFreeHost(h_in); cudaFreeHost(h_out); cudaFreeHost(h_shifts);
    d_mask = d_image = nullptr; d_spectrum = d_fields = nullptr; d_shifts = nullptr;
    h_in = h_out = nullptr; h_shifts = nullptr;
    shift_capacity = 0;
    bytes = 0;
    if (stream) cudaStreamDestroy(stream);
    stream = nullptr;
  }

  void ensure_shift_capacity(int k) {
    if (k <= shift_capacity) return;
    cudaFree(d_shifts);
    cudaFreeHost(h_shifts);
    d_shifts = nullptr; h_shifts = nullptr;
    CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&d_shifts), k * sizeof(double2)));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&h_shifts), k * sizeof(double2)));
    shift_capacity = k;
  }
};

AerialSimulator::AerialSimulator(int ny, int nx, int batch, int device) : impl_(new Impl) {
  if (ny <= 0 || nx <= 0 || batch <= 0) throw std::invalid_argument("sizes must be positive");
  Impl& s = *impl_;
  s.ny = ny; s.nx = nx; s.batch = batch; s.device = device;
  s.npix = static_cast<size_t>(ny) * nx;
  try {
    CUDA_CHECK(cudaSetDevice(device));
    CUDA_CHECK(cudaStreamCreate(&s.stream));
    s.device_alloc(&s.d_mask, s.npix);
    s.device_alloc(&s.d_image, s.npix);
    s.device_alloc(&s.d_spectrum, s.npix);
    s.device_alloc(&s.d_fields, s.npix * batch);
    // Zero the field buffer once, so a short last batch never transforms uninitialized memory.
    CUDA_CHECK(cudaMemset(s.d_fields, 0, s.npix * batch * sizeof(cufftComplex)));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_in), s.npix * sizeof(float)));
    CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&s.h_out), s.npix * sizeof(float)));
    s.ensure_shift_capacity(81);

    // Plans: made once here, reused by every run() call. Row-major: (rows, cols) = (ny, nx).
    CUFFT_CHECK(cufftPlan2d(&s.plan_fwd, ny, nx, CUFFT_C2C));
    s.have_fwd = true;
    int n[2] = {ny, nx};
    CUFFT_CHECK(cufftPlanMany(&s.plan_inv, 2, n, nullptr, 1, 0, nullptr, 1, 0, CUFFT_C2C, batch));
    s.have_inv = true;
    CUFFT_CHECK(cufftSetStream(s.plan_fwd, s.stream));
    CUFFT_CHECK(cufftSetStream(s.plan_inv, s.stream));
    size_t work = 0;
    if (cufftGetSize(s.plan_inv, &work) == CUFFT_SUCCESS) s.bytes += work;
  } catch (...) {
    s.release();
    throw;
  }
}

AerialSimulator::~AerialSimulator() { impl_->release(); }

void AerialSimulator::close() {
  std::lock_guard<std::mutex> lock(impl_->mu);  // waits for a run() in another thread
  impl_->release();
  impl_->closed = true;
}

bool AerialSimulator::closed() const { return impl_->closed; }

void AerialSimulator::run(const float* mask, const double* source, int num_points, double dx,
                          double cutoff, float* out) {
  if (num_points < 1) throw std::invalid_argument("need at least one source point");
  Impl& s = *impl_;
  std::lock_guard<std::mutex> lock(s.mu);
  if (s.closed) throw std::runtime_error("this simulator was closed; make a new one");
  CUDA_CHECK(cudaSetDevice(s.device));
  s.ensure_shift_capacity(num_points);

  // Copy in: mask and source points (host -> pinned -> device).
  std::memcpy(s.h_in, mask, s.npix * sizeof(float));
  for (int k = 0; k < num_points; ++k) s.h_shifts[k] = make_double2(source[2 * k], source[2 * k + 1]);
  CUDA_CHECK(cudaMemcpyAsync(s.d_mask, s.h_in, s.npix * sizeof(float), cudaMemcpyHostToDevice, s.stream));
  CUDA_CHECK(cudaMemcpyAsync(s.d_shifts, s.h_shifts, num_points * sizeof(double2),
                             cudaMemcpyHostToDevice, s.stream));

  // Spectrum of the mask, once.
  const int threads = 256;
  const unsigned blocks = static_cast<unsigned>((s.npix + threads - 1) / threads);
  real_to_complex<<<blocks, threads, 0, s.stream>>>(s.d_mask, s.d_spectrum, s.npix);
  CUDA_CHECK(cudaGetLastError());
  CUFFT_CHECK(cufftExecC2C(s.plan_fwd, s.d_spectrum, s.d_spectrum, CUFFT_FORWARD));
  CUDA_CHECK(cudaMemsetAsync(s.d_image, 0, s.npix * sizeof(float), s.stream));

  const double inv_lx = 1.0 / (static_cast<double>(s.nx) * dx);  // like numpy: 1 / (n * d)
  const double inv_ly = 1.0 / (static_cast<double>(s.ny) * dx);
  const float scale =
      static_cast<float>(1.0 / (static_cast<double>(s.npix) * static_cast<double>(s.npix) * num_points));
  const dim3 block2d(16, 16);
  for (int start = 0; start < num_points; start += s.batch) {
    const int count = std::min(s.batch, num_points - start);
    const dim3 grid((s.nx + 15) / 16, (s.ny + 15) / 16, count);
    apply_pupils<<<grid, block2d, 0, s.stream>>>(s.d_spectrum, s.d_fields, s.d_shifts + start,
                                                 count, s.ny, s.nx, inv_lx, inv_ly, cutoff);
    CUDA_CHECK(cudaGetLastError());
    // Transforms all `batch` slots; slots >= count hold old data and are not accumulated.
    CUFFT_CHECK(cufftExecC2C(s.plan_inv, s.d_fields, s.d_fields, CUFFT_INVERSE));
    accumulate_intensity<<<blocks, threads, 0, s.stream>>>(s.d_fields, s.d_image, count, s.npix, scale);
    CUDA_CHECK(cudaGetLastError());
  }

  // Copy out, then wait for the GPU to finish everything queued on our stream.
  CUDA_CHECK(cudaMemcpyAsync(s.h_out, s.d_image, s.npix * sizeof(float), cudaMemcpyDeviceToHost, s.stream));
  CUDA_CHECK(cudaStreamSynchronize(s.stream));
  std::memcpy(out, s.h_out, s.npix * sizeof(float));
}

int AerialSimulator::ny() const { return impl_->ny; }
int AerialSimulator::nx() const { return impl_->nx; }
int AerialSimulator::batch() const { return impl_->batch; }
int AerialSimulator::device() const { return impl_->device; }
std::size_t AerialSimulator::device_bytes() const { return impl_->bytes; }

int device_count() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess) {
    cudaGetLastError();  // clear the error so later calls are not affected
    return 0;
  }
  return n;
}

void mem_get_info(int device, std::size_t* free_bytes, std::size_t* total_bytes) {
  CUDA_CHECK(cudaSetDevice(device));
  CUDA_CHECK(cudaMemGetInfo(free_bytes, total_bytes));
}

}  // namespace lithoopt
