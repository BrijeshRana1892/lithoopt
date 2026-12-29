// pybind11 binding: exposes lithoopt::AerialSimulator to Python as
// lithoopt.gpu._lithoopt_cuda.AerialSimulator.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <stdexcept>
#include <vector>

#include "aerial.h"

namespace py = pybind11;
using lithoopt::AerialSimulator;

using FloatArray = py::array_t<float, py::array::c_style | py::array::forcecast>;
using DoubleArray = py::array_t<double, py::array::c_style | py::array::forcecast>;

static py::array_t<float> run(AerialSimulator& sim, FloatArray mask, double dx, double cutoff,
                              DoubleArray source) {
  if (mask.ndim() != 2 || mask.shape(0) != sim.ny() || mask.shape(1) != sim.nx())
    throw std::invalid_argument("mask shape does not match this simulator");
  if (source.ndim() != 2 || source.shape(1) != 2 || source.shape(0) < 1)
    throw std::invalid_argument("source must have shape (K, 2)");
  py::array_t<float> result(std::vector<py::ssize_t>{sim.ny(), sim.nx()});
  const float* m = mask.data();
  const double* s = source.data();
  const int k = static_cast<int>(source.shape(0));
  float* out = result.mutable_data();
  {
    // The arrays stay alive (we hold references), so the GPU work can run without the
    // GIL: other Python threads (e.g. other GPU workers in step 4) keep running.
    py::gil_scoped_release release;
    sim.run(m, s, k, dx, cutoff, out);
  }
  return result;
}

PYBIND11_MODULE(_lithoopt_cuda, m) {
  m.doc() = "LithoOpt step 3b: aerial image with CUDA kernels + cuFFT";
  py::class_<AerialSimulator>(m, "AerialSimulator")
      .def(py::init<int, int, int, int>(), py::arg("ny"), py::arg("nx"), py::arg("batch") = 16,
           py::arg("device") = 0)
      .def("run", &run, py::arg("mask"), py::arg("dx"), py::arg("cutoff"), py::arg("source"))
      .def("close", &AerialSimulator::close, py::call_guard<py::gil_scoped_release>(),
           "Free this simulator's GPU memory now; later run() calls raise.")
      .def_property_readonly("closed", &AerialSimulator::closed)
      .def_property_readonly("shape", [](const AerialSimulator& s) { return py::make_tuple(s.ny(), s.nx()); })
      .def_property_readonly("batch", &AerialSimulator::batch)
      .def_property_readonly("device", &AerialSimulator::device)
      .def_property_readonly("device_bytes", &AerialSimulator::device_bytes);
  m.def("device_count", &lithoopt::device_count);
  m.def("mem_get_info", [](int device) {
        std::size_t free_b = 0, total_b = 0;
        lithoopt::mem_get_info(device, &free_b, &total_b);
        return py::make_tuple(free_b, total_b);
      }, py::arg("device") = 0);
}
