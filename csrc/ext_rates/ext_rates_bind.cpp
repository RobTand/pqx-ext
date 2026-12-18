// SPDX-License-Identifier: MIT
// Python module pqx_ext._ext_rates: the ExtRatesPlan class (pybind11 kept out of nvcc).
// The kernels behind it are adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp).
#include <torch/extension.h>
#include "ext_rates_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    py::class_<ExtRatesPlan>(m, "ExtRatesPlan")
        .def(py::init<const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                      const c10::optional<at::Tensor>&, int64_t, int64_t, int64_t, bool, int64_t, double, double>(),
             py::arg("trellis"), py::arg("suh"), py::arg("svh"), py::arg("k2"), py::arg("in_features"),
             py::arg("out_features"), py::arg("has_out_had") = true, py::arg("max_rows") = 8,
             py::arg("out_scale") = 1.0, py::arg("out_scale2") = 1.0)
        .def("gemv", &ExtRatesPlan::gemv, py::arg("x"), py::arg("out"))
        .def("mma", &ExtRatesPlan::mma, py::arg("x"), py::arg("out"))
        .def("reconstruct", &ExtRatesPlan::reconstruct, py::arg("out"), py::arg("fmt"),
             py::arg("lut") = py::none(), py::arg("transposed") = false)
        .def("poison_scratch", &ExtRatesPlan::poison_scratch)
        .def("info", &ExtRatesPlan::info);
    m.def("is_serving_k2", &ext_rates_is_serving_k2, py::arg("k2"));
    m.def("info", [] {
        py::dict d;
        const int hip = ext_rates_is_hip();
        d["module"] = "_ext_rates"; d["is_hip"] = hip; d["has_mma"] = hip ? 0 : 1;   // mma refuses by name on HIP
        d["stage_bufs"] = ext_rates_stage_bufs();
        return d;
    });
}
