// SPDX-License-Identifier: MIT
// Python module pqx_ext._atgq: the ATGQ serving ABI v1 (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "atgq/atgq_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("ATGQ1_ABI_VERSION") = kAtgq1AbiVersion;
    m.def("atgq1_target", &atgq1_target, py::arg("device"));
    m.def("_codeword_into", &atgq_codeword_into, py::arg("out"));
    py::class_<Atgq1LinearPlan>(m, "Atgq1LinearPlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                      const std::vector<int64_t>&>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("k2"))
        .def("workspace_bytes", &Atgq1LinearPlan::workspace_bytes, py::arg("rows"), py::arg("selected"))
        .def("run_into", &Atgq1LinearPlan::run_into, py::arg("x"), py::arg("out"), py::arg("work"), py::arg("bias") = py::none())
        .def("columns_into", &Atgq1LinearPlan::columns_into, py::arg("x"), py::arg("ids"), py::arg("out"), py::arg("work"),
             py::arg("bias") = py::none())
        .def("decode_tiles_into", &Atgq1LinearPlan::decode_tiles_into, py::arg("tile_ids"), py::arg("out"))
        .def("resident_tensors", &Atgq1LinearPlan::resident_tensors)
        .def("info", &Atgq1LinearPlan::info);
    m.def("info", [] {
        py::dict d;
        const int hip = atgq_is_hip();
        d["module"] = "_atgq"; d["is_hip"] = hip; d["has_mma"] = 1;   // MMA on CUDA, WMMA on gfx1201
        d["abi"] = kAtgq1AbiVersion;
        return d;
    });
}
