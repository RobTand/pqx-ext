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
    py::class_<Atgq1MoePlan>(m, "Atgq1MoePlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                      const std::vector<int64_t>&, const std::vector<int64_t>&, const std::vector<int64_t>&, const at::Tensor&,
                      int64_t, int64_t, int64_t, const std::string&, double>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("codec"), py::arg("k2"), py::arg("rotation"),
             py::arg("g2l"), py::arg("H"), py::arg("I"), py::arg("topk"), py::arg("activation"), py::arg("limit"))
        .def("workspace_bytes", &Atgq1MoePlan::workspace_bytes, py::arg("rows"))
        .def("run_into", &Atgq1MoePlan::run_into, py::arg("x"), py::arg("ids"), py::arg("weights"), py::arg("out"), py::arg("work"))
        .def("resident_tensors", &Atgq1MoePlan::resident_tensors);
    m.def("info", [] {
        py::dict d;
        const int hip = atgq_is_hip();
        d["module"] = "_atgq"; d["is_hip"] = hip; d["has_mma"] = 1;   // MMA on CUDA, WMMA on gfx1201
        d["abi"] = kAtgq1AbiVersion;
        return d;
    });
}
