// SPDX-License-Identifier: MIT
// Python module pqx_ext._utq: the UTQ serving ABI v1 (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "utq/utq_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("UTQ1_ABI_VERSION") = kUtq1AbiVersion;
    m.def("utq1_target", &utq1_target, py::arg("device"));
    m.def("_codeword_into", &utq_codeword_into, py::arg("out"));
    py::class_<Utq1LinearPlan>(m, "Utq1LinearPlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                      const std::vector<int64_t>&, const std::vector<std::string>&>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("k2"), py::arg("act") = std::vector<std::string>{})
        .def("activation_formats", &Utq1LinearPlan::activation_formats, py::arg("rows") = -1)
        .def("workspace_bytes", &Utq1LinearPlan::workspace_bytes, py::arg("rows"), py::arg("selected"))
        .def("run_into", &Utq1LinearPlan::run_into, py::arg("x"), py::arg("out"), py::arg("work"), py::arg("bias") = py::none())
        .def("columns_into", &Utq1LinearPlan::columns_into, py::arg("x"), py::arg("ids"), py::arg("out"), py::arg("work"),
             py::arg("bias") = py::none())
        .def("decode_tiles_into", &Utq1LinearPlan::decode_tiles_into, py::arg("tile_ids"), py::arg("out"))
        .def("resident_tensors", &Utq1LinearPlan::resident_tensors)
        .def("info", &Utq1LinearPlan::info);
    py::class_<Utq1MoePlan>(m, "Utq1MoePlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                      const std::vector<int64_t>&, const std::vector<int64_t>&, const std::vector<int64_t>&, const at::Tensor&,
                      int64_t, int64_t, int64_t, const std::string&, double>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("codec"), py::arg("k2"), py::arg("rotation"),
             py::arg("g2l"), py::arg("H"), py::arg("I"), py::arg("topk"), py::arg("activation"), py::arg("limit"))
        .def("workspace_bytes", &Utq1MoePlan::workspace_bytes, py::arg("rows"))
        .def("run_into", &Utq1MoePlan::run_into, py::arg("x"), py::arg("ids"), py::arg("weights"), py::arg("out"), py::arg("work"))
        .def("resident_tensors", &Utq1MoePlan::resident_tensors);
    m.def("info", [] {
        py::dict d;
        const int hip = utq_is_hip();
        d["module"] = "_utq"; d["is_hip"] = hip; d["has_mma"] = 1;   // MMA on CUDA, WMMA on RDNA 3/3.5/4 (gfx11/gfx12)
        d["abi"] = kUtq1AbiVersion;
        return d;
    });
}
