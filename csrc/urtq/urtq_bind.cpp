// SPDX-License-Identifier: MIT
// Python module pqx_ext._urtq: the URTQ serving ABI v1 (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "urtq/urtq_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("URTQ1_ABI_VERSION") = kUrtq1AbiVersion;
    m.def("urtq1_target", &urtq1_target, py::arg("device"));
    m.def("_codeword_into", &urtq_codeword_into, py::arg("out"));
    py::class_<Urtq1LinearPlan>(m, "Urtq1LinearPlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                      const std::vector<int64_t>&, const std::vector<std::string>&, bool>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("k2"), py::arg("act") = std::vector<std::string>{},
             py::arg("grouped") = false)
        .def("activation_formats", &Urtq1LinearPlan::activation_formats, py::arg("rows") = -1)
        .def("workspace_bytes", &Urtq1LinearPlan::workspace_bytes, py::arg("rows"), py::arg("selected"))
        .def("run_into", &Urtq1LinearPlan::run_into, py::arg("x"), py::arg("out"), py::arg("work"), py::arg("bias") = py::none())
        .def("columns_into", &Urtq1LinearPlan::columns_into, py::arg("x"), py::arg("ids"), py::arg("out"), py::arg("work"),
             py::arg("bias") = py::none())
        .def("decode_tiles_into", &Urtq1LinearPlan::decode_tiles_into, py::arg("tile_ids"), py::arg("out"))
        .def("resident_tensors", &Urtq1LinearPlan::resident_tensors)
        .def("info", &Urtq1LinearPlan::info);
    py::class_<Urtq1MoePlan>(m, "Urtq1MoePlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const std::vector<at::Tensor>&,
                      const std::vector<int64_t>&, const std::vector<int64_t>&, const std::vector<int64_t>&, const at::Tensor&,
                      int64_t, int64_t, int64_t, const std::string&, double, bool, bool>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("codec"), py::arg("k2"), py::arg("rotation"),
             py::arg("g2l"), py::arg("H"), py::arg("I"), py::arg("topk"), py::arg("activation"), py::arg("limit"),
             py::arg("reference") = false, py::arg("round_expert_bf16") = true)
        .def("workspace_bytes", &Urtq1MoePlan::workspace_bytes, py::arg("rows"))
        .def("run_into", &Urtq1MoePlan::run_into, py::arg("x"), py::arg("ids"), py::arg("weights"), py::arg("out"), py::arg("work"))
        .def("resident_tensors", &Urtq1MoePlan::resident_tensors);
    m.def("info", [] {
        py::dict d;
        const int hip = urtq_is_hip();
        d["module"] = "_urtq"; d["is_hip"] = hip; d["has_mma"] = 1;   // MMA on CUDA, WMMA on RDNA 3/3.5/4 (gfx11/gfx12)
        d["abi"] = kUrtq1AbiVersion;
        return d;
    });
}
