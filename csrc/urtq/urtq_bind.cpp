// SPDX-License-Identifier: MIT
// Python module pqx_ext._urtq: the URTQ serving ABIs 1 and 2 (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "urtq/urtq_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("URTQ1_ABI_VERSION") = kUrtq1AbiVersion;
    m.attr("URTQ1_ABI_VERSIONS") = py::make_tuple(1, 2);
    m.def("urtq1_target", &urtq1_target, py::arg("device"));
    m.def("_codeword_into", &urtq_codeword_into, py::arg("out"));
    m.def("mxfp4_plane", &mxfp4_plane, py::arg("scales"), py::arg("weights"));
    py::class_<Mxfp4LatticePlan>(m, "Mxfp4LatticePlan")
        .def(py::init<const at::Tensor&, const at::Tensor&>(), py::arg("trellis"), py::arg("plane"))
        .def("decode_into", &Mxfp4LatticePlan::decode_into, py::arg("out"))
        .def("run_into", &Mxfp4LatticePlan::run_into, py::arg("x"), py::arg("out"))
        .def("resident_tensors", &Mxfp4LatticePlan::resident_tensors);
    py::class_<Mxfp4MoePlan>(m, "Mxfp4MoePlan")
        .def(py::init<const std::vector<at::Tensor>&, const std::vector<at::Tensor>&, const at::Tensor&, int64_t, int64_t, int64_t, double, bool>(),
             py::arg("trellises"), py::arg("planes"), py::arg("g2l"), py::arg("H"), py::arg("I"), py::arg("topk"),
             py::arg("limit") = 10.0, py::arg("round_expert_bf16") = true)
        .def("workspace_bytes", &Mxfp4MoePlan::workspace_bytes, py::arg("rows"))
        .def("run_into", &Mxfp4MoePlan::run_into, py::arg("x"), py::arg("ids"), py::arg("weights"), py::arg("terms"), py::arg("work"))
        .def("resident_tensors", &Mxfp4MoePlan::resident_tensors);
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
    using Tensors = const std::vector<at::Tensor>&;
    using Ints = const std::vector<int64_t>&;
    py::class_<Urtq1LinearPlanV2, Urtq1LinearPlan>(m, "Urtq1LinearPlanV2")
        .def(py::init<Tensors, Tensors, Tensors, const std::vector<std::string>&, bool, Ints>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("act") = std::vector<std::string>{},
             py::arg("grouped") = false, py::kw_only(), py::arg("k4").noconvert());
    py::class_<Urtq1MoePlanV2, Urtq1MoePlan>(m, "Urtq1MoePlanV2")
        .def(py::init<Tensors, Tensors, Tensors, Ints, Ints, const at::Tensor&, int64_t, int64_t, int64_t,
                      const std::string&, double, bool, bool, Ints>(),
             py::arg("trellises"), py::arg("su"), py::arg("sv"), py::arg("codec"), py::arg("rotation"),
             py::arg("g2l"), py::arg("H"), py::arg("I"), py::arg("topk"), py::arg("activation"), py::arg("limit"),
             py::arg("reference") = false, py::arg("round_expert_bf16") = true, py::kw_only(), py::arg("k4").noconvert());
    m.def("info", [] {
        py::dict d;
        const int hip = urtq_is_hip();
        d["module"] = "_urtq"; d["is_hip"] = hip; d["has_mma"] = 1;   // MMA on CUDA, WMMA on RDNA 3/3.5/4 (gfx11/gfx12)
        d["abi"] = kUrtq1AbiVersion;
        return d;
    });
}
