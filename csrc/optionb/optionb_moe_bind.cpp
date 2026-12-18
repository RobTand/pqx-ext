// SPDX-License-Identifier: MIT
// Python module pqx_ext._optionb: the OptionBMoePlan class (alias MixedRateMoEPlan), pybind11 kept out of nvcc.
#include <torch/extension.h>
#include "optionb_moe_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    py::class_<OptionBMoePlan>(m, "OptionBMoePlan")
        .def(py::init<int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t, int64_t,
                      const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const at::Tensor&, const at::Tensor&, const at::Tensor&,
                      const c10::optional<at::Tensor>&, const c10::optional<at::Tensor>&,
                      const c10::optional<at::Tensor>&,
                      const std::string&, double, double, bool>(),
             py::arg("Hi"), py::arg("H"), py::arg("I"), py::arg("Ho"), py::arg("H_out"), py::arg("E"),
             py::arg("topk_max"), py::arg("max_bsz"),
             py::arg("g_trellis"), py::arg("g_suh"), py::arg("g_svh"),
             py::arg("u_trellis"), py::arg("u_suh"), py::arg("u_svh"),
             py::arg("d_trellis"), py::arg("d_suh"), py::arg("d_svh"),
             py::arg("k2_gate"), py::arg("k2_up"), py::arg("k2_down"),
             py::arg("g_bias") = py::none(), py::arg("u_bias") = py::none(), py::arg("d_bias") = py::none(),
             py::arg("act") = "silu", py::arg("act_limit") = 0.0, py::arg("act_limit2") = 0.0, py::arg("gated") = true)
        .def("run", &OptionBMoePlan::run, py::arg("x"), py::arg("sel"), py::arg("rw"), py::arg("out"),
             py::arg("mode") = "auto")
        .def("resolved_mode", &OptionBMoePlan::resolved_mode, py::arg("bsz"), py::arg("topk"), py::arg("mode") = "auto")
        .def("poison_scratch", &OptionBMoePlan::poison_scratch)
        .def("reset_counters", &OptionBMoePlan::reset_counters)
        .def("info", &OptionBMoePlan::info);
    m.attr("MixedRateMoEPlan") = m.attr("OptionBMoePlan");
    m.def("is_valid_k2", &optionb_is_valid_k2, py::arg("k2"));
    m.def("info", [] {
        py::dict d;
        d["module"] = "_optionb"; d["is_hip"] = optionb_is_hip(); d["has_mma"] = 1;   // emulated MMA on ROCm
        d["stage_bufs"] = optionb_stage_bufs();
        return d;
    });
}
