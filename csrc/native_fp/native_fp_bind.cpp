// SPDX-License-Identifier: MIT
// Pybind11 module bindings for pqx_ext._native_fp.

#include <torch/extension.h>
#include "native_fp/native_fp_guards.h"
#include "native_fp/native_fp_plan.h"

static py::dict caps_to_dict(const NativeFpCaps& c)
{
    py::dict d;
    d["abi_version"] = c.abi_version;
    d["backend"] = c.backend;
    d["arch"] = c.arch;
    d["device_name"] = c.device_name;
    d["warp_size"] = c.warp_size;
    d["sm_count"] = c.sm_count;
    d["is_uma"] = static_cast<bool>(c.is_uma);
    d["is_unified_memory"] = static_cast<bool>(c.is_uma);
    d["max_smem_per_sm"] = c.max_smem_per_sm;
    d["max_smem_per_block"] = c.max_smem_per_block;
    d["has_hw_fp4"] = static_cast<bool>(c.has_hw_fp4);
    d["has_hw_mxfp4"] = static_cast<bool>(c.has_hw_mxfp4);
    d["has_hw_fp8"] = static_cast<bool>(c.has_hw_fp8);
    d["has_hw_fp16_tc"] = static_cast<bool>(c.has_hw_fp16_tc);
    d["decode_m_threshold"] = kNfpGemvMaxM;
    d["hw_fp8_m_threshold"] = kNfpHwFp8MinM;
    d["hw_fp4_m_threshold"] = kNfpHwFp4MinM;
    return d;
}

static py::dict module_info()
{
    py::dict d;
    d["module"] = "_native_fp";
    d["abi_version"] = kNfpAbiVersion;
    d["is_hip"] = nfp_is_hip();
    d["has_mma"] = 1;
    d["stage_bufs"] = nfp_is_hip() ? 1 : 2;
    return d;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("NATIVE_FP_ABI_VERSION") = kNfpAbiVersion;
    m.attr("FMT_NVFP4") = static_cast<int>(kNfpFmtNvfp4);
    m.attr("FMT_MXFP4") = static_cast<int>(kNfpFmtMxfp4);
    m.attr("FMT_FP8_CHANNEL") = static_cast<int>(kNfpFmtFp8Channel);
    m.attr("FMT_FP8_BLOCK") = static_cast<int>(kNfpFmtFp8Block);
    m.attr("FMT_MXFP8") = static_cast<int>(kNfpFmtMxfp8);
    m.attr("FMT_BF16") = static_cast<int>(kNfpFmtBf16);
    m.attr("FMT_FP16") = static_cast<int>(kNfpFmtFp16);

    m.attr("ACT_SILU") = static_cast<int>(kNfpActSilu);
    m.attr("ACT_GELU") = static_cast<int>(kNfpActGelu);
    m.attr("ACT_RELU2") = static_cast<int>(kNfpActRelu2);
    m.attr("ACT_SWIGLU_OAI") = static_cast<int>(kNfpActSwigluOai);

    m.attr("BACKEND_AUTO") = static_cast<int>(kNfpBackendAuto);
    m.attr("BACKEND_GEMV") = static_cast<int>(kNfpBackendGemv);
    m.attr("BACKEND_DEQUANT_BLAS") = static_cast<int>(kNfpBackendDequantBlas);
    m.attr("BACKEND_HW_FP8") = static_cast<int>(kNfpBackendHwFp8);
    m.attr("BACKEND_HW_FP4") = static_cast<int>(kNfpBackendHwFp4);

    m.def("info", &module_info, "Build facts of pqx_ext._native_fp");
    m.def("device_capabilities", [](int64_t device) { return caps_to_dict(nfp_device_capabilities(device)); },
          py::arg("device") = -1);
    m.def("prepare_blas_device", &nfp_prepare_blas_device, py::arg("device") = 0);
    m.def("linear_workspace_bytes", &nfp_linear_workspace_bytes_host,
          py::arg("m"), py::arg("n"), py::arg("k"), py::arg("fmt"),
          py::arg("out_elem_bytes") = 2, py::arg("backend") = static_cast<int64_t>(kNfpBackendAuto));

    m.def("dequant_into", &nfp_dequant_into,
          py::arg("weight"), py::arg("weight_scale"), py::arg("weight_global_scale"),
          py::arg("fmt"), py::arg("out"));
    m.def("gemv_into", &nfp_gemv_into,
          py::arg("x"), py::arg("weight"), py::arg("weight_scale"),
          py::arg("weight_global_scale"), py::arg("bias"),
          py::arg("fmt"), py::arg("out"), py::arg("work"));
    m.def("dequant_blas_into", &nfp_dequant_blas_into,
          py::arg("x"), py::arg("weight"), py::arg("weight_scale"),
          py::arg("weight_global_scale"), py::arg("bias"),
          py::arg("fmt"), py::arg("out"), py::arg("work"));
    m.def("hw_fp8_gemm_into", &nfp_hw_fp8_gemm_into,
          py::arg("x"), py::arg("weight"), py::arg("weight_scale"),
          py::arg("bias"), py::arg("fmt"), py::arg("out"), py::arg("work"));
    m.def("hw_fp4_gemm_into", &nfp_hw_fp4_gemm_into,
          py::arg("x"), py::arg("weight"), py::arg("weight_scale"),
          py::arg("weight_global_scale"), py::arg("input_global_scale"),
          py::arg("bias"), py::arg("fmt"), py::arg("out"), py::arg("work"));

    py::class_<NativeFpMoeDevicePlan>(m, "NativeFpMoeDevicePlan")
        .def(py::init<
                 const std::vector<at::Tensor>&,
                 const std::vector<std::optional<at::Tensor>>&,
                 const std::vector<std::optional<at::Tensor>>&,
                 const std::vector<at::Tensor>&,
                 const std::vector<std::optional<at::Tensor>>&,
                 const std::vector<std::optional<at::Tensor>>&,
                 const std::vector<int64_t>&,
                 const std::optional<at::Tensor>&,
                 int64_t, int64_t, int64_t, double>(),
             py::arg("gate_up_weights"),
             py::arg("gate_up_scales"),
             py::arg("gate_up_global_scales"),
             py::arg("down_weights"),
             py::arg("down_scales"),
             py::arg("down_global_scales"),
             py::arg("expert_formats"),
             py::arg("g2l"),
             py::arg("h"),
             py::arg("i_dim"),
             py::arg("act_kind"),
             py::arg("limit") = 0.0)
        .def("workspace_bytes", &NativeFpMoeDevicePlan::workspace_bytes,
             py::arg("rows"), py::arg("topk"), py::arg("elem_bytes") = 2)
        .def("run_into", &NativeFpMoeDevicePlan::run_into,
             py::arg("x"), py::arg("topk_ids"), py::arg("topk_weights"),
             py::arg("out"), py::arg("work"), py::arg("mode") = 0, py::arg("accumulate") = false)
        .def("resident_tensors", &NativeFpMoeDevicePlan::resident_tensors)
        .def("info", &NativeFpMoeDevicePlan::info);
}
