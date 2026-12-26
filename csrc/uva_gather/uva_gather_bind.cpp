// SPDX-License-Identifier: MIT

#include <torch/extension.h>
#include "uva_gather/uva_gather_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("UVA_GATHER_ABI_VERSION") = kUvaGatherAbiVersion;
    m.attr("OOB_ZERO_MASK") = int(kUvaOobZeroMask);
    m.attr("OOB_SENTINEL_MINUS1") = int(kUvaOobSentinelMinus1);
    m.attr("CODEC_RAW16") = int(kUvaCodecRaw16);
    m.attr("CODEC_FP8_E8M0") = int(kUvaCodecFp8E8M0);
    m.attr("CODEC_FP8_ROWSCALE") = int(kUvaCodecFp8RowScale);

    m.def("info", [] {
        py::dict d;
        d["module"] = "_uva_gather";
        d["abi_version"] = kUvaGatherAbiVersion;
        d["is_hip"] = uva_is_hip();
        return d;
    });
    m.def("uva_device_capabilities", [](int device) {
        const auto c = uva_device_capabilities(device);
        py::dict d;
        d["is_hip"] = uva_is_hip();
        d["device_index"] = device;
        d["device_name"] = c.name;
        d["integrated"] = c.integrated;
        d["is_uma"] = c.is_uma;
        d["unified_addressing"] = c.unified_addressing;
        d["can_map_host_memory"] = c.can_map_host_memory;
        d["discrete_uva_eligible"] = c.eligible();
        d["multi_processor_count"] = c.multi_processor_count;
        d["total_global_mem"] = c.total_global_mem;
        return d;
    }, py::arg("device_index"));

    using Plan = UvaRowTablePlan;
    py::class_<Plan>(m, "UvaRowTablePlan")
        .def_static("from_raw16", [](const at::Tensor& w, int d, int64_t o, bool check) {
            return Plan::bind(kUvaCodecRaw16, w, {}, d, o, check);
        }, py::arg("weight"), py::arg("device_index"), py::arg("row_offset") = 0, py::arg("run_canary") = true)
        .def_static("from_fp8_e8m0", [](const at::Tensor& w, const at::Tensor& s, int d, int64_t o, bool check) {
            return Plan::bind(kUvaCodecFp8E8M0, w, s, d, o, check);
        }, py::arg("weight"), py::arg("scale"), py::arg("device_index"), py::arg("row_offset") = 0,
           py::arg("run_canary") = true)
        .def_static("from_fp8_rowscale", [](const at::Tensor& w, const at::Tensor& s, int d, int64_t o, bool check) {
            return Plan::bind(kUvaCodecFp8RowScale, w, s, d, o, check);
        }, py::arg("weight"), py::arg("row_scale"), py::arg("device_index"), py::arg("row_offset") = 0,
           py::arg("run_canary") = true)
        .def("gather_into", &Plan::gather_into, py::arg("row_ids"), py::arg("out"),
             py::arg("oob_policy") = int(kUvaOobZeroMask), py::arg("oob_count") = py::none())
        .def("close", &Plan::close, py::arg("sync_device") = true)
        .def_property_readonly("codec", &Plan::codec)
        .def_property_readonly("device_index", &Plan::device_index)
        .def_property_readonly("row_offset", &Plan::row_offset)
        .def_property_readonly("num_rows", &Plan::num_rows)
        .def_property_readonly("dim", &Plan::dim)
        .def_property_readonly("is_closed", &Plan::is_closed)
        .def_property_readonly("weight_nbytes", &Plan::weight_nbytes)
        .def_property_readonly("scale_nbytes", &Plan::scale_nbytes);
}
