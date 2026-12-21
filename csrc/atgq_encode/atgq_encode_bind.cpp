// SPDX-License-Identifier: MIT
// Python module pqx_ext._atgq_encode: the ATGQ encoder (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "atgq_encode/atgq_encode_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("atgq_trellis_search", &atgq_trellis_search, py::arg("x"), py::arg("gain"), py::arg("k2"), py::arg("codes_out"),
          py::arg("values_out"), py::arg("work"), py::kw_only(), py::arg("prev") = py::none(), py::arg("cut") = 0,
          py::arg("affine") = false, py::arg("status") = py::none());
    m.def("atgq_trellis_search_workspace_bytes", &atgq_trellis_search_workspace_bytes, py::arg("tiles"), py::arg("k2"));
    m.def("atgq_pack", &atgq_pack, py::arg("windows"), py::arg("k2"), py::arg("out"), py::kw_only(),
          py::arg("status") = py::none());
    m.def("atgq_codeword_table", &atgq_codeword_table, py::arg("device"));
    m.def("info", [] {
        py::dict d;
        d["module"] = "_atgq_encode"; d["is_hip"] = atgq_encode_is_hip();
        return d;
    });
}
