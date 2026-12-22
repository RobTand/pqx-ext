// SPDX-License-Identifier: MIT
// Python module pqx_ext._utq_encode: the UTQ encoder (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "utq_encode/utq_encode_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("utq_trellis_search", &utq_trellis_search, py::arg("x"), py::arg("gain"), py::arg("k2"), py::arg("codes_out"),
          py::arg("values_out"), py::arg("work"), py::kw_only(), py::arg("prev") = py::none(), py::arg("cut") = 0,
          py::arg("affine") = false, py::arg("status") = py::none());
    m.def("utq_trellis_search_workspace_bytes", &utq_trellis_search_workspace_bytes, py::arg("tiles"), py::arg("k2"));
    m.def("utq_pack", &utq_pack, py::arg("windows"), py::arg("k2"), py::arg("out"), py::kw_only(),
          py::arg("status") = py::none());
    m.def("utq_codeword_table", &utq_codeword_table, py::arg("device"));
    m.def("info", [] {
        py::dict d;
        d["module"] = "_utq_encode"; d["is_hip"] = utq_encode_is_hip();
        return d;
    });
}
