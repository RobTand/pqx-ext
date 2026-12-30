// SPDX-License-Identifier: MIT
// Python module pqx_ext._urtq_encode: the URTQ encoder (pybind11 kept out of nvcc).
#include <torch/extension.h>
#include "urtq_encode/urtq_encode_plan.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("mxfp4_workspace_bytes", &mxfp4_workspace_bytes, py::arg("tiles"), py::arg("k4").noconvert());
    m.def("mxfp4_search", &mxfp4_search, py::arg("x"), py::arg("gain"), py::arg("exponents"),
          py::arg("stretch"), py::arg("k4").noconvert(), py::arg("work"), py::arg("status") = py::none());
    m.def("urtq_trellis_search", &urtq_trellis_search, py::arg("x"), py::arg("gain"), py::arg("k2"), py::arg("codes_out"),
          py::arg("values_out"), py::arg("work"), py::kw_only(), py::arg("prev") = py::none(), py::arg("cut") = 0,
          py::arg("affine") = false, py::arg("status") = py::none());
    m.def("urtq_trellis_search_workspace_bytes", &urtq_trellis_search_workspace_bytes, py::arg("tiles"), py::arg("k2"));
    m.def("urtq_pack", &urtq_pack, py::arg("windows"), py::arg("k2"), py::arg("out"), py::kw_only(),
          py::arg("status") = py::none());
    m.def("urtq_trellis_search_k4", &urtq_trellis_search_k4, py::arg("x"), py::arg("gain"), py::arg("codes_out"),
          py::arg("values_out"), py::arg("work"), py::kw_only(), py::arg("k4").noconvert(), py::arg("prev") = py::none(),
          py::arg("cut") = 0, py::arg("affine") = false, py::arg("status") = py::none());
    m.def("urtq_trellis_search_workspace_bytes_k4", &urtq_trellis_search_workspace_bytes_k4, py::arg("tiles"),
          py::kw_only(), py::arg("k4").noconvert());
    m.def("urtq_pack_k4", &urtq_pack_k4, py::arg("windows"), py::arg("out"), py::kw_only(), py::arg("k4").noconvert(),
          py::arg("status") = py::none());
    m.def("urtq_codeword_table", &urtq_codeword_table, py::arg("device"));
    m.def("info", [] {
        py::dict d;
        d["module"] = "_urtq_encode"; d["is_hip"] = urtq_encode_is_hip();
        return d;
    });
}
