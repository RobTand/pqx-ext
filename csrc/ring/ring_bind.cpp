// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PrismaQuant Contributors
//
// Pybind11 bindings for pqx_ext._ring.

#include <torch/extension.h>
#include <memory>
#include <string>

#include "ring/ring_plan.h"

static py::dict ring_module_info()
{
    py::dict d;
    d["module"] = "_ring";
    d["is_hip"] = ring_is_hip();
    return d;
}

static void ngram_gather_wait_cpu_py(int64_t handle)
{
    std::shared_ptr<void> keepalive;
    std::string err;
    bool ok = false;
    {
        py::gil_scoped_release nogil;
        ok = pqx_ring_gather_wait_core(handle, &err, &keepalive);
    }
    keepalive.reset();
    TORCH_CHECK(ok, "ngram_gather_wait_cpu: ", err);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def("info", &ring_module_info, "Build facts of pqx_ext._ring");

    m.def("ngram_hash_cpu", &ngram_hash_cpu,
          py::call_guard<py::gil_scoped_release>(),
          py::arg("ids"),
          py::arg("seq_len"),
          py::arg("multipliers"),
          py::arg("offsets"),
          py::arg("sizes"),
          py::arg("heads_per_ngram"),
          py::arg("eos_token"),
          py::arg("uids"),
          py::arg("inverse"),
          py::arg("heads"));

    m.def("ngram_gather_cpu", &ngram_gather_cpu,
          py::call_guard<py::gil_scoped_release>(),
          py::arg("fd"),
          py::arg("base_offset"),
          py::arg("row_bytes"),
          py::arg("uids"),
          py::arg("uid_base"),
          py::arg("out"));

    m.def("ngram_gather_start_cpu", &ngram_gather_start_cpu,
          py::call_guard<py::gil_scoped_release>(),
          py::arg("fd"),
          py::arg("base_offset"),
          py::arg("row_bytes"),
          py::arg("uids"),
          py::arg("uid_base"),
          py::arg("num_rows"),
          py::arg("out"),
          py::arg("inline_runs") = 0);

    m.def("ngram_gather_wait_cpu", &ngram_gather_wait_cpu_py,
          py::arg("handle"));

    m.def("ngram_dequant", &ngram_dequant,
          py::arg("packed"),
          py::arg("K"),
          py::arg("heads"),
          py::arg("aux"),
          py::arg("out"),
          py::arg("rotate") = false);
}
