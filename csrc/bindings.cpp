// pqx_ext._C: the minimal EXL3 inference kernel surface (MIT).
// The m.def lines are taken from exllamav3 v1.7.4 exllamav3_ext/bindings.cpp (MIT, Copyright (c) 2025
// Turboderp). This file is the root of the source closure that scripts/compute_closure.py computes:
// each header below, and only these, brings kernel sources into the build. Option B (OptionBMoePlan) and the
// extended rates (ExtRatesPlan) are the separate modules pqx_ext._optionb and pqx_ext._ext_rates.
#include <torch/extension.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>

#include "hgemm.cuh"
#include "ngram.cuh"
#include "quant/reconstruct.cuh"
#include "quant/hadamard.cuh"
#include "quant/exl3_gemm.cuh"
#include "quant/exl3_gemv.cuh"
#include "quant/exl3_devctx.cuh"
#include "quant/exl3_moe.cuh"
#include "quant/exl3_moe_coop.cuh"

// The platform rule of csrc/pqx_compat.cuh, which this host-compiled file cannot include (it pulls device headers).
#if defined(USE_ROCM)
constexpr int kIsHip = 1;
#else
constexpr int kIsHip = 0;
#endif

// Checked wrapper around vendored quant/reconstruct.cu reconstruct_slice(). The upstream kernel
// casts unpacked to int4* and packed to int4* / uint16_t* and indexes both with signed 32-bit int
// arithmetic without validating packed dtype, dim, device, contiguity, alignment, storage bounds,
// neg/conj views, mutually exclusive codebook flags, or input/output overlap.
static void pqx_reconstruct_slice(
    at::Tensor unpacked,
    at::Tensor packed,
    float K_,
    bool mcg,
    bool mul1,
    int64_t n_offset)
{
    TORCH_CHECK(unpacked.defined() && packed.defined(), "reconstruct_slice: tensors must be defined");
    TORCH_CHECK(unpacked.is_cuda() && packed.is_cuda(), "reconstruct_slice: tensors must be CUDA tensors");
    TORCH_CHECK(unpacked.device() == packed.device(), "reconstruct_slice: tensors must be on the same device");
    TORCH_CHECK(unpacked.scalar_type() == at::kHalf, "reconstruct_slice: unpacked must be float16");
    TORCH_CHECK(packed.scalar_type() == at::kShort, "reconstruct_slice: packed must be int16");
    TORCH_CHECK(unpacked.dim() == 2 && packed.dim() == 3,
                "reconstruct_slice: expected unpacked 2D and packed 3D");
    TORCH_CHECK(unpacked.is_contiguous() && packed.is_contiguous(),
                "reconstruct_slice: unpacked and packed must be contiguous");
    TORCH_CHECK(!unpacked.is_neg() && !unpacked.is_conj() && !packed.is_neg() && !packed.is_conj(),
                "reconstruct_slice: negated or conjugated views are not supported");
    TORCH_CHECK(!(mcg && mul1), "reconstruct_slice: mcg and mul1 are mutually exclusive");
    TORCH_CHECK(std::isfinite(K_) && K_ >= 1.0f && K_ <= 8.0f,
                "reconstruct_slice: K must be finite in [1, 8] (got ", K_, ")");
    const float k2_f = K_ * 2.0f;
    const int k2 = static_cast<int>(k2_f);
    TORCH_CHECK(static_cast<float>(k2) == k2_f && ((k2 & 1) == 0 || k2 <= 7),
                "reconstruct_slice: unsupported EXL3 bitrate ", K_, " (integer 1..8, or 1.5 / 2.5 / 3.5)");
    TORCH_CHECK((k2 & 1) == 0 || mul1,
                "reconstruct_slice: half-integer bitrates require the mul1 codebook");
    const int64_t rows = packed.size(0);
    const int64_t packed_cols = packed.size(1);
    const int64_t packed_size = static_cast<int64_t>(k2) * 8;
    const int64_t unpacked_rows = unpacked.size(0);
    const int64_t unpacked_cols = unpacked.size(1);
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    TORCH_CHECK(rows >= 0 && rows <= 65535,
                "reconstruct_slice: packed.size(0) must be in [0, 65535] (got ", rows, ")");
    TORCH_CHECK(packed_cols >= 0 && packed_cols <= kIntMax / 16,
                "reconstruct_slice: packed.size(1) out of range (got ", packed_cols, ")");
    TORCH_CHECK(packed.size(2) == packed_size,
                "reconstruct_slice: packed.size(2) must be ", packed_size, " (got ", packed.size(2), ")");
    TORCH_CHECK(unpacked_rows == rows * 16,
                "reconstruct_slice: unpacked.size(0) must equal packed.size(0) * 16");
    TORCH_CHECK(unpacked_cols >= 0 && unpacked_cols % 128 == 0,
                "reconstruct_slice: unpacked.size(1) must be a non-negative multiple of 128");
    TORCH_CHECK(n_offset >= 0 && n_offset % 128 == 0,
                "reconstruct_slice: n_offset must be a non-negative multiple of 128");
    const int64_t total_cols = packed_cols * 16;
    TORCH_CHECK(n_offset <= total_cols && unpacked_cols <= total_cols - n_offset,
                "reconstruct_slice: slice exceeds packed tensor bounds");
    if (rows == 0 || unpacked_cols == 0)
    {
        reconstruct_slice(std::move(unpacked), std::move(packed), K_, mcg, mul1, n_offset);
        return;
    }
    // The kernel's largest signed 32-bit offset is count - 1, so a count of exactly 2^31 still fits (issue #1).
    TORCH_CHECK(rows * packed_cols * packed_size <= kIntMax + 1,
                "reconstruct_slice: packed.numel() exceeds signed 32-bit kernel index limit");
    TORCH_CHECK(rows * 2 * unpacked_cols <= kIntMax + 1,
                "reconstruct_slice: unpacked int4 element count exceeds signed 32-bit kernel index limit");
    auto check_buf = [] (const at::Tensor& t, const char* name, size_t& out_bytes) -> uintptr_t
    {
        TORCH_CHECK(t.has_storage() && t.storage_offset() >= 0,
                    "reconstruct_slice: ", name, " must have backing storage with non-negative offset");
        const size_t elem = static_cast<size_t>(t.element_size());
        const size_t n = static_cast<size_t>(t.numel());
        const size_t off = static_cast<size_t>(t.storage_offset());
        constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();
        TORCH_CHECK(n <= kSizeMax / elem && off <= kSizeMax / elem,
                    "reconstruct_slice: ", name, " byte size overflow");
        const size_t need = n * elem;
        const size_t off_b = off * elem;
        const size_t cap = t.storage().nbytes();
        TORCH_CHECK(need <= cap && off_b <= cap - need,
                    "reconstruct_slice: ", name, " exceeds underlying storage bounds");
        const uintptr_t addr = reinterpret_cast<uintptr_t>(t.data_ptr());
        TORCH_CHECK(addr != 0 && (addr % 16) == 0,
                    "reconstruct_slice: ", name, " data pointer must be non-null and 16-byte aligned");
        TORCH_CHECK(need <= std::numeric_limits<uintptr_t>::max() - addr,
                    "reconstruct_slice: ", name, " address range wraps");
        out_bytes = need;
        return addr;
    };
    size_t u_bytes = 0, p_bytes = 0;
    const uintptr_t u_lo = check_buf(unpacked, "unpacked", u_bytes);
    const uintptr_t p_lo = check_buf(packed, "packed", p_bytes);
    TORCH_CHECK(u_lo + u_bytes <= p_lo || p_lo + p_bytes <= u_lo,
                "reconstruct_slice: unpacked and packed must not overlap");
    reconstruct_slice(std::move(unpacked), std::move(packed), K_, mcg, mul1, n_offset);
}

// finite_args<&fn>::call has the signature of the vendored entrypoint fn and refuses a non-finite float argument
// before fn runs: the kernels take activation limits and scales unchecked (issue #7).
template <auto Fn> struct finite_args;
template <class... A, void (*Fn)(A...)>
struct finite_args<Fn>
{
    static void call(A... a)
    {
        int i = 0;
        auto check = [&i] (const auto& v)
        {
            ++i;
            if constexpr (std::is_same_v<std::decay_t<decltype(v)>, float>)
                TORCH_CHECK(std::isfinite(v), "pqx_ext._C: float argument ", i, " must be finite (got ", v, ")");
        };
        (check(a), ...);
        Fn(std::forward<A>(a)...);
    }
};

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.attr("HAS_INT8_PREFILL") = true;   // reconstruct_int8_slice, had_r_128_quant_int8, igemm_recon, igemm_had_dequant, had_r_128_dequant_int32

    // Dense EXL3 GEMM / GEMV, fp16 GEMM and the fp16 and INT8 prefill paths
    m.def("exl3_gemm", &exl3_gemm, "exl3_gemm");
    m.def("exl3_gemv", &exl3_gemv, "exl3_gemv");
    m.def("hgemm", &hgemm, "hgemm");
    m.def("hgemm_recon", &hgemm_recon, "hgemm_recon");
    m.def("reconstruct_slice", &pqx_reconstruct_slice, "reconstruct_slice");
    m.def("reconstruct_had_slice", &reconstruct_had_slice, "reconstruct_had_slice");
    m.def("igemm_recon", &igemm_recon, "igemm_recon");
    m.def("igemm_had_dequant", &finite_args<&igemm_had_dequant>::call, "igemm_had_dequant");
    m.def("reconstruct_int8_slice", &reconstruct_int8_slice, "reconstruct_int8_slice");
    m.def("had_r_128", &finite_args<&had_r_128>::call, "had_r_128");
    m.def("had_r_128_batch", &finite_args<&had_r_128_batch>::call, "had_r_128_batch");
    m.def("had_r_128_quant_int8", &finite_args<&had_r_128_quant_int8>::call, "had_r_128_quant_int8");
    m.def("act_mul_had_r_128_quant_int8", &finite_args<&act_mul_had_r_128_quant_int8>::call, "act_mul_had_r_128_quant_int8");
    m.def("had_r_128_dequant_int32", &finite_args<&had_r_128_dequant_int32>::call, "had_r_128_dequant_int32");
    m.def("g_get_cc", &g_get_cc, "g_get_cc");
    m.def("g_get_num_sms", &g_get_num_sms, "g_get_num_sms");

    // Uniform-K MoE (exl3_moe prefill, exl3_moe_coop decode)
    m.def("exl3_moe_max_concurrency", &exl3_moe_max_concurrency, "exl3_moe_max_concurrency");
    m.def("exl3_moe", &finite_args<&exl3_moe>::call, "exl3_moe");
    m.def("exl3_moe_gather", &exl3_moe_gather, "exl3_moe_gather");
    m.def("exl3_moe_coop", &finite_args<&exl3_moe_coop>::call, "exl3_moe_coop");

    // mul1_ring embeddings and the ngram embedding sidecar
    m.def("ngram_hash_cpu", &ngram_hash_cpu, "ngram_hash_cpu");
    m.def("ngram_gather_cpu", &ngram_gather_cpu, "ngram_gather_cpu");
    m.def("ngram_gather_start_cpu", &ngram_gather_start_cpu, "ngram_gather_start_cpu");
    m.def("ngram_gather_wait_cpu", &ngram_gather_wait_cpu, "ngram_gather_wait_cpu");
    m.def("ngram_dequant", &ngram_dequant, "ngram_dequant");
    py::class_<NgramRowCache>(m, "NgramRowCache")
        .def(py::init<int64_t, int64_t, int64_t>(),
             py::arg("num_rows"), py::arg("row_bytes"), py::arg("budget_bytes"))
        .def("lookup", &NgramRowCache::lookup, py::arg("uids"), py::arg("out"))
        .def("commit", &NgramRowCache::commit,
             py::arg("miss_idx"), py::arg("miss_uids"), py::arg("miss_out"), py::arg("out") = c10::nullopt)
        .def("filter_uncached", &NgramRowCache::filter_uncached, py::arg("uids"))
        .def("clear", &NgramRowCache::clear)
        .def_property_readonly("cap", &NgramRowCache::cap)
        .def_property_readonly("row_bytes", &NgramRowCache::row_bytes)
        .def_property_readonly("direct", &NgramRowCache::direct)
        .def_property_readonly("cms_bytes", &NgramRowCache::cms_bytes)
        .def_property_readonly("total_bytes", &NgramRowCache::total_bytes)
        .def_property_readonly("hits", &NgramRowCache::hits)
        .def_property_readonly("misses", &NgramRowCache::misses);

    m.def("info", [] {
        py::dict d;
        d["module"] = "_C"; d["is_hip"] = kIsHip; d["has_mma"] = 1; d["stage_bufs"] = kIsHip ? 1 : 2;
        return d;
    });

}
