// pqx_ext._C: the minimal EXL3 inference kernel surface (MIT).
// The m.def lines of the vendored entrypoints are taken from exllamav3 v1.7.4 exllamav3_ext/bindings.cpp (MIT,
// Copyright (c) 2025 Turboderp). This file is the root of the source closure that scripts/compute_closure.py
// computes: each header below, and only these, brings kernel sources into the build (pqx_bf16_fused.cuh brings
// pqx_bf16_fused.cu, the fused BF16 decode helpers; pqx_gemv_bf16_epilogue.cuh brings their stacked kernels;
// pqx_moe_bf16_swiglu.cuh brings the fused BF16 MoE activation and reduce). Option B
// (OptionBMoePlan) and the extended rates (ExtRatesPlan) are the separate modules pqx_ext._optionb and pqx_ext._ext_rates.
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
#include "pqx_bf16_fused.cuh"
#include "pqx_gemv_bf16_epilogue.cuh"
#include "pqx_moe_bf16_swiglu.cuh"
#if defined(USE_ROCM)
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <atomic>
#include <cfloat>
#include "rocm/quant/exl3_gemv_multirow_rdna.cuh"
#endif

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

#if defined(USE_ROCM)
// ---- rdna_moe guards: host only; tools/test_csrc_guards.py compiles these lines as they are.
// The bounds of the vendored exl3_rocm_moe_decode (rocm/quant/exl3_gemv_multirow_rdna.cu), in int64_t so that no
// argument is narrowed to int before it is checked, and the bounds that it does not check: positive widths, the
// signed 32-bit trellis index of its dot core, finite fp32 activation limits, and the expert range (issue #8).
constexpr int64_t kRdnaMoeSegCounters = 128 * 256;   // EXL3_MGEMV_SEG_COUNTERS (rocm/quant/exl3_mgemv_rdna.cuh)
constexpr int64_t kRdnaMoeRedCounters = 1024;        // EXL3_MGEMV_RED_COUNTERS
constexpr int64_t kRdnaMoeWidthMax = 2048 * 16;      // EXL3_GEMV_SPLITK_MAX_TILES tiles of 16 columns
constexpr int64_t kRdnaMoeHiMax = int64_t(1) << 20;
constexpr int64_t kRdnaMoeExpertsMax = 32767;        // the group planner keeps expert indices in int16_t

// uint16_t words per 16x16 trellis tile at rate K (Exl3Width<K>::tile_u16), or 0 for a rate that the kernels do not take
static inline int64_t pqx_rdna_moe_tile_u16(int64_t K, int64_t cb, bool half_enabled)
{
    if (K >= 1 && K <= 8)
        return 16 * K;
    if (K >= EXL3_HALF_BITS(1) && K <= EXL3_HALF_BITS(3) && cb == 2 && half_enabled)
        return 8 * (2 * (K - EXL3_HALF_BITS(0)) + 1);
    return 0;
}

static inline bool pqx_rdna_moe_shape_and_rate_ok(int64_t S, int64_t Hi, int64_t I, int64_t Ho, int64_t K_gu, int64_t cb_gu,
                                                  int64_t K_d, int64_t cb_d, bool gated, bool half_enabled)
{
    const int64_t n_proj = gated ? 2 : 1;
    const auto width_ok = [] (int64_t w, int64_t w_max) { return w > 0 && w <= w_max && w % 128 == 0; };
    if (S < 1 || S > 64 || n_proj * S > 128 || !width_ok(Hi, kRdnaMoeHiMax) || !width_ok(I, kRdnaMoeWidthMax) ||
        !width_ok(Ho, kRdnaMoeWidthMax))
        return false;
    if (n_proj * S * (I / 128) > kRdnaMoeSegCounters || S * (Ho / 128) > kRdnaMoeSegCounters || Ho / 128 > kRdnaMoeRedCounters)
        return false;
    if (cb_gu < 0 || cb_gu > 2 || cb_d < 0 || cb_d > 2)
        return false;
    // exl3_gemv_dot_tile_direct_mr addresses the trellis as (k_tile * n_tiles + tile_n) * tile_elements in int
    const int64_t t_gu = pqx_rdna_moe_tile_u16(K_gu, cb_gu, half_enabled), t_d = pqx_rdna_moe_tile_u16(K_d, cb_d, half_enabled);
    const int64_t int_max = std::numeric_limits<int>::max();
    return t_gu > 0 && t_d > 0 && ((Hi / 16) * (I / 16) - 1) * t_gu <= int_max && ((I / 16) * (Ho / 16) - 1) * t_d <= int_max;
}

static inline void pqx_rdna_moe_check_scalars(int64_t act, double act_limit, double act_limit2, int64_t min_expert,
                                              int64_t max_expert, int64_t E)
{
    TORCH_CHECK(act >= MOE_COOP_ACT_SILU && act <= MOE_COOP_ACT_SOFTCAP, "rdna_moe: act must be in [0, 4] (got ", act, ")");
    for (const double v : { act_limit, act_limit2 })
        TORCH_CHECK(std::isfinite(v) && std::abs(v) <= FLT_MAX,
                    "rdna_moe: act_limit and act_limit2 must be finite in fp32 (got ", v, ")");
    // The softcap activation divides by both limits in fp32, and the kernels flush subnormals to 0
    TORCH_CHECK(act != MOE_COOP_ACT_SOFTCAP ||
                (static_cast<float>(act_limit) >= FLT_MIN && static_cast<float>(act_limit2) >= FLT_MIN),
                "rdna_moe: the softcap activation needs act_limit and act_limit2 >= FLT_MIN in fp32 (got ", act_limit,
                ", ", act_limit2, ")");
    const int64_t int_min = std::numeric_limits<int>::min(), int_max = std::numeric_limits<int>::max();
    TORCH_CHECK(min_expert >= int_min && min_expert <= int_max && max_expert >= int_min && max_expert <= int_max,
                "rdna_moe: min_expert and max_expert must fit in int32 (got ", min_expert, ", ", max_expert, ")");
    TORCH_CHECK(min_expert < 0 || (max_expert >= min_expert && max_expert - min_expert <= E),
                "rdna_moe: min_expert >= 0 needs min_expert <= max_expert <= min_expert + E (got ", min_expert, ", ",
                max_expert, ", E ", E, ")");
}

struct PqxRdnaMoeSpan { uintptr_t lo, hi; const char* name; };   // the bytes [lo, hi) of one tensor

// The written tensors must not overlap each other or a tensor that the call reads
static inline void pqx_rdna_moe_check_disjoint(const PqxRdnaMoeSpan* written, size_t n_written,
                                               const PqxRdnaMoeSpan* read, size_t n_read)
{
    const auto meet = [] (const PqxRdnaMoeSpan& a, const PqxRdnaMoeSpan& b) { return a.lo < b.hi && b.lo < a.hi; };
    for (size_t i = 0; i < n_written; ++i)
    {
        for (size_t j = i + 1; j < n_written; ++j)
            TORCH_CHECK(!meet(written[i], written[j]), "rdna_moe: ", written[i].name, " and ", written[j].name, " overlap");
        for (size_t k = 0; k < n_read; ++k)
            TORCH_CHECK(!meet(written[i], read[k]), "rdna_moe: ", written[i].name, " overlaps the input ", read[k].name);
    }
}

// Publish device readiness only after a checked probe proves slot 1 exists (exl3_gemv_multirow_prewarm returns void)
template <typename PrewarmFn, typename ProbeFn>
static inline void pqx_rdna_moe_run_prewarm(std::atomic<bool>& warmed, PrewarmFn&& prewarm, ProbeFn&& probe)
{
    prewarm();
    if (!warmed.load(std::memory_order_acquire))
    {
        probe();
        warmed.store(true, std::memory_order_release);
    }
}
// ---- end of rdna_moe guards

// Set when the vendored parameter block of a device exists: by rdna_moe_prewarm, or by a call that completed
static std::atomic<bool> g_rdna_moe_warmed[64];

static void pqx_rdna_moe_cuda(cudaError_t e, const char* what)
{
    TORCH_CHECK(e == cudaSuccess, "rdna_moe: ", what, " failed: ", cudaGetErrorString(e));
}

// Before the first call on a device: the kernels need 32-lane waves, and the call allocates the parameter block of the
// device (cudaMalloc + cudaMemset), which would invalidate a capture of the current stream.
static void pqx_rdna_moe_first_use(int dev)
{
    int warp_size = 0;
    pqx_rdna_moe_cuda(cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, dev), "cudaDeviceGetAttribute");
    TORCH_CHECK(warp_size == 32, "rdna_moe: the kernels need 32-lane waves (RDNA wave32); device ", dev, " has warpSize ",
                warp_size);
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    pqx_rdna_moe_cuda(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(dev).stream(), &st), "cudaStreamIsCapturing");
    TORCH_CHECK(st == cudaStreamCaptureStatusNone, "rdna_moe: the first call on device ", dev, " allocates its parameter "
                "block; call rdna_moe_prewarm(", dev, ") or run rdna_moe once before graph capture");
}

static void pqx_rdna_moe_prewarm(int64_t device)
{
    TORCH_CHECK(device >= 0 && device < 64, "rdna_moe_prewarm: device must be in [0, 64) (got ", device, ")");
    int ndev = 0;
    pqx_rdna_moe_cuda(cudaGetDeviceCount(&ndev), "cudaGetDeviceCount");
    TORCH_CHECK(device < ndev, "rdna_moe_prewarm: device ", device, " is not below the device count ", ndev);
    const int dev = static_cast<int>(device);
    const at::cuda::CUDAGuard guard(dev);
    pqx_rdna_moe_first_use(dev);
    pqx_rdna_moe_run_prewarm(
        g_rdna_moe_warmed[dev],
        [dev] () { exl3_gemv_multirow_prewarm(dev); },
        [dev] () {
            // Zero-expert grouped probe (min_expert=max_expert=0 => ng=0, no pointer-table derefs): throws if slot 1 is null
            const auto opts = at::TensorOptions().device(at::kCUDA, dev);
            const at::Tensor y = at::empty({ 1, 128 }, opts.dtype(at::kHalf));
            const at::Tensor sel = at::zeros({ 1, 1 }, opts.dtype(at::kLong));
            const at::Tensor weights = at::zeros({ 1, 1 }, opts.dtype(at::kHalf));
            const at::Tensor ptr = at::zeros({ 1 }, opts.dtype(at::kLong));
            at::Tensor yh = at::empty({ 1, 128 }, opts.dtype(at::kHalf));
            at::Tensor gu = at::empty({ 1, 128 }, opts.dtype(at::kHalf));
            at::Tensor a_had = at::empty({ 1, 128 }, opts.dtype(at::kHalf));
            at::Tensor out = at::empty({ 1, 128 }, opts.dtype(at::kFloat));
            at::Tensor out_dst = at::empty({ 1, 128 }, opts.dtype(at::kFloat));
            const c10::optional<at::Tensor> none;
            exl3_rocm_moe_decode(y, sel, weights, ptr, ptr, ptr, ptr, ptr, ptr, none, none, none,
                                 yh, gu, a_had, out, out_dst, 4, 2, 4, 2, MOE_COOP_ACT_SILU, false, 0.0, 0.0, 0, 0);
            pqx_rdna_moe_cuda(cudaStreamSynchronize(at::cuda::getCurrentCUDAStream(dev).stream()), "cudaStreamSynchronize");
        });
}

static bool pqx_rdna_moe_fits(int64_t S, int64_t Hi, int64_t I, int64_t Ho, int64_t K_gu, int64_t cb_gu, int64_t K_d,
                              int64_t cb_d, bool gated)
{
    return pqx_rdna_moe_shape_and_rate_ok(S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d, gated, exl3_rocm_half_gemv_enabled()) &&
           exl3_rocm_moe_decode_fits((int) S, (int) Hi, (int) I, (int) Ho, (int) K_gu, (int) cb_gu, (int) K_d, (int) cb_d, gated);
}

// The bytes of t, after the checks that the kernels do not make: device, dtype, rank, layout, storage bounds, alignment
static PqxRdnaMoeSpan pqx_rdna_moe_span(const at::Tensor& t, const char* name, int dev, at::ScalarType dtype, int64_t dim,
                                        uintptr_t align)
{
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device().index() == dev, "rdna_moe: ", name, " must be a tensor on device ", dev);
    TORCH_CHECK(t.scalar_type() == dtype && t.dim() == dim, "rdna_moe: ", name, " must be a ", dim, "-D ", dtype,
                " tensor (got ", t.dim(), "-D ", t.scalar_type(), ")");
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj(),
                "rdna_moe: ", name, " must be contiguous and not a negated or conjugated view");
    TORCH_CHECK(t.has_storage() && t.storage_offset() >= 0,
                "rdna_moe: ", name, " must have backing storage with a non-negative offset");
    const size_t elem = static_cast<size_t>(t.element_size()), n = static_cast<size_t>(t.numel());
    const size_t off = static_cast<size_t>(t.storage_offset());
    constexpr size_t size_max = std::numeric_limits<size_t>::max();
    TORCH_CHECK(n <= size_max / elem && off <= size_max / elem, "rdna_moe: ", name, " byte size overflows");
    const size_t bytes = n * elem, off_b = off * elem, cap = t.storage().nbytes();
    TORCH_CHECK(bytes <= cap && off_b <= cap - bytes, "rdna_moe: ", name, " exceeds its storage");
    const uintptr_t addr = reinterpret_cast<uintptr_t>(t.data_ptr());
    TORCH_CHECK(addr != 0 && addr % align == 0, "rdna_moe: ", name, " must be non-null and ", align, "-byte aligned");
    TORCH_CHECK(bytes <= std::numeric_limits<uintptr_t>::max() - addr, "rdna_moe: ", name, " address range wraps");
    return { addr, addr + bytes, name };
}

// Checked wrapper around the vendored exl3_rocm_moe_decode, with its signature
static void pqx_rdna_moe(
    const at::Tensor& y, const at::Tensor& sel, const at::Tensor& weights,
    const at::Tensor& gu_trellis, const at::Tensor& gu_suh, const at::Tensor& gu_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    const c10::optional<at::Tensor>& g_bias, const c10::optional<at::Tensor>& u_bias, const c10::optional<at::Tensor>& d_bias,
    at::Tensor& yh, at::Tensor& gu, at::Tensor& a_had, at::Tensor& out, at::Tensor& out_dst,
    int64_t K_gu, int64_t cb_gu, int64_t K_d, int64_t cb_d, int64_t act, bool gated, double act_limit, double act_limit2,
    int64_t min_expert, int64_t max_expert)
{
    TORCH_CHECK(y.defined() && y.is_cuda(), "rdna_moe: y must be a device tensor");
    const int64_t device = y.device().index();
    TORCH_CHECK(device >= 0 && device < 64, "rdna_moe: device index must be in [0, 64) (got ", device, ")");
    const int dev = static_cast<int>(device);
    const at::cuda::CUDAGuard guard(dev);
    if (!g_rdna_moe_warmed[dev].load(std::memory_order_acquire))
        pqx_rdna_moe_first_use(dev);

    const auto span = [dev] (const at::Tensor& t, const char* name, at::ScalarType dtype, int64_t dim, uintptr_t align)
    {
        return pqx_rdna_moe_span(t, name, dev, dtype, dim, align);
    };
    PqxRdnaMoeSpan read[12] = {
        span(y, "y", at::kHalf, 2, 8), span(sel, "sel", at::kLong, 2, 8), span(weights, "weights", at::kHalf, 2, 2),
        span(gu_trellis, "gu_trellis", at::kLong, 1, 8), span(gu_suh, "gu_suh", at::kLong, 1, 8),
        span(gu_svh, "gu_svh", at::kLong, 1, 8), span(d_trellis, "d_trellis", at::kLong, 1, 8),
        span(d_suh, "d_suh", at::kLong, 1, 8), span(d_svh, "d_svh", at::kLong, 1, 8) };
    size_t n_read = 9;
    const PqxRdnaMoeSpan written[5] = {   // out is written as float4
        span(yh, "yh", at::kHalf, 2, 8), span(gu, "gu", at::kHalf, 2, 8), span(a_had, "a_had", at::kHalf, 2, 8),
        span(out, "out", at::kFloat, 2, 16), span(out_dst, "out_dst", at::kFloat, 2, 4) };
    const int64_t E = d_trellis.size(0), n_proj = gated ? 2 : 1;
    const auto bias = [&] (const c10::optional<at::Tensor>& b, const char* name)
    {
        if (!b.has_value())
            return;
        read[n_read++] = span(*b, name, at::kLong, 1, 8);
        TORCH_CHECK(b->size(0) == E, "rdna_moe: ", name, " must have E = ", E, " entries (got ", b->size(0), ")");
    };
    bias(g_bias, "g_bias");
    bias(u_bias, "u_bias");
    bias(d_bias, "d_bias");

    const int64_t bsz = y.size(0), H_in = y.size(1), top_k = sel.size(1);
    TORCH_CHECK(bsz >= 1 && bsz <= 64 && top_k >= 1 && top_k <= 64 / bsz,
                "rdna_moe: bsz * top_k must be in [1, 64] (got ", bsz, " * ", top_k, ")");
    const int64_t S = bsz * top_k;
    TORCH_CHECK(sel.size(0) == bsz && weights.size(0) == bsz && weights.size(1) == top_k,
                "rdna_moe: sel and weights must be (bsz, top_k)");
    TORCH_CHECK(E >= 1 && E <= kRdnaMoeExpertsMax && d_suh.size(0) == E && d_svh.size(0) == E,
                "rdna_moe: d_trellis, d_suh and d_svh must have the same E entries, E in [1, ", kRdnaMoeExpertsMax, "]");
    TORCH_CHECK(gu_trellis.size(0) == n_proj * E && gu_suh.size(0) == n_proj * E && gu_svh.size(0) == n_proj * E,
                "rdna_moe: gu_trellis, gu_suh and gu_svh must have ", n_proj, " * E entries");
    const int64_t Hi = yh.size(1), I = gu.size(1), Ho = out.size(1), H = out_dst.size(1);
    TORCH_CHECK(H_in > 0 && H_in <= Hi && H_in % 4 == 0, "rdna_moe: y.size(1) must be a positive multiple of 4, at most Hi");
    TORCH_CHECK(out_dst.size(0) == bsz && H > 0 && H <= Ho, "rdna_moe: out_dst must be (bsz, H) with 0 < H <= Ho");
    TORCH_CHECK(yh.size(0) >= n_proj * S && gu.size(0) >= n_proj * S && a_had.size(0) >= S && a_had.size(1) == I &&
                out.size(0) >= S, "rdna_moe: scratch too small: need yh (", n_proj * S, ", Hi), gu (", n_proj * S,
                ", I), a_had (", S, ", I) and out (", S, ", Ho)");
    pqx_rdna_moe_check_scalars(act, act_limit, act_limit2, min_expert, max_expert, E);
    const bool half_enabled = exl3_rocm_half_gemv_enabled();
    TORCH_CHECK(pqx_rdna_moe_shape_and_rate_ok(S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d, gated, half_enabled),
                "rdna_moe: shape or rate outside the kernel bounds (S ", S, ", Hi ", Hi, ", I ", I, ", Ho ", Ho, ", K_gu ",
                K_gu, ", cb_gu ", cb_gu, ", K_d ", K_d, ", cb_d ", cb_d, ")",
                half_enabled ? "" : "; EXL3_ROCM_HALF_GEMV=0 disables the half rates 17 to 19");
    pqx_rdna_moe_check_disjoint(written, 5, read, n_read);
    exl3_rocm_moe_decode(y, sel, weights, gu_trellis, gu_suh, gu_svh, d_trellis, d_suh, d_svh, g_bias, u_bias, d_bias,
                         yh, gu, a_had, out, out_dst, K_gu, cb_gu, K_d, cb_d, act, gated, act_limit, act_limit2,
                         min_expert, max_expert);
    g_rdna_moe_warmed[dev].store(true, std::memory_order_release);
}
static_assert(std::is_same_v<decltype(&pqx_rdna_moe), decltype(&exl3_rocm_moe_decode)>, "rdna_moe: vendored signature");
#endif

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
#if defined(USE_ROCM)
    // Fused MoE decode of the vendored ROCm kernels for bsz * top_k <= 64 (exl3_rocm_moe_decode); not built on CUDA
    m.def("rdna_moe", &pqx_rdna_moe, "rdna_moe");
    m.def("rdna_moe_fits", &pqx_rdna_moe_fits, "rdna_moe_fits", py::arg("S"), py::arg("Hi"), py::arg("I"), py::arg("Ho"),
          py::arg("K_gu"), py::arg("cb_gu"), py::arg("K_d"), py::arg("cb_d"), py::arg("gated") = true);
    m.def("rdna_moe_prewarm", &pqx_rdna_moe_prewarm, "rdna_moe_prewarm", py::arg("device"));
#endif

    // Fused BF16 decode helpers (csrc/pqx_bf16_fused.cu), on CUDA and ROCm
    m.def("bf16_rescale_to_fp16", &bf16_rescale_to_fp16, "bf16_rescale_to_fp16", py::arg("x_bf16"),
          py::arg("suh_abs") = c10::nullopt, py::arg("suh_max") = c10::nullopt, py::arg("mode") = "auto",
          py::arg("out_fp16") = c10::nullopt, py::arg("out_scale") = c10::nullopt);
    m.def("fp32_unscale_to_bf16_into", &fp32_unscale_to_bf16_into, "fp32_unscale_to_bf16_into", py::arg("y"),
          py::arg("scale"), py::arg("out_bf16"), py::arg("col_offset") = 0, py::arg("bias") = c10::nullopt,
          py::arg("width") = c10::nullopt);
    m.def("pqx_multi_gemv_bf16", &pqx_multi_gemv_bf16, "pqx_multi_gemv_bf16", py::arg("x_bf16"), py::arg("trellises"),
          py::arg("suhs"), py::arg("svhs"), py::arg("widths"), py::arg("fp32_flags"), py::arg("out_bf16"),
          py::arg("suh_abs") = c10::nullopt, py::arg("suh_max") = c10::nullopt, py::arg("mode") = "auto",
          py::arg("bias") = c10::nullopt, py::arg("mcg") = false, py::arg("mul1") = true,
          py::arg("x_fp16_buf") = c10::nullopt, py::arg("a_had_buf") = c10::nullopt, py::arg("scale_buf") = c10::nullopt,
          py::arg("c_buf") = c10::nullopt);
    m.def("pqx_bf16_rescale_had128", &pqx_bf16_rescale_had128, "pqx_bf16_rescale_had128", py::arg("x_bf16"), py::arg("suhs"),
          py::arg("out_a_had"), py::arg("out_sa_part"), py::arg("suh_abs") = c10::nullopt, py::arg("suh_max") = c10::nullopt,
          py::arg("mode") = "auto", py::arg("out_scale") = c10::nullopt);
    m.def("pqx_stacked_gemv_bf16", &pqx_stacked_gemv_bf16, "pqx_stacked_gemv_bf16", py::arg("a_had"), py::arg("sa_part"),
          py::arg("trellises"), py::arg("svhs"), py::arg("widths"), py::arg("col_offsets"), py::arg("a_had_idx"),
          py::arg("out_bf16"), py::arg("scale") = c10::nullopt, py::arg("biases") = c10::nullopt,
          py::arg("splitk_buf") = c10::nullopt, py::arg("ksplit") = 0);
    m.def("pqx_stacked_gemv_bf16_workspace_bytes", &pqx_stacked_gemv_bf16_workspace_bytes,
          "pqx_stacked_gemv_bf16_workspace_bytes", py::arg("M"), py::arg("K"), py::arg("n_pads"), py::arg("k2s"),
          py::arg("device") = 0, py::arg("ksplit") = 0, py::arg("num_sms") = 0);

    // Fused BF16 MoE activation and reduce (csrc/pqx_moe_bf16_swiglu.cu), on CUDA and ROCm
    m.def("pqx_moe_bf16_prep", &pqx_moe_bf16_prep, "pqx_moe_bf16_prep", py::arg("x"), py::arg("topk_ids"),
          py::arg("topk_weights"), py::arg("g2l"), py::arg("local_E"), py::arg("Hi") = 0, py::arg("out_x16") = c10::nullopt,
          py::arg("out_sel") = c10::nullopt, py::arg("out_rw") = c10::nullopt);
    m.def("pqx_moe_swiglu_clamp", &pqx_moe_swiglu_clamp, "pqx_moe_swiglu_clamp", py::arg("gate"), py::arg("up") = c10::nullopt,
          py::arg("layout") = "separate", py::arg("limit") = 0.0, py::arg("slot_w") = c10::nullopt, py::arg("sel") = c10::nullopt,
          py::arg("down_suh") = c10::nullopt, py::arg("I_pad") = 0, py::arg("out_dtype") = "", py::arg("out") = c10::nullopt);
    m.def("pqx_moe_weighted_reduce_bf16", &pqx_moe_weighted_reduce_bf16, "pqx_moe_weighted_reduce_bf16",
          py::arg("expert_out"), py::arg("sel"), py::arg("rw") = c10::nullopt, py::arg("slot_map") = c10::nullopt,
          py::arg("pre_weighted") = false, py::arg("scale") = c10::nullopt, py::arg("shared") = c10::nullopt, py::arg("H") = 0,
          py::arg("out") = c10::nullopt);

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
