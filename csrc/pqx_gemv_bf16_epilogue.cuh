#pragma once

// SPDX-License-Identifier: MIT
// Stacked BF16 decode of pqx_ext._C: two steps that replace bf16_rescale_to_fp16 + exl3_gemm (mul1) +
// fp32_unscale_to_bf16_into for M = 1..8 rows and 1..4 stacked leaves of one input (csrc/pqx_gemv_bf16_epilogue.cu).
//
//   pqx_bf16_rescale_had128   x_bf16 (M, K) -> scale (M, 2) ("auto"), a_had (num_suh, M, K) fp32 and
//                             sa_part (num_suh, M, K / 128) fp32. No x_fp16 in global memory.
//   pqx_stacked_gemv_bf16     a_had, sa_part, scale, leaves -> out_bf16 (M, out_cols). No c_buf. With ksplit > 1 a
//                             split-K kernel writes fp32 partial sums into splitk_buf and a reduce kernel runs the epilogue.
//
// Contract of one row (csrc/pqx_bf16_fused.cuh states the rescale and the unscale; the math is csrc/pqx_bf16_math.cuh):
//   x16[k]     = fp16 of x[k] by the mode ("auto": (x / first) / second; "clamp": clamp to +-65504; "off": as is)
//   a_had[j]   = had128(f32(x16) * f32(suh_j)), per 128-column block; sa_part[j][b] = sum of block b of a_had[j]
//   y[n]       = K_INV * sum_k a_had[k] * (s_kn - 510) + K_RESID * sum_k a_had[k]   (mul1 weight, exact in fp32)
//   v[n]       = had128(y)[n] * f32(svh[n])                                         (per 128 output columns)
//   out[col_offset + n] = pqx_bf16_unscale_one(v[n], scale given, first, second, bias given, bias[n]),  n < width
// The "auto" scale of a row is (1, 1) without the suh_abs pass when pqx_bf16_auto_is_unit_scale holds.
// The mul1 constants, the lane constant and the 3-word window extractor are adapted from exllamav3 v1.7.4 (MIT,
// Copyright (c) 2025 Turboderp) through csrc/ext_rates/ext_rates_dev.cuh (xr_lane_meta, xr_win, xr_extract8),
// generalized from the half rates to every k2 = 3..12. The weight decode uses the MAGIC_U / MAGIC_F form of
// exllamav3_ext/quant/exl3_gemv_fp32.cu (no integer-to-float conversion).
// Three parts: the host guards (torch-free, always), the entrypoint declarations (torch), and the device helpers
// (device code, and host code with -DPQX_BF16_HOST_TEST -DPQX_COMPAT_HOST_TEST in tools/test_csrc_guards.py).

#include <cstddef>
#include <cstdint>
#include <limits>

// ---- bf16 epilogue guards: host only and torch-free; each check returns null when the call is valid, else the reason
constexpr int kPqxEpiMaxLeaves = 4;
constexpr int kPqxEpiMaxSuh = 4;
constexpr int kPqxEpiMaxRows = 8;
constexpr int kPqxEpiThreads = 256;                 // 8 warps of 32 lanes
constexpr int kPqxEpiWarps = kPqxEpiThreads / 32;
constexpr int64_t kPqxEpiMaxK = 16384;              // x row staged in dynamic shared memory: 2 * K + 1 KiB < 48 KiB
constexpr int kPqxEpiMinK2 = 3;                     // k2 = 2 * bits: 1.5 .. 6 bits in steps of 0.5
constexpr int kPqxEpiMaxK2 = 12;
constexpr int kPqxEpiMaxSplitK = 16;
// Auto split-K (a projection, not a measurement: the stream time of the weights against one more launch; the bench of
// the stacked GEMV measures it): split only when the blocks of one pass fill fewer than all multiprocessors, the leaves
// hold at least kPqxEpiSplitMinBytes of trellis, and K / 16 >= kPqxEpiSplitMinTilesK; every slice keeps at least
// kPqxEpiSliceMinTiles k tiles.
constexpr int64_t kPqxEpiSplitMinBytes = 393216;
constexpr int64_t kPqxEpiSplitMinTilesK = 32;
constexpr int64_t kPqxEpiSliceMinTiles = 16;

enum PqxEpiMode : int { kPqxEpiAuto = 0, kPqxEpiClamp = 1, kPqxEpiOff = 2 };

// mul1 (cb = 2) codebook: weight = K_INV * (s - 510) + K_RESID, s the byte sum of w * MUL1_M (exl3_gemv_fp32.cu)
constexpr uint32_t kPqxMul1M = 0x83DCD12Du;
constexpr uint32_t kPqxEpiMagicU = 0x4B000000u;     // fp32 2^23: the bits 2^23 + s hold s in the mantissa
constexpr float kPqxEpiMagicF = 8389118.0f;         // 2^23 + 510
constexpr float kPqxKInv = 0.00676727294921875f;    // fp16 0x1eee = 1774 / 2^18
constexpr float kPqxKResid = -0.0018157958984375f;  // -476 / 2^18
constexpr float kPqxRScale = 0.088388347648f;       // fp32(1 / sqrt(128))

// The rows of one block of the stacked GEMV: 1, 2 or 4 (M = 3..8 run in chunks of 4)
static inline int pqx_epi_rows(int64_t M) { return M <= 1 ? 1 : M <= 2 ? 2 : 4; }

struct PqxRescaleHadParams
{
    const uint16_t* x;                  // (M, K) bf16
    const float* suh_abs;               // (K), "auto" only
    const float* suh_max;               // (1), "auto" only
    const uint16_t* suh[kPqxEpiMaxSuh]; // num_suh x (K) fp16
    float* scale;                       // (M, 2), "auto" only
    float* a_had;                       // (num_suh, M, K)
    float* sa_part;                     // (num_suh, M, K / 128)
    int64_t M, K;
    int num_suh, mode;
};

struct PqxStackedLeaf
{
    const uint32_t* trellis;            // [K / 16, n_pad / 16, 4 * k2] uint32 view
    const uint16_t* svh;                // (n_pad) fp16
    const uint16_t* bias;               // (width) bf16, or null
    int n_pad, width, col_offset, k2, a_had_idx, group_begin;   // group_begin: first 128-column group of the leaf
};

struct PqxStackedGemvDesc
{
    PqxStackedLeaf leaf[kPqxEpiMaxLeaves];
    const float* a_had;                 // (num_suh, M, K)
    const float* sa_part;               // (num_suh, M, K / 128)
    const float* scale;                 // (M, 2) for "auto", else null
    uint16_t* out;                      // (M, out_cols) bf16
    float* splitk;                      // (ksplit, M, total_groups * 128) fp32 partial sums when ksplit > 1, else null
    int num_leaves, M, K, out_cols, num_suh, total_groups, ksplit;
};

struct PqxEpiSpan { uintptr_t lo, hi; uintptr_t align; const char* name; };

static inline PqxEpiSpan pqx_epi_span(const void* p, int64_t bytes, uintptr_t align, const char* name)
{
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return { a, a + static_cast<uintptr_t>(bytes < 0 ? 0 : bytes), align, name };
}

// Every span with bytes is non-null, aligned and does not wrap; no written span meets another written or read span
static inline const char* pqx_epi_check_spans(const PqxEpiSpan* w, int nw, const PqxEpiSpan* r, int nr)
{
    const auto ok = [] (const PqxEpiSpan& s) { return s.hi == s.lo || (s.lo != 0 && s.lo % s.align == 0 && s.hi > s.lo); };
    const auto meet = [] (const PqxEpiSpan& a, const PqxEpiSpan& b) { return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi; };
    for (int i = 0; i < nw; ++i)
        if (!ok(w[i])) return w[i].name;
    for (int i = 0; i < nr; ++i)
        if (!ok(r[i])) return r[i].name;
    for (int i = 0; i < nw; ++i)
    {
        for (int j = i + 1; j < nw; ++j)
            if (meet(w[i], w[j])) return "written buffers overlap";
        for (int k = 0; k < nr; ++k)
            if (meet(w[i], r[k])) return "a written buffer overlaps an input";
    }
    return nullptr;
}

static inline const char* pqx_rescale_had128_check(const PqxRescaleHadParams& p)
{
    if (p.M < 1 || p.M > kPqxEpiMaxRows) return "M must be in [1, 8]";
    if (p.K <= 0 || p.K % 128 != 0 || p.K > kPqxEpiMaxK) return "K must be a positive multiple of 128 and at most 16384";
    if (p.num_suh < 1 || p.num_suh > kPqxEpiMaxSuh) return "num_suh must be in [1, 4]";
    if (p.mode != kPqxEpiAuto && p.mode != kPqxEpiClamp && p.mode != kPqxEpiOff) return "mode must be auto, clamp or off";
    const bool a = p.mode == kPqxEpiAuto;
    if (a != (p.suh_abs != nullptr) || a != (p.suh_max != nullptr) || a != (p.scale != nullptr))
        return "suh_abs, suh_max and scale are given with mode auto only, and all three are";
    PqxEpiSpan w[3] = { pqx_epi_span(p.a_had, p.num_suh * p.M * p.K * 4, 16, "a_had"),
                        pqx_epi_span(p.sa_part, p.num_suh * p.M * (p.K / 128) * 4, 4, "sa_part"),
                        pqx_epi_span(p.scale, a ? p.M * 8 : 0, 4, "scale") };
    PqxEpiSpan r[3 + kPqxEpiMaxSuh] = { pqx_epi_span(p.x, p.M * p.K * 2, 2, "x"),
                                        pqx_epi_span(p.suh_abs, a ? p.K * 4 : 0, 4, "suh_abs"),
                                        pqx_epi_span(p.suh_max, a ? 4 : 0, 4, "suh_max") };
    for (int j = 0; j < kPqxEpiMaxSuh; ++j)
    {
        if (j < p.num_suh && p.suh[j] == nullptr) return "suh[j] is required for j < num_suh";
        r[3 + j] = pqx_epi_span(p.suh[j], j < p.num_suh ? p.K * 2 : 0, 8, "suh[j]");
    }
    return pqx_epi_check_spans(w, 3, r, 3 + kPqxEpiMaxSuh);
}

// Fills group_begin and total_groups; the leaves' column ranges tile [0, out_cols) exactly; ksplit > 1 needs splitk
static inline const char* pqx_epilogue_check_desc(PqxStackedGemvDesc& d)
{
    constexpr int64_t imax = std::numeric_limits<int32_t>::max();
    if (d.num_leaves < 1 || d.num_leaves > kPqxEpiMaxLeaves) return "num_leaves must be in [1, 4]";
    if (d.M < 1 || d.M > kPqxEpiMaxRows) return "M must be in [1, 8]";
    if (d.K <= 0 || d.K % 128 != 0) return "K must be a positive multiple of 128";
    if (d.num_suh < 1 || d.num_suh > kPqxEpiMaxSuh) return "num_suh must be in [1, 4]";
    if (static_cast<int64_t>(d.num_suh) * d.M * d.K > imax) return "num_suh * M * K must fit int32";
    if (d.out_cols < 1 || static_cast<int64_t>(d.M) * d.out_cols > imax) return "out_cols must be positive and M * out_cols must fit int32";
    if (d.ksplit < 1 || d.ksplit > kPqxEpiMaxSplitK || d.ksplit > d.K / 16) return "ksplit must be in [1, 16] and at most K / 16";
    int64_t sum = 0, groups = 0;
    PqxEpiSpan r[3 + 3 * kPqxEpiMaxLeaves];
    int nr = 0;
    for (int i = 0; i < d.num_leaves; ++i)
    {
        PqxStackedLeaf& l = d.leaf[i];
        if (l.k2 < kPqxEpiMinK2 || l.k2 > kPqxEpiMaxK2) return "leaf k2 must be in [3, 12] (1.5 to 6 bits)";
        if (l.n_pad <= 0 || l.n_pad % 128 != 0) return "leaf n_pad must be a positive multiple of 128";
        if (l.width < 1 || l.width > l.n_pad) return "leaf width must be in [1, n_pad]";
        if (l.col_offset < 0 || static_cast<int64_t>(l.col_offset) + l.width > d.out_cols) return "leaf columns pass out_cols";
        if (l.a_had_idx < 0 || l.a_had_idx >= d.num_suh) return "leaf a_had_idx must be in [0, num_suh)";
        if (l.trellis == nullptr || l.svh == nullptr) return "leaf trellis and svh are required";
        const int64_t words = static_cast<int64_t>(d.K / 16) * (l.n_pad / 16) * 4 * l.k2;
        if (words > imax) return "leaf trellis word count must fit int32";
        for (int j = 0; j < i; ++j)
            if (l.col_offset < d.leaf[j].col_offset + d.leaf[j].width && d.leaf[j].col_offset < l.col_offset + l.width)
                return "leaf column ranges overlap";
        l.group_begin = static_cast<int>(groups);
        groups += l.n_pad / 128;
        sum += l.width;
        r[nr++] = pqx_epi_span(l.trellis, words * 4, 16, "trellis");
        r[nr++] = pqx_epi_span(l.svh, static_cast<int64_t>(l.n_pad) * 2, 8, "svh");
        r[nr++] = pqx_epi_span(l.bias, l.bias ? static_cast<int64_t>(l.width) * 2 : 0, 2, "bias");
    }
    if (sum != d.out_cols) return "the leaf widths must sum to out_cols";
    if (groups * 128 > imax) return "the 128-column groups of the leaves must fit int32 columns";
    d.total_groups = static_cast<int>(groups);
    const int64_t mk = static_cast<int64_t>(d.num_suh) * d.M * d.K;
    r[nr++] = pqx_epi_span(d.a_had, mk * 4, 16, "a_had");
    r[nr++] = pqx_epi_span(d.sa_part, mk / 128 * 4, 4, "sa_part");
    r[nr++] = pqx_epi_span(d.scale, d.scale ? static_cast<int64_t>(d.M) * 8 : 0, 4, "scale");
    const PqxEpiSpan w[2] = { pqx_epi_span(d.out, static_cast<int64_t>(d.M) * d.out_cols * 2, 2, "out"),
                              pqx_epi_span(d.splitk, d.ksplit > 1 ? d.ksplit * static_cast<int64_t>(d.M) * groups * 512 : 0, 16,
                                           "splitk") };
    return pqx_epi_check_spans(w, 2, r, nr);
}

// The split-K factor of a call. req 1..kPqxEpiMaxSplitK: req, if every slice holds at least one of the K / 16 k tiles.
// req 0 (auto): 1, unless the (total_groups, row chunks) blocks fill fewer than num_sms multiprocessors, the leaves hold
// at least kPqxEpiSplitMinBytes of trellis and K / 16 >= kPqxEpiSplitMinTilesK; then the split that fills num_sms, at
// most kPqxEpiMaxSplitK and at most (K / 16) / kPqxEpiSliceMinTiles. Returns 0 and the reason for a refusal.
static inline int pqx_epi_choose_ksplit(int64_t total_groups, int64_t K, int64_t M, int64_t weight_bytes, int64_t num_sms,
                                        int64_t req, const char** why)
{
    *why = nullptr;
    const int64_t tiles_k = K / 16;
    if (req < 0 || req > kPqxEpiMaxSplitK)
        *why = "ksplit must be 0 (auto) or in [1, 16]";
    else if (req >= 1 && req > tiles_k)
        *why = "ksplit must be at most K / 16 (one k tile per slice)";
    else if (req == 0 && num_sms < 1)
        *why = "num_sms must be positive";
    if (*why)
        return 0;
    if (req >= 1)
        return static_cast<int>(req);
    const int64_t rows = pqx_epi_rows(M), base = total_groups * ((M + rows - 1) / rows);
    if (M < 1 || base < 1 || base >= num_sms || weight_bytes < kPqxEpiSplitMinBytes || tiles_k < kPqxEpiSplitMinTilesK)
        return 1;
    int64_t ks = 1 + (num_sms - 1) / base;
    const int64_t cap = tiles_k / kPqxEpiSliceMinTiles;
    ks = ks < cap ? ks : cap;
    ks = ks < kPqxEpiMaxSplitK ? ks : kPqxEpiMaxSplitK;
    return ks < 2 ? 1 : static_cast<int>(ks);
}

// The splitk_buf bytes of a call: ksplit * M * (sum of n_pad) float32 with the resolved ksplit, 0 when it is 1 or M is
// 0. Writes the resolved ksplit; returns -1 and the reason for a refusal. Every product fits int64 after the bounds.
static inline int64_t pqx_epi_workspace_bytes(int64_t M, int64_t K, const int64_t* n_pads, const int64_t* k2s,
                                              int64_t num_leaves, int64_t num_sms, int64_t req, int64_t* resolved,
                                              const char** why)
{
    *resolved = 0;
    *why = nullptr;
    constexpr int64_t imax = std::numeric_limits<int32_t>::max();
    if (num_leaves < 1 || num_leaves > kPqxEpiMaxLeaves) *why = "give 1 to 4 leaves (n_pads and k2s of one length)";
    else if (M < 0 || M > kPqxEpiMaxRows) *why = "M must be in [0, 8]";
    else if (K <= 0 || K % 128 != 0 || K > kPqxEpiMaxK) *why = "K must be a positive multiple of 128 and at most 16384";
    if (*why)
        return -1;
    int64_t groups = 0, weight_bytes = 0;
    for (int64_t i = 0; i < num_leaves; ++i)
    {
        if (n_pads[i] <= 0 || n_pads[i] % 128 != 0 || n_pads[i] > imax)
            *why = "n_pads must be positive multiples of 128 that fit int32";
        else if (k2s[i] < kPqxEpiMinK2 || k2s[i] > kPqxEpiMaxK2)
            *why = "k2s must be in [3, 12] (1.5 to 6 bits)";
        if (*why)
            return -1;
        groups += n_pads[i] / 128;
        weight_bytes += K / 16 * n_pads[i] * k2s[i];   // 16 * k2 bytes per 16 x 16 tile
    }
    if (groups * 128 > imax)
    {
        *why = "the 128-column groups of the leaves must fit int32 columns";
        return -1;
    }
    const int ks = pqx_epi_choose_ksplit(groups, K, M, weight_bytes, num_sms, req, why);
    if (ks == 0)
        return -1;
    *resolved = ks;
    return ks > 1 && M > 0 ? ks * M * groups * 512 : 0;
}
// ---- end of bf16 epilogue guards

#if !defined(PQX_BF16_HOST_TEST)
#include <string>
#include <vector>
#include <ATen/Tensor.h>

// Entrypoints (defined in csrc/pqx_bf16_fused.cu beside the other fused BF16 helpers; the kernels are in
// csrc/pqx_gemv_bf16_epilogue.cu). Neither synchronizes. Each allocates only what the caller does not give: the scale of
// mode "auto", and splitk_buf when ksplit > 1; both implicit allocations are refused under graph capture.
c10::optional<at::Tensor> pqx_bf16_rescale_had128(
    const at::Tensor& x_bf16,
    const std::vector<at::Tensor>& suhs,
    const at::Tensor& out_a_had,
    const at::Tensor& out_sa_part,
    const c10::optional<at::Tensor>& suh_abs,
    const c10::optional<at::Tensor>& suh_max,
    const std::string& mode,
    const c10::optional<at::Tensor>& out_scale);

void pqx_stacked_gemv_bf16(
    const at::Tensor& a_had,
    const at::Tensor& sa_part,
    const std::vector<at::Tensor>& trellises,
    const std::vector<at::Tensor>& svhs,
    const std::vector<int64_t>& widths,
    const std::vector<int64_t>& col_offsets,
    const std::vector<int64_t>& a_had_idx,
    at::Tensor& out_bf16,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<std::vector<c10::optional<at::Tensor>>>& biases,
    const c10::optional<at::Tensor>& splitk_buf,
    int64_t ksplit);

int64_t pqx_stacked_gemv_bf16_workspace_bytes(
    int64_t M,
    int64_t K,
    const std::vector<int64_t>& n_pads,
    const std::vector<int64_t>& k2s,
    int64_t device,
    int64_t ksplit,
    int64_t num_sms);
#endif

// ---- bf16 epilogue device helpers: device code, and host code in the test
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__) || defined(PQX_BF16_HOST_TEST)
#include "pqx_bf16_math.cuh"

#if defined(PQX_BF16_HOST_TEST)
    #define PQX_EPI_FMA(a, b, c) __builtin_fmaf(a, b, c)
    #define PQX_EPI_UNROLL
    #define PQX_EPI_NO_UNROLL
#else
    #define PQX_EPI_FMA(a, b, c) fmaf(a, b, c)
    #define PQX_EPI_UNROLL _Pragma("unroll")
    #define PQX_EPI_NO_UNROLL _Pragma("unroll 1")
#endif

PQX_BF16_FN uint32_t pqx_epi_fshr(uint32_t lo, uint32_t hi, uint32_t n)
{
#if defined(PQX_BF16_HOST_TEST)
    return pqx_fshr_ref(lo, hi, n);
#else
    return pqx_fshr(lo, hi, n);
#endif
}

PQX_BF16_FN uint32_t pqx_epi_bytesum_add(uint32_t a, uint32_t c)
{
#if defined(PQX_BF16_HOST_TEST)
    return pqx_bytesum_add_ref(a, c);
#else
    return pqx_bytesum_add(a, c);
#endif
}

// x16 of one column by the mode; unit: the "auto" scale is (1, 1), where (x / 1) / 1 == x exactly
PQX_BF16_FN uint16_t pqx_epi_to_f16(uint16_t x, int mode, bool unit, float first, float second)
{
    if (mode == kPqxEpiClamp)
        return pqx_bf16_to_f16_clamp(x);
    if (mode == kPqxEpiOff || unit)
        return pqx_bf16_to_f16_off(x);
    return pqx_bf16_rescale_one(x, first, second);
}

// mul1 trellis tile: 16 x 16 weights in 4 * k2 uint32 words (tile_u16 = 8 * k2). The weight at position t has the 16-bit
// window that ends at ring bit ((t + 1) * k2) >> 1 of a 128 * k2-bit ring, read most significant bit first. Lane L of a
// tile holds positions 8L .. 8L + 7, which map to (k, n) = (2r, c), (2r + 1, c), (2r + 8, c), (2r + 9, c), then the same
// k rows at column c + 8, with c = L >> 2 and r = L & 3 (the m16n8k16 B-fragment order of exl3_gemv_fp32.cu).

// idx0 | idx1 << 6 | idx2 << 12 | shift << 18: the three words around the end of window 7 of lane L
PQX_BF16_FN uint32_t pqx_epi_lane_meta(int k2, int lane)
{
    const int words = 4 * k2;
    const int e7 = (4 * lane + 4 + 128) * k2;                   // end bit of window 7, plus one ring for the wrap
    const uint32_t idx2 = static_cast<uint32_t>(((e7 - 1) >> 5) - words);
    const uint32_t idx1 = idx2 ? idx2 - 1u : static_cast<uint32_t>(words - 1);
    const uint32_t idx0 = idx1 ? idx1 - 1u : static_cast<uint32_t>(words - 1);
    return idx0 | (idx1 << 6) | (idx2 << 12) | (static_cast<uint32_t>((-e7) & 31) << 18);
}

// Window J ends O = 4 k2 - ((J + 1) k2 >> 1) bits before window 7; O + 16 <= 58 for every k2 <= 12, and the 48 words of a
// k2 = 12 tile fit the 6-bit word fields of the lane constant
template <int K2, int J>
PQX_BF16_FN uint32_t pqx_epi_win(uint32_t lo, uint32_t mid)
{
    constexpr int O = 4 * K2 - (((J + 1) * K2) >> 1);
    static_assert(O >= 0 && O + 16 <= 64, "window inside the 64 bits that end at window 7");
    if constexpr (O + 16 <= 32) return (lo >> O) & 0xFFFFu;
    else if constexpr (O >= 32) return (mid >> (O - 32)) & 0xFFFFu;
    else return pqx_epi_fshr(lo, mid, O) & 0xFFFFu;
}

template <int K2>
PQX_BF16_FN void pqx_epi_extract8(const uint32_t* tile, uint32_t meta, uint32_t (&w)[8])
{
    const uint32_t u0 = tile[meta & 63u], u1 = tile[(meta >> 6) & 63u], u2 = tile[(meta >> 12) & 63u];
    const uint32_t sh = meta >> 18;
    const uint32_t lo = pqx_epi_fshr(u2, u1, sh);              // the 32 ring bits that end at window 7
    const uint32_t mid = pqx_epi_fshr(u1, u0, sh);             // the 32 bits before them
    w[0] = pqx_epi_win<K2, 0>(lo, mid); w[1] = pqx_epi_win<K2, 1>(lo, mid);
    w[2] = pqx_epi_win<K2, 2>(lo, mid); w[3] = pqx_epi_win<K2, 3>(lo, mid);
    w[4] = pqx_epi_win<K2, 4>(lo, mid); w[5] = pqx_epi_win<K2, 5>(lo, mid);
    w[6] = pqx_epi_win<K2, 6>(lo, mid); w[7] = pqx_epi_win<K2, 7>(lo, mid);
}

// s - 510 for the byte sum s (0 .. 1020) of w * MUL1_M, exact and with no integer-to-float conversion: the bits
// MAGIC_U + s are the fp32 2^23 + s, and (2^23 + s) + -(2^23 + 510) is exact. One correctly rounded add, never
// contracted (an fp32 normal: no denormal mode changes it).
PQX_BF16_FN float pqx_epi_centered(uint32_t w)
{
    return pqx_bf16_fadd_hw(pqx_bf16_ffrom(pqx_epi_bytesum_add(w * kPqxMul1M, kPqxEpiMagicU)), -kPqxEpiMagicF);
}

// One k tile of one lane: e0 (column c) and e1 (column c + 8) of ROWS rows. a[q] points at row q, k = 16 kt + 2r.
template <int K2, int ROWS>
PQX_BF16_FN void pqx_epi_tile_step(const uint32_t* tile, uint32_t meta, const float* const (&a)[ROWS], float (&acc)[2 * ROWS])
{
    uint32_t w[8];
    pqx_epi_extract8<K2>(tile, meta, w);
    float f[8];
    PQX_EPI_UNROLL
    for (int j = 0; j < 8; ++j)
        f[j] = pqx_epi_centered(w[j]);
    PQX_EPI_UNROLL
    for (int q = 0; q < ROWS; ++q)
    {
        const float p0 = a[q][0], p1 = a[q][1], p8 = a[q][8], p9 = a[q][9];
        float e0 = acc[2 * q], e1 = acc[2 * q + 1];
        e0 = PQX_EPI_FMA(p0, f[0], e0); e0 = PQX_EPI_FMA(p1, f[1], e0);
        e0 = PQX_EPI_FMA(p8, f[2], e0); e0 = PQX_EPI_FMA(p9, f[3], e0);
        e1 = PQX_EPI_FMA(p0, f[4], e1); e1 = PQX_EPI_FMA(p1, f[5], e1);
        e1 = PQX_EPI_FMA(p8, f[6], e1); e1 = PQX_EPI_FMA(p9, f[7], e1);
        acc[2 * q] = e0; acc[2 * q + 1] = e1;
    }
}

// The k tiles [kt_beg, kt_end) of tile column tn of one lane (a[q] at k = 0 of row q, lane offset included)
template <int K2, int ROWS>
PQX_BF16_FN void pqx_epi_gemv_range(const uint32_t* trellis, int tn, int tiles_n, int kt_beg, int kt_end, uint32_t meta,
                                    const float* const (&a)[ROWS], float (&acc)[2 * ROWS])
{
    constexpr int TW = 4 * K2;
    const int64_t kstride = static_cast<int64_t>(tiles_n) * TW;
    const uint32_t* tile = trellis + static_cast<int64_t>(kt_beg) * kstride + static_cast<int64_t>(tn) * TW;
    PQX_EPI_NO_UNROLL
    for (int kt = kt_beg; kt < kt_end; ++kt, tile += kstride)
    {
        const float* ak[ROWS];
        PQX_EPI_UNROLL
        for (int q = 0; q < ROWS; ++q)
            ak[q] = a[q] + 16 * static_cast<int64_t>(kt);
        pqx_epi_tile_step<K2, ROWS>(tile, meta, ak, acc);
    }
}

// The k tiles of slice ks of ksplit: [tiles_k * ks / ksplit, tiles_k * (ks + 1) / ksplit), in 32-bit (tiles_k <= 1024)
PQX_BF16_FN int pqx_epi_slice_begin(int tiles_k, int ks, int ksplit) { return tiles_k * ks / ksplit; }

// One output of the epilogue: v (an element of had128(y)) times svh, then the unscale and the bias
PQX_BF16_FN uint16_t pqx_epi_out_one(float v, uint16_t svh, bool scaled, float first, float second, bool biased, uint16_t bias)
{
    return pqx_bf16_unscale_one(pqx_bf16_fmul(v, pqx_f16_to_f32(svh)), scaled, first, second, biased, bias);
}

// The leaf of 128-column group g, with constant indices only (no dynamic index into the parameter space)
PQX_BF16_FN int pqx_epi_leaf_of(const PqxStackedGemvDesc& d, int g)
{
    int li = 0;
    PQX_EPI_UNROLL
    for (int i = 1; i < kPqxEpiMaxLeaves; ++i)
        li = (i < d.num_leaves && g >= d.leaf[i].group_begin) ? i : li;
    return li;
}

// Field by field: a select of whole structs keeps the descriptor in private memory on AMDGPU (scratch)
PQX_BF16_FN PqxStackedLeaf pqx_epi_pick_leaf(const PqxStackedGemvDesc& d, int li)
{
    PqxStackedLeaf l = d.leaf[0];
    PQX_EPI_UNROLL
    for (int i = 1; i < kPqxEpiMaxLeaves; ++i)
    {
        const bool s = i == li;
        l.trellis = s ? d.leaf[i].trellis : l.trellis;
        l.svh = s ? d.leaf[i].svh : l.svh;
        l.bias = s ? d.leaf[i].bias : l.bias;
        l.n_pad = s ? d.leaf[i].n_pad : l.n_pad;
        l.width = s ? d.leaf[i].width : l.width;
        l.col_offset = s ? d.leaf[i].col_offset : l.col_offset;
        l.k2 = s ? d.leaf[i].k2 : l.k2;
        l.a_had_idx = s ? d.leaf[i].a_had_idx : l.a_had_idx;
        l.group_begin = s ? d.leaf[i].group_begin : l.group_begin;
    }
    return l;
}

#if !defined(PQX_BF16_HOST_TEST)
// Launchers in csrc/pqx_gemv_bf16_epilogue.cu. Each checks its descriptor, launches on stream, never synchronizes and
// returns null, or the reason it refused, or the launch error string.
const char* pqx_rescale_had128_launch(const PqxRescaleHadParams& p, cudaStream_t stream);
const char* pqx_stacked_gemv_bf16_launch(PqxStackedGemvDesc d, cudaStream_t stream);
#endif
#endif
