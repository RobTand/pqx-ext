#pragma once

// SPDX-License-Identifier: MIT
// Launch parameter blocks of the ATGQ kernels and the scalar epilogue math they share (device code).
//   Mode F32 (GEMV, columns, routed decode): q = RN32(x * su), FP32 sum of C * q, y = RN32(acc * sv), output cast, bias.
//   Mode H16 (MMA/WMMA): a = RN16(q * 2^-e), FP32 MMA sum, y = ldexp(FP64(acc) * FP64(sv), e) rounded once to the output.
//   Bias: out = RN_out(RN_out(y) + bias), each step one rounded operation, as vLLM adds the bias after the cast.

#include "pqx_bf16_math.cuh"
#include "atgq/atgq_guards.h"
#include "atgq/atgq_leaf.h"


struct AtgqLinearParams
{
    AtgqLeaf leaf[kAtgqMaxLeaves];
    const uint16_t* x;              // [M, K] F16 or BF16
    const void* bias;               // [n_total] in the output dtype, or null
    void* out;                      // [M, n_total]
    float* partials;                // [ksplit, M, n_total] (ksplit > 1), else null
    int32_t* row_exp;               // [num_su, M] (MMA), else null
    uint16_t* a16;                  // [num_su, M, K] FP16 operands RN16(RN32(x * su) * 2^-e) (MMA), else null
    int m, k, num_leaves, num_su, ksplit, x_bf16, out_fmt, n_total, total_groups;
    int row_base, h16;              // first row of this launch (row-chunked MMA grids); h16: the reduce applies mode H16
};

struct AtgqColumnsParams
{
    AtgqLeaf leaf;
    const uint16_t* x;              // [M, K]
    const int32_t* ids;             // [S] (shared) or [M, S] (per row): local output columns
    const void* bias;               // [N] in the output dtype, or null
    void* out;                      // [M, S]
    int64_t m, s, w0;               // w0: the first (row, request) of this launch
    int k, ids_per_row, x_bf16, out_fmt;
};

struct AtgqTilesParams
{
    const uint32_t* trellis;        // [K / 16, N / 16, 4 * k2]
    const int32_t* ids;             // [G] output tile ids
    uint16_t* out;                  // [G, K, 16] F16
    int64_t g;
    int tiles_k, tiles_n, k2;
};

// FP16 / BF16 bits to FP32, exact: _atgq builds without denormal flushing, so the hardware FP16 conversion (HADD2.F32 /
// v_cvt_f32_f16) keeps FP16 subnormals, as the decode's codeword conversion does (the portable pqx_f16_to_f32 cost about
// 40 instructions per staged q in the GEMV loop: SASS of f9ex1fBxcWB)
__device__ __forceinline__ float atgq_h2f(uint16_t v, int bf16) { return bf16 ? pqx_bf16_to_f32(v) : __half2float(__ushort_as_half(v)); }

// The pick of leaf li of p with constant indices (no dynamic index into the parameter space; no private copy)
__device__ __forceinline__ AtgqLeaf atgq_pick_leaf(const AtgqLinearParams& p, int li)
{
    AtgqLeaf l = p.leaf[0];
    #pragma unroll
    for (int i = 1; i < kAtgqMaxLeaves; ++i)
    {
        const bool s = i == li;
        l.trellis = s ? p.leaf[i].trellis : l.trellis;
        l.su = s ? p.leaf[i].su : l.su;
        l.sv = s ? p.leaf[i].sv : l.sv;
        l.n = s ? p.leaf[i].n : l.n;
        l.col_offset = s ? p.leaf[i].col_offset : l.col_offset;
        l.k2 = s ? p.leaf[i].k2 : l.k2;
        l.su_idx = s ? p.leaf[i].su_idx : l.su_idx;
        l.group_begin = s ? p.leaf[i].group_begin : l.group_begin;
        l.scale_bf16 = s ? p.leaf[i].scale_bf16 : l.scale_bf16;
    }
    return l;
}

// The leaf of 64-column group g
__device__ __forceinline__ int atgq_leaf_of_group(const AtgqLinearParams& p, int g)
{
    int li = 0;
    #pragma unroll
    for (int i = 1; i < kAtgqMaxLeaves; ++i)
        li = (i < p.num_leaves && g >= p.leaf[i].group_begin) ? i : li;
    return li;
}

// The leaf of output column col
__device__ __forceinline__ int atgq_leaf_of_col(const AtgqLinearParams& p, int col)
{
    int li = 0;
    #pragma unroll
    for (int i = 1; i < kAtgqMaxLeaves; ++i)
        li = (i < p.num_leaves && col >= p.leaf[i].col_offset) ? i : li;
    return li;
}

// RNE of an FP64 value to a binary format with P fraction bits and exponent bias BIAS (FP16: 10, 15; BF16: 7, 127),
// in integer operations: one rounding, subnormals kept, overflow to infinity, a NaN made quiet
template <int P, int BIAS>
__device__ __forceinline__ uint16_t atgq_d2n(double x)
{
    constexpr int EB = 15 - P;                                       // exponent bits
    constexpr uint32_t EMAX = (1u << EB) - 1u;
    const uint64_t b = pqx_bf16_dbits(x);
    const uint32_t sign = static_cast<uint32_t>(b >> 63) << 15;
    const int e = static_cast<int>((b >> 52) & 0x7FF);
    const uint64_t m = b & 0x000FFFFFFFFFFFFFull;
    if (e == 0x7FF)
        return static_cast<uint16_t>(sign | (EMAX << P) | (m ? (1u << (P - 1)) | static_cast<uint32_t>(m >> (52 - P)) : 0u));
    const int te = e - 1023 + BIAS;                                  // target biased exponent
    if (te >= static_cast<int>(EMAX)) return static_cast<uint16_t>(sign | (EMAX << P));
    uint64_t sig = (1ull << 52) | m;
    int shift = 52 - P;
    uint32_t base = static_cast<uint32_t>(te) << P;
    if (te < 1)                                                      // subnormal in the target: units of 2^(1 - BIAS - P)
    {
        shift += 1 - te;
        base = 0;
        if (e == 0 || shift >= 64) return static_cast<uint16_t>(sign);
    }
    else
        sig = m;
    const uint64_t half = 1ull << (shift - 1), rem = sig & ((half << 1) - 1);
    uint32_t r = base + static_cast<uint32_t>(sig >> shift);
    r += (rem > half || (rem == half && (r & 1u))) ? 1u : 0u;        // a carry may reach the next binade or infinity
    return static_cast<uint16_t>(sign | r);
}

// Negative infinity in the output format (an invalid column id)
__device__ __forceinline__ void atgq_store_ninf(void* out, int64_t i, int fmt)
{
    if (fmt == kAtgqOutF32) static_cast<uint32_t*>(out)[i] = 0xFF800000u;
    else static_cast<uint16_t*>(out)[i] = fmt == kAtgqOutBF16 ? 0xFF80u : 0xFC00u;
}

// y (FP32) to the output format, then the bias rule; bias == null: no bias
__device__ __forceinline__ void atgq_store_f32(void* out, int64_t i, float y, const void* bias, int64_t bi, int fmt)
{
    if (fmt == kAtgqOutF32)
    {
        static_cast<float*>(out)[i] = bias ? pqx_bf16_fadd(y, static_cast<const float*>(bias)[bi]) : y;
        return;
    }
    const bool bf = fmt == kAtgqOutBF16;
    uint16_t v = bf ? pqx_f32_to_bf16(y) : pqx_f32_to_f16(y);
    if (bias)
    {
        const float s = pqx_bf16_fadd(atgq_h2f(v, bf), atgq_h2f(static_cast<const uint16_t*>(bias)[bi], bf));
        v = bf ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
    }
    static_cast<uint16_t*>(out)[i] = v;
}

// y (exact FP64 value) to the output format with one rounding, then the bias rule
__device__ __forceinline__ void atgq_store_f64(void* out, int64_t i, double y, const void* bias, int64_t bi, int fmt)
{
    if (fmt == kAtgqOutF32)
    {
        const float v = pqx_d2f_rn(y);
        static_cast<float*>(out)[i] = bias ? pqx_bf16_fadd(v, static_cast<const float*>(bias)[bi]) : v;
        return;
    }
    const bool bf = fmt == kAtgqOutBF16;
    uint16_t v = bf ? atgq_d2n<7, 127>(y) : atgq_d2n<10, 15>(y);
    if (bias)
    {
        const float s = pqx_bf16_fadd(atgq_h2f(v, bf), atgq_h2f(static_cast<const uint16_t*>(bias)[bi], bf));
        v = bf ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
    }
    static_cast<uint16_t*>(out)[i] = v;
}
