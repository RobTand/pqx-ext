#pragma once

// SPDX-License-Identifier: MIT
// Launch parameter blocks of the URTQ kernels and the scalar epilogue math they share (device code).
//   Mode F32 (GEMV, columns, routed decode): q = RN32(x * su), FP32 sum of C * q, y = RN32(acc * sv), output cast, bias.
//   Mode H16 (MMA/WMMA): a = RN16(q * 2^-e), FP32 MMA sum, y = ldexp(FP64(acc) * FP64(sv), e) rounded once to the output
//   (urtq_h16_elem_*: the same bits without the FP64 pipe).
//   Bias: out = RN_out(RN_out(y) + bias), each step one rounded operation, as vLLM adds the bias after the cast.

#include "pqx_bf16_math.cuh"
#include "urtq/urtq_guards.h"
#include "urtq/urtq_leaf.h"


struct UrtqLinearParams
{
    UrtqLeaf leaf[kUrtqMaxLeaves];
    const uint16_t* x;              // [M, ldx] F16 or BF16: leaf L reads the K columns at L.su_idx * x_group
    const void* bias;               // [n_total] in the output dtype, or null
    void* out;                      // [M, n_total]
    float* partials;                // [ksplit, M, p_cols] (ksplit > 1; p_cols = n_total for whole plans, urtq_total_n for sub-plans), else null
    int32_t* row_exp;               // [num_su, M] (MMA), else null
    uint16_t* a16;                  // [num_su, M, lda] FP16 operands RN16(RN32(x * su) * 2^-e) (H16), else null
    int m, k, num_leaves, num_su, ksplit, x_bf16, out_fmt, n_total, total_groups;
    int ldx, x_group;               // shared input: K, 0. Grouped plan (one input per leaf): num_leaves * K, K
    int lda, row_base, h16;         // row stride of a16; first row of this launch (row-chunked tile grids); h16: the reduce applies mode H16
};

struct UrtqColumnsParams
{
    UrtqLeaf leaf;
    const uint16_t* x;              // [M, K]
    const int32_t* ids;             // [S] (shared) or [M, S] (per row): local output columns
    const void* bias;               // [N] in the output dtype, or null
    void* out;                      // [M, S]
    int64_t m, s, w0;               // w0: the first (row, request) of this launch
    int k, ids_per_row, x_bf16, out_fmt;
};

struct UrtqTilesParams
{
    const uint32_t* trellis;        // [K / 16, N / 16, 4 * k2]
    const int32_t* ids;             // [G] output tile ids
    uint16_t* out;                  // [G, K, 16] F16
    int64_t g;
    int tiles_k, tiles_n, k2;
};

// FP16 / BF16 bits to FP32, exact: _urtq builds without denormal flushing, so the hardware FP16 conversion (HADD2.F32 /
// v_cvt_f32_f16) keeps FP16 subnormals, as the decode's codeword conversion does (the portable pqx_f16_to_f32 cost about
// 40 instructions per staged q in the GEMV loop: SASS of f9ex1fBxcWB)
__device__ __forceinline__ float urtq_h2f(uint16_t v, int bf16) { return bf16 ? pqx_bf16_to_f32(v) : __half2float(__ushort_as_half(v)); }

// The pick of leaf li of p with constant indices (no dynamic index into the parameter space; no private copy)
__device__ __forceinline__ UrtqLeaf urtq_pick_leaf(const UrtqLinearParams& p, int li)
{
    UrtqLeaf l = p.leaf[0];
    #pragma unroll
    for (int i = 1; i < kUrtqMaxLeaves; ++i)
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
__device__ __forceinline__ int urtq_leaf_of_group(const UrtqLinearParams& p, int g)
{
    int li = 0;
    #pragma unroll
    for (int i = 1; i < kUrtqMaxLeaves; ++i)
        li = (i < p.num_leaves && g >= p.leaf[i].group_begin) ? i : li;
    return li;
}

// The leaf of output column col
__device__ __forceinline__ int urtq_leaf_of_col(const UrtqLinearParams& p, int col)
{
    int li = 0;
    #pragma unroll
    for (int i = 1; i < kUrtqMaxLeaves; ++i)
        li = (i < p.num_leaves && col >= p.leaf[i].col_offset) ? i : li;
    return li;
}

// RNE of an FP64 value to a binary format with P fraction bits and exponent bias BIAS (FP16: 10, 15; BF16: 7, 127),
// in integer operations: one rounding, subnormals kept, overflow to infinity, a NaN made quiet
template <int P, int BIAS>
__device__ __forceinline__ uint16_t urtq_d2n(double x)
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
__device__ __forceinline__ void urtq_store_ninf(void* out, int64_t i, int fmt)
{
    if (fmt == kUrtqOutF32) static_cast<uint32_t*>(out)[i] = 0xFF800000u;
    else static_cast<uint16_t*>(out)[i] = fmt == kUrtqOutBF16 ? 0xFF80u : 0xFC00u;
}

// y (FP32) to the output format, then the bias rule; bias == null: no bias
__device__ __forceinline__ void urtq_store_f32(void* out, int64_t i, float y, const void* bias, int64_t bi, int fmt)
{
    if (fmt == kUrtqOutF32)
    {
        static_cast<float*>(out)[i] = bias ? pqx_bf16_fadd(y, static_cast<const float*>(bias)[bi]) : y;
        return;
    }
    const bool bf = fmt == kUrtqOutBF16;
    uint16_t v = bf ? pqx_f32_to_bf16(y) : pqx_f32_to_f16(y);
    if (bias)
    {
        const float s = pqx_bf16_fadd(urtq_h2f(v, bf), urtq_h2f(static_cast<const uint16_t*>(bias)[bi], bf));
        v = bf ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
    }
    static_cast<uint16_t*>(out)[i] = v;
}

// Exact bit-identical Mode H16 scale+round for finite nonzero FP32 operands s and sv, using zero FP64 instructions.
// Computes the exact 48-bit product of mantissas and performs one RNE rounding to a binary format with EB exponent
// bits, P fraction bits, and exponent bias BIAS (F16: 5, 10, 15; BF16: 8, 7, 127; F32: 8, 23, 127).
template <int EB, int P, int BIAS>
__device__ __forceinline__ uint32_t urtq_h16_exact_finite(uint32_t sb, uint32_t vb, int row_e)
{
    constexpr uint32_t EMAX = (1u << EB) - 1u;
    const uint32_t sign = ((sb ^ vb) >> 31) << (EB + P);
    const uint32_t s_abs = sb & 0x7FFFFFFFu;
    const uint32_t v_abs = vb & 0x7FFFFFFFu;
    const uint32_t s_exp = s_abs >> 23;
    const uint32_t v_exp = v_abs >> 23;
    int es = static_cast<int>(s_exp) - 127;
    uint32_t ms = (s_abs & 0x7FFFFFu) | 0x800000u;
    if (s_exp == 0u)
    {
        const uint32_t sm = s_abs & 0x7FFFFFu;
        const int lz = __clz(sm) - 8;
        es = -126 - lz;
        ms = sm << lz;
    }
    int ev = static_cast<int>(v_exp) - 127;
    uint32_t mv = (v_abs & 0x7FFFFFu) | 0x800000u;
    if (v_exp == 0u)
    {
        const uint32_t vm = v_abs & 0x7FFFFFu;
        const int lz = __clz(vm) - 8;
        ev = -126 - lz;
        mv = vm << lz;
    }
    uint64_t prod = static_cast<uint64_t>(ms) * static_cast<uint64_t>(mv);  // [2^46, 2^48 - 1]
    int e_tot = es + ev + row_e;
    if (prod >= (1ull << 47)) { ++e_tot; }
    else { prod <<= 1; }
    const int te = e_tot + BIAS;
    if (te >= static_cast<int>(EMAX)) return sign | (EMAX << P);
    uint64_t sig;
    int shift;
    uint32_t base;
    if (te < 1)
    {
        sig = prod;
        shift = (47 - P) + (1 - te);
        base = 0u;
        if (shift >= 49) return sign;
    }
    else
    {
        sig = prod & ((1ull << 47) - 1ull);
        shift = 47 - P;
        base = static_cast<uint32_t>(te) << P;
    }
    const uint64_t half = 1ull << (shift - 1);
    const uint64_t rem = sig & ((half << 1) - 1ull);
    uint32_t r = base + static_cast<uint32_t>(sig >> shift);
    r += (rem > half || (rem == half && (r & 1u))) ? 1u : 0u;
    return sign | r;
}

__device__ __forceinline__ uint16_t urtq_h16_elem_16(float s, float sv, int row_e, bool bf16)
{
    const uint32_t vb = pqx_bf16_fbits(sv);
    const uint32_t ve = (vb >> 23) & 0xFFu;
    const int ne = static_cast<int>(ve) + row_e;
    if (ve != 0u && ve != 255u && ne >= 1 && ne <= 254)
    {
        const float sv_sc = pqx_bf16_ffrom((vb & 0x807FFFFFu) | (static_cast<uint32_t>(ne) << 23));
        const float p = pqx_bf16_fmul_hw(s, sv_sc);
        const uint32_t pb = pqx_bf16_fbits(p);
        const uint32_t pa = pb & 0x7FFFFFFFu;
        if (bf16)
        {
            if (pa >= 0x00800000u && pa < 0x7F800000u && (pb & 0xFFFFu) != 0x8000u)
                return static_cast<uint16_t>((pb + 0x7FFFu + ((pb >> 16) & 1u)) >> 16);
        }
        else
        {
            if (pa >= 0x38800000u && pa < 0x7F800000u && (pb & 0x1FFFu) != 0x1000u)
            {
                const uint32_t sign = (pb >> 16) & 0x8000u;
                if (pa >= 0x477FF000u) return static_cast<uint16_t>(sign | 0x7C00u);
                const uint32_t r = pa - 0x38000000u;
                return static_cast<uint16_t>(sign | ((r + 0x0FFFu + ((r >> 13) & 1u)) >> 13));
            }
        }
    }
    const uint32_t sb = pqx_bf16_fbits(s);
    const uint32_t sa = sb & 0x7FFFFFFFu;
    const uint32_t va = vb & 0x7FFFFFFFu;
    if (sa != 0u && va != 0u && sa < 0x7F800000u && va < 0x7F800000u)
    {
        return bf16 ? static_cast<uint16_t>(urtq_h16_exact_finite<8, 7, 127>(sb, vb, row_e))
                    : static_cast<uint16_t>(urtq_h16_exact_finite<5, 10, 15>(sb, vb, row_e));
    }
    const double y = ldexp(static_cast<double>(s) * static_cast<double>(sv), row_e);
    return bf16 ? urtq_d2n<7, 127>(y) : urtq_d2n<10, 15>(y);
}

__device__ __forceinline__ float urtq_h16_elem_f32(float s, float sv, int row_e)
{
    const uint32_t vb = pqx_bf16_fbits(sv);
    const uint32_t ve = (vb >> 23) & 0xFFu;
    const int ne = static_cast<int>(ve) + row_e;
    if (ve != 0u && ve != 255u && ne >= 1 && ne <= 254)
    {
        const float sv_sc = pqx_bf16_ffrom((vb & 0x807FFFFFu) | (static_cast<uint32_t>(ne) << 23));
        const float p = pqx_bf16_fmul_hw(s, sv_sc);
        const uint32_t pa = pqx_bf16_fbits(p) & 0x7FFFFFFFu;
        if (pa >= 0x00800000u && pa < 0x7F800000u) return p;
    }
    const uint32_t sb = pqx_bf16_fbits(s);
    const uint32_t sa = sb & 0x7FFFFFFFu;
    const uint32_t va = vb & 0x7FFFFFFFu;
    if (sa != 0u && va != 0u && sa < 0x7F800000u && va < 0x7F800000u)
        return pqx_bf16_ffrom(urtq_h16_exact_finite<8, 23, 127>(sb, vb, row_e));
    return pqx_d2f_rn(ldexp(static_cast<double>(s) * static_cast<double>(sv), row_e));
}

// Mode H16: ldexp(FP64(s) * FP64(sv), e) to the output format with one rounding, then the bias rule
__device__ __forceinline__ void urtq_store_h16(void* out, int64_t i, float s, float sv, int e, const void* bias, int64_t bi, int fmt)
{
    if (fmt == kUrtqOutF32)
    {
        const float v = urtq_h16_elem_f32(s, sv, e);
        static_cast<float*>(out)[i] = bias ? pqx_bf16_fadd(v, static_cast<const float*>(bias)[bi]) : v;
        return;
    }
    const bool bf = fmt == kUrtqOutBF16;
    uint16_t v = urtq_h16_elem_16(s, sv, e, bf);
    if (bias)
    {
        const float b = pqx_bf16_fadd(urtq_h2f(v, bf), urtq_h2f(static_cast<const uint16_t*>(bias)[bi], bf));
        v = bf ? pqx_f32_to_bf16(b) : pqx_f32_to_f16(b);
    }
    static_cast<uint16_t*>(out)[i] = v;
}
