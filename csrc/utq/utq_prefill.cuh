#pragma once

// SPDX-License-Identifier: MIT
// High-M prefill path (M > kUtqMBlas) of pqx_ext._utq: dequant-once into row-major W_f16 [N_strip, K] +
// TN FP16xFP16->FP32 BLAS + L2-hot exact Mode H16 epilogue.
//   - utq_dequant_nk: 100% pure packed FP16x2 ALU (utq1_cubic), 1 N-tile (16 cols, single leaf/k2) x 8 K-tiles
//     (128 K elems) per 256-thread block, 4 KB bank-conflict-free shared memory, 256 B coalesced uint4 stores.
//   - utq_h16_epilogue: exact zero-FP64-pipe fast path computing RN_out(ldexp(FP64(acc) * FP64(sv), row_exp)) + bias,
//     bit-identical to utq_store_f64(ldexp(double(acc) * double(sv), row_exp)) across finite normals, subnormals,
//     overflows, underflows, and ties-to-even; nonfinite/zero falls back to exact IEEE FP64.

#include "utq/utq_codeword.cuh"
#include "utq/utq_params.cuh"

struct UtqPrefillDeqParams
{
    UtqLeaf leaf[kUtqMaxLeaves];
    uint16_t* w16;                  // [n_strip, k] row-major FP16
    int num_leaves;
    int k;
    int col_begin;                  // global output column start (multiple of 16)
    int n_strip;                    // columns in this strip (multiple of 16)
    int tiles_k;                    // k / 16
    int kb_count;                   // ceil(tiles_k / 8)
};

struct UtqPrefillEpiParams
{
    UtqLeaf leaf[kUtqMaxLeaves];
    const float* c32;               // [m_strip, n_strip] row-major FP32
    const int32_t* row_exp;         // [m] for this span's su_idx
    const void* bias;               // [n_total] in out_fmt, or null
    void* out;                      // [m, n_total]
    int num_leaves;
    int m0;                         // first row of this M-strip
    int m_strip;
    int n_total;
    int col_begin;                  // global output column start (multiple of 16)
    int n_strip;                    // columns in this strip (multiple of 16)
    int out_fmt;
};

__device__ __forceinline__ int utq_prefill_leaf_of_col(const UtqLeaf (&leaves)[kUtqMaxLeaves], int num_leaves, int col)
{
    int li = 0;
    #pragma unroll
    for (int i = 1; i < kUtqMaxLeaves; ++i)
        li = (i < num_leaves && col >= leaves[i].col_offset) ? i : li;
    return li;
}

__device__ __forceinline__ UtqLeaf utq_prefill_pick_leaf(const UtqLeaf (&leaves)[kUtqMaxLeaves], int li)
{
    UtqLeaf l = leaves[0];
    #pragma unroll
    for (int i = 1; i < kUtqMaxLeaves; ++i)
    {
        const bool s = i == li;
        l.trellis = s ? leaves[i].trellis : l.trellis;
        l.su = s ? leaves[i].su : l.su;
        l.sv = s ? leaves[i].sv : l.sv;
        l.n = s ? leaves[i].n : l.n;
        l.col_offset = s ? leaves[i].col_offset : l.col_offset;
        l.k2 = s ? leaves[i].k2 : l.k2;
        l.su_idx = s ? leaves[i].su_idx : l.su_idx;
        l.group_begin = s ? leaves[i].group_begin : l.group_begin;
        l.scale_bf16 = s ? leaves[i].scale_bf16 : l.scale_bf16;
    }
    return l;
}

template <int K2>
__device__ __forceinline__ void utq_dequant_tile_to_smem(const uint32_t* tile, int lane, int kt_loc,
                                                         uint32_t (&s_w)[16][64])
{
    __half2 cw[4];
    utq_lane_cw<K2>(tile, lane, cw);
    const int c = lane >> 2;        // 0..7 -> rows c and c + 8
    const int r = lane & 3;         // 0..3 -> 4 half2 words per 8-elem chunk
    const int v0 = 2 * kt_loc;      // 8-elem chunk for k = 0..7
    const int v1 = v0 + 1;          // 8-elem chunk for k = 8..15
    s_w[c][((v0 ^ c) << 2) + r] = utq_h2bits(cw[0]);
    s_w[c][((v1 ^ c) << 2) + r] = utq_h2bits(cw[1]);
    const int c8 = c + 8;
    s_w[c8][((v0 ^ c8) << 2) + r] = utq_h2bits(cw[2]);
    s_w[c8][((v1 ^ c8) << 2) + r] = utq_h2bits(cw[3]);
}

// Each 256-thread block decodes 1 N-tile (16 rows of W_f16, guaranteed single leaf & uniform k2) x 8 K-tiles
// (128 consecutive FP16 elements = 256 B per row) into bank-conflict-free 4 KB smem, then writes coalesced uint4s.
__global__ __launch_bounds__(kUtqThreads)
void utq_dequant_nk(UtqPrefillDeqParams p)
{
    __shared__ uint32_t s_w[16][64];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row_loc = threadIdx.x >> 4;   // 0..15
    const int vec = threadIdx.x & 15;       // 0..15 (8 FP16 elems each -> 128 elems)
    const int64_t nt_count = p.n_strip / 16;
    const int64_t total_blocks = nt_count * p.kb_count;
    for (int64_t b = blockIdx.x; b < total_blocks; b += gridDim.x)
    {
        const int nt_idx = static_cast<int>(b / p.kb_count);
        const int kb_idx = static_cast<int>(b % p.kb_count);
        const int col = p.col_begin + nt_idx * 16;
        const UtqLeaf L = utq_prefill_pick_leaf(p.leaf, utq_prefill_leaf_of_col(p.leaf, p.num_leaves, col));
        const int nt_leaf = (col - L.col_offset) / 16;
        const int tiles_n = L.n / 16;
        const int kt = kb_idx * 8 + warp;
        if (kt < p.tiles_k)
        {
            const uint32_t* tile = L.trellis + (static_cast<int64_t>(kt) * tiles_n + nt_leaf) * 4 * L.k2;
            UTQ_K2_SWITCH(L.k2, (utq_dequant_tile_to_smem<K2>(tile, lane, warp, s_w)));
        }
        __syncthreads();
        const int k_col = kb_idx * 128 + vec * 8;
        if (k_col < p.k)
        {
            const int swiz_vec = vec ^ row_loc;
            const uint4 v = *reinterpret_cast<const uint4*>(&s_w[row_loc][swiz_vec << 2]);
            const int64_t w_off = (static_cast<int64_t>(nt_idx) * 16 + row_loc) * p.k + k_col;
            *reinterpret_cast<uint4*>(p.w16 + w_off) = v;
        }
        __syncthreads();
    }
}

// Exact bit-identical Mode H16 scale+round for finite nonzero FP32 operands s and sv, using zero FP64 instructions.
// Computes the exact 48-bit product of mantissas and performs one RNE rounding to a binary format with EB exponent
// bits, P fraction bits, and exponent bias BIAS (F16: 5, 10, 15; BF16: 8, 7, 127; F32: 8, 23, 127).
template <int EB, int P, int BIAS>
__device__ __forceinline__ uint32_t utq_h16_exact_finite(uint32_t sb, uint32_t vb, int row_e)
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

__device__ __forceinline__ uint16_t utq_h16_elem_16(float s, float sv, int row_e, bool bf16)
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
        return bf16 ? static_cast<uint16_t>(utq_h16_exact_finite<8, 7, 127>(sb, vb, row_e))
                    : static_cast<uint16_t>(utq_h16_exact_finite<5, 10, 15>(sb, vb, row_e));
    }
    const double y = ldexp(static_cast<double>(s) * static_cast<double>(sv), row_e);
    return bf16 ? utq_d2n<7, 127>(y) : utq_d2n<10, 15>(y);
}

__device__ __forceinline__ float utq_h16_elem_f32(float s, float sv, int row_e)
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
        return pqx_bf16_ffrom(utq_h16_exact_finite<8, 23, 127>(sb, vb, row_e));
    return pqx_d2f_rn(ldexp(static_cast<double>(s) * static_cast<double>(sv), row_e));
}

// 2-D vectorized Mode H16 epilogue: block(64, 4) = 256 threads; each thread owns 8 contiguous columns (single leaf,
// 16 B aligned), hoists leaf lookup, sv[8] and bias[8] once into registers, and runs a branch-free FP32 fast loop
// with a single cold non-unrolled exact fallback to keep VGPRs low and wave occupancy saturated.
__global__ __launch_bounds__(kUtqThreads, 2)
void utq_h16_epilogue(UtqPrefillEpiParams p)
{
    const int n_vec8 = p.n_strip >> 3;
    const int j = static_cast<int>(blockIdx.x) * 64 + static_cast<int>(threadIdx.x);
    if (j >= n_vec8) return;
    const int n_loc = j << 3;
    const int col = p.col_begin + n_loc;
    const UtqLeaf L = utq_prefill_pick_leaf(p.leaf, utq_prefill_leaf_of_col(p.leaf, p.num_leaves, col));
    const int lc = col - L.col_offset;
    const uint4 sv_v = *reinterpret_cast<const uint4*>(L.sv + lc);
    const uint32_t sv_w[4] = { sv_v.x, sv_v.y, sv_v.z, sv_v.w };
    uint32_t sv_b[8];
    uint32_t sv_emin = 255u, sv_emax = 0u;
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const float f = utq_h2f(static_cast<uint16_t>(sv_w[i >> 1] >> (16 * (i & 1))), L.scale_bf16);
        const uint32_t b = pqx_bf16_fbits(f);
        sv_b[i] = b;
        const uint32_t ve = (b >> 23) & 0xFFu;
        sv_emin = ve < sv_emin ? ve : sv_emin;
        sv_emax = ve > sv_emax ? ve : sv_emax;
    }
    const bool sv_norm = (sv_emin >= 1u) && (sv_emax <= 254u);

    const int m_stride = static_cast<int>(gridDim.y) * 4;
    if (p.out_fmt == kUtqOutF32)
    {
        float bs[8] = {};
        if (p.bias)
        {
            const float4 b0 = *reinterpret_cast<const float4*>(static_cast<const float*>(p.bias) + col);
            const float4 b1 = *reinterpret_cast<const float4*>(static_cast<const float*>(p.bias) + col + 4);
            bs[0] = b0.x; bs[1] = b0.y; bs[2] = b0.z; bs[3] = b0.w;
            bs[4] = b1.x; bs[5] = b1.y; bs[6] = b1.z; bs[7] = b1.w;
        }
        for (int m_loc = static_cast<int>(blockIdx.y) * 4 + static_cast<int>(threadIdx.y); m_loc < p.m_strip; m_loc += m_stride)
        {
            const int row = p.m0 + m_loc;
            const int row_e = p.row_exp[row];
            const int64_t c_off = static_cast<int64_t>(m_loc) * p.n_strip + n_loc;
            const uint4 c0u = pqx_stream_load_u4(p.c32 + c_off);
            const uint4 c1u = pqx_stream_load_u4(p.c32 + c_off + 4);
            const float cs[8] = {
                pqx_bf16_ffrom(c0u.x), pqx_bf16_ffrom(c0u.y), pqx_bf16_ffrom(c0u.z), pqx_bf16_ffrom(c0u.w),
                pqx_bf16_ffrom(c1u.x), pqx_bf16_ffrom(c1u.y), pqx_bf16_ffrom(c1u.z), pqx_bf16_ffrom(c1u.w)
            };
            const int64_t o_off = static_cast<int64_t>(row) * p.n_total + col;
            const bool e_ok = sv_norm && (static_cast<int>(sv_emin) + row_e >= 1) && (static_cast<int>(sv_emax) + row_e <= 254);
            bool fast_ok = e_ok;
            float out_f[8];
            if (e_ok)
            {
                const uint32_t e_add = static_cast<uint32_t>(row_e) << 23;
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const float pr = pqx_bf16_fmul_hw(cs[i], pqx_bf16_ffrom(sv_b[i] + e_add));
                    const uint32_t pa = pqx_bf16_fbits(pr) & 0x7FFFFFFFu;
                    fast_ok = fast_ok && (pa >= 0x00800000u) && (pa < 0x7F800000u);
                    out_f[i] = pr;
                }
            }
            if (__builtin_expect(!fast_ok, 0))
            {
                #pragma unroll 1
                for (int i = 0; i < 8; ++i)
                {
                    float v = utq_h16_elem_f32(p.c32[c_off + i], utq_h2f(L.sv[lc + i], L.scale_bf16), row_e);
                    if (p.bias) v = pqx_bf16_fadd(v, static_cast<const float*>(p.bias)[col + i]);
                    static_cast<float*>(p.out)[o_off + i] = v;
                }
                continue;
            }
            if (p.bias)
            {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                    out_f[i] = pqx_bf16_fadd(out_f[i], bs[i]);
            }
            float* dst = static_cast<float*>(p.out) + o_off;
            pqx_stream_store_u4(dst, make_uint4(pqx_bf16_fbits(out_f[0]), pqx_bf16_fbits(out_f[1]),
                                                pqx_bf16_fbits(out_f[2]), pqx_bf16_fbits(out_f[3])));
            pqx_stream_store_u4(dst + 4, make_uint4(pqx_bf16_fbits(out_f[4]), pqx_bf16_fbits(out_f[5]),
                                                    pqx_bf16_fbits(out_f[6]), pqx_bf16_fbits(out_f[7])));
        }
    }
    else
    {
        const bool bf = p.out_fmt == kUtqOutBF16;
        uint32_t bw[4] = {};
        if (p.bias)
        {
            const uint4 bv = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(p.bias) + col);
            bw[0] = bv.x; bw[1] = bv.y; bw[2] = bv.z; bw[3] = bv.w;
        }
        for (int m_loc = static_cast<int>(blockIdx.y) * 4 + static_cast<int>(threadIdx.y); m_loc < p.m_strip; m_loc += m_stride)
        {
            const int row = p.m0 + m_loc;
            const int row_e = p.row_exp[row];
            const int64_t c_off = static_cast<int64_t>(m_loc) * p.n_strip + n_loc;
            const int64_t o_off = static_cast<int64_t>(row) * p.n_total + col;
            const uint4 c0u = pqx_stream_load_u4(p.c32 + c_off);
            const uint4 c1u = pqx_stream_load_u4(p.c32 + c_off + 4);
            const float cs[8] = {
                pqx_bf16_ffrom(c0u.x), pqx_bf16_ffrom(c0u.y), pqx_bf16_ffrom(c0u.z), pqx_bf16_ffrom(c0u.w),
                pqx_bf16_ffrom(c1u.x), pqx_bf16_ffrom(c1u.y), pqx_bf16_ffrom(c1u.z), pqx_bf16_ffrom(c1u.w)
            };
            uint16_t vh[8];
            const bool e_ok = sv_norm && (static_cast<int>(sv_emin) + row_e >= 1) && (static_cast<int>(sv_emax) + row_e <= 254);
            bool fast_ok = e_ok;
            if (e_ok)
            {
                const uint32_t e_add = static_cast<uint32_t>(row_e) << 23;
                if (bf)
                {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const float pr = pqx_bf16_fmul_hw(cs[i], pqx_bf16_ffrom(sv_b[i] + e_add));
                        const uint32_t pb = pqx_bf16_fbits(pr);
                        const uint32_t pa = pb & 0x7FFFFFFFu;
                        fast_ok = fast_ok && (pa >= 0x00800000u) && (pa < 0x7F800000u) && ((pb & 0xFFFFu) != 0x8000u);
                        vh[i] = static_cast<uint16_t>((pb + 0x7FFFu + ((pb >> 16) & 1u)) >> 16);
                    }
                }
                else
                {
                    #pragma unroll
                    for (int i = 0; i < 8; ++i)
                    {
                        const float pr = pqx_bf16_fmul_hw(cs[i], pqx_bf16_ffrom(sv_b[i] + e_add));
                        const uint32_t pb = pqx_bf16_fbits(pr);
                        const uint32_t pa = pb & 0x7FFFFFFFu;
                        fast_ok = fast_ok && (pa >= 0x38800000u) && (pa < 0x7F800000u) && ((pb & 0x1FFFu) != 0x1000u);
                        const uint32_t sign = (pb >> 16) & 0x8000u;
                        const uint32_t r = pa - 0x38000000u;
                        vh[i] = (pa >= 0x477FF000u)
                                    ? static_cast<uint16_t>(sign | 0x7C00u)
                                    : static_cast<uint16_t>(sign | ((r + 0x0FFFu + ((r >> 13) & 1u)) >> 13));
                    }
                }
            }
            if (__builtin_expect(!fast_ok, 0))
            {
                #pragma unroll 1
                for (int i = 0; i < 8; ++i)
                {
                    uint16_t v = utq_h16_elem_16(p.c32[c_off + i], utq_h2f(L.sv[lc + i], L.scale_bf16), row_e, bf);
                    if (p.bias)
                    {
                        const uint16_t b_h = static_cast<const uint16_t*>(p.bias)[col + i];
                        const float s = pqx_bf16_fadd(utq_h2f(v, bf), utq_h2f(b_h, bf));
                        v = bf ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
                    }
                    static_cast<uint16_t*>(p.out)[o_off + i] = v;
                }
                continue;
            }
            if (p.bias)
            {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const uint16_t b_h = static_cast<uint16_t>(bw[i >> 1] >> (16 * (i & 1)));
                    const float s = pqx_bf16_fadd(utq_h2f(vh[i], bf), utq_h2f(b_h, bf));
                    vh[i] = bf ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
                }
            }
            const uint4 out_v = make_uint4(
                static_cast<uint32_t>(vh[0]) | (static_cast<uint32_t>(vh[1]) << 16),
                static_cast<uint32_t>(vh[2]) | (static_cast<uint32_t>(vh[3]) << 16),
                static_cast<uint32_t>(vh[4]) | (static_cast<uint32_t>(vh[5]) << 16),
                static_cast<uint32_t>(vh[6]) | (static_cast<uint32_t>(vh[7]) << 16));
            pqx_stream_store_u4(static_cast<uint16_t*>(p.out) + o_off, out_v);
        }
    }
}

constexpr int kUtqPrefillGemmBM = 128;
constexpr int kUtqPrefillGemmBN = 128;
constexpr int kUtqPrefillGemmBK = 32;
constexpr int kUtqPrefillGemmStages = 3;
constexpr int kUtqPrefillGemmGroupM = 8;
constexpr int kUtqPrefillGemmSmem =
    kUtqPrefillGemmStages * (kUtqPrefillGemmBM + kUtqPrefillGemmBN) * kUtqPrefillGemmBK * 2;  // 49152 B (48 KiB)

struct UtqPrefillGemmParams
{
    UtqLeaf leaf[kUtqMaxLeaves];
    const uint16_t* a16;            // [m, k] row-major FP16 for this span's su_idx
    const uint16_t* w16;            // [n_strip, k] row-major FP16
    const int32_t* row_exp;         // [m] for this span's su_idx
    const void* bias;               // [n_total] in out_fmt, or null
    void* out;                      // [m, n_total]
    int num_leaves;
    int m;
    int k;
    int n_total;
    int col_begin;                  // global output column start (multiple of 16)
    int n_strip;                    // columns in this strip (multiple of 16)
    int out_fmt;
};

// Fused high-M prefill FP16xFP16->FP32 GEMM + exact Mode H16 epilogue for CUDA (sm_121a).
// 128x128x32 tile, 3-stage cp.async.cg pipeline (48 KiB dynamic smem, 2 blocks/SM, 1 barrier per K-tile),
// double-buffered B fragments with rolling A reload (0 spill, 0 stack, <= 128 regs), L2 CTA swizzle (group_m=8).
// Eliminates the intermediate C_f32 [M, N] round-trip through LPDDR5X on GB10 UMA. On HIP, prefill uses hipblasLt +
// utq_h16_epilogue; the minimal guarded stub keeps the single shared kernel roster identical across CUDA and ROCm.
__global__ __launch_bounds__(kUtqThreads, 2)
void utq_prefill_gemm(UtqPrefillGemmParams p)
{
#if PQX_HIP
    if (threadIdx.x == 0 && p.m < 0) PQX_TRAP();
#else
    constexpr int BM = kUtqPrefillGemmBM;
    constexpr int BN = kUtqPrefillGemmBN;
    constexpr int BK = kUtqPrefillGemmBK;
    constexpr int STAGES = kUtqPrefillGemmStages;
    constexpr int WM = 64;          // 2 warps in M
    constexpr int WN = 32;          // 4 warps in N
    constexpr int MI = 4;           // 64 / 16
    constexpr int NI = 4;           // 32 / 8
    constexpr int KH = 2;           // 32 / 16
    constexpr int CPR = 4;          // 32 / 8 (16-B chunks per row)
    constexpr int ROW_B = BK * 2;   // 64 B per row
    constexpr int A_BYTES = BM * ROW_B;
    constexpr int STAGE_BYTES = (BM + BN) * ROW_B;
    constexpr int RSTEP = kUtqThreads / CPR;  // 64 rows per iteration
    constexpr int A_IT = BM / RSTEP;          // 2
    constexpr int B_IT = BN / RSTEP;          // 2
    constexpr int kAccLd = BN + 8;            // 136 floats/row (64*136*4 = 34816 B <= 49152 B; conflict-free STS.64 & LDS.128)

    extern __shared__ __align__(128) uint8_t smem[];
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem));

    // L2 CTA swizzle: kUtqPrefillGemmGroupM m-tiles sweep N together.
    const int grid_m = (p.m + BM - 1) >> 7;
    const int grid_n = (p.n_strip + BN - 1) >> 7;
    const int group_blocks = kUtqPrefillGemmGroupM * grid_n;
    const int bid = static_cast<int>(blockIdx.x);
    const int first_m = (bid / group_blocks) * kUtqPrefillGemmGroupM;
    const int rem_m = grid_m - first_m;
    const int cur_gm = rem_m < kUtqPrefillGemmGroupM ? rem_m : kUtqPrefillGemmGroupM;
    const int in_group = bid % group_blocks;
    const int m0 = (first_m + (in_group % cur_gm)) << 7;
    const int n0 = (in_group / cur_gm) << 7;

    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int wm = warp >> 2;
    const int wn = warp & 3;

    // Global -> smem loader (cp.async.cg 16 B, zero-fill predication).
    // Host bounds cur_m * K <= 2^31 and n_strip * K <= 2^25 so 32-bit element offsets never wrap and save 4 regs.
    const int lch = tid & 3;
    const int lrow = tid >> 2;
    const int lsw = (lrow >> 1) & 3;
    const uint32_t dst0 = static_cast<uint32_t>(lrow * ROW_B + ((lch ^ lsw) << 4));
    uint32_t amask = 0u, bmask = 0u;
    #pragma unroll
    for (int i = 0; i < A_IT; ++i)
        amask |= static_cast<uint32_t>(m0 + lrow + i * RSTEP < p.m) << i;
    #pragma unroll
    for (int i = 0; i < B_IT; ++i)
        bmask |= static_cast<uint32_t>(n0 + lrow + i * RSTEP < p.n_strip) << i;
    const uint32_t a_off = static_cast<uint32_t>(m0 + lrow) * static_cast<uint32_t>(p.k) + static_cast<uint32_t>(lch << 3);
    const uint32_t b_off = static_cast<uint32_t>(n0 + lrow) * static_cast<uint32_t>(p.k) + static_cast<uint32_t>(lch << 3);
    const uint32_t rstep_k = static_cast<uint32_t>(RSTEP) * static_cast<uint32_t>(p.k);
    const int n_steps = (p.k + BK - 1) >> 5;

    auto issue = [&](int ks, uint32_t slot_off)
    {
        if (ks < n_steps)
        {
            const uint32_t k0 = static_cast<uint32_t>(ks << 5);
            const bool kv = static_cast<int>(k0) + (lch << 3) < p.k;
            const uint32_t sa = sbase + slot_off + dst0;
            #pragma unroll
            for (int i = 0; i < A_IT; ++i)
            {
                const bool v = kv && ((amask >> i) & 1u);
                pqx_cp16z_u32(sa + static_cast<uint32_t>(i * RSTEP * ROW_B),
                              p.a16 + (v ? (a_off + k0 + static_cast<uint32_t>(i) * rstep_k) : 0u), v);
            }
            #pragma unroll
            for (int i = 0; i < B_IT; ++i)
            {
                const bool v = kv && ((bmask >> i) & 1u);
                pqx_cp16z_u32(sa + static_cast<uint32_t>(A_BYTES + i * RSTEP * ROW_B),
                              p.w16 + (v ? (b_off + k0 + static_cast<uint32_t>(i) * rstep_k) : 0u), v);
            }
        }
        pqx_cp_commit();
    };

    const int sw = (lane >> 1) & 3;
    const int ya = (lane >> 4) ^ sw;
    const int yb = ((lane >> 3) & 1) ^ sw;
    const uint32_t a_row_off = static_cast<uint32_t>((wm * WM + (lane & 15)) * ROW_B);
    const uint32_t b_row_off = static_cast<uint32_t>(A_BYTES + (wn * WN + ((lane >> 4) << 3) + (lane & 7)) * ROW_B);

    float acc[MI][NI][4];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int j = 0; j < NI; ++j)
            #pragma unroll
            for (int t = 0; t < 4; ++t) acc[i][j][t] = 0.0f;

    auto next_slot = [](uint32_t s) -> uint32_t
    {
        return s + static_cast<uint32_t>(STAGE_BYTES) == static_cast<uint32_t>(STAGES * STAGE_BYTES)
                   ? 0u
                   : s + static_cast<uint32_t>(STAGE_BYTES);
    };

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) issue(s, static_cast<uint32_t>(s * STAGE_BYTES));
    uint32_t rd = 0u;
    uint32_t wr = static_cast<uint32_t>((STAGES - 1) * STAGE_BYTES);

    uint32_t af[MI][4], bf[2][NI][2];
    pqx_cp_wait<STAGES - 2>();
    __syncthreads();
    {
        const uint32_t ao = sbase + rd + a_row_off + static_cast<uint32_t>(ya << 4);
        #pragma unroll
        for (int mi = 0; mi < MI; ++mi)
            pqx_ldmatrix_x4_u32(af[mi][0], af[mi][1], af[mi][2], af[mi][3], ao + static_cast<uint32_t>(mi * 16 * ROW_B));
        const uint32_t bo = sbase + rd + b_row_off + static_cast<uint32_t>(yb << 4);
        #pragma unroll
        for (int nj = 0; nj < NI / 2; ++nj)
            pqx_ldmatrix_x4_u32(bf[0][2 * nj][0], bf[0][2 * nj][1], bf[0][2 * nj + 1][0], bf[0][2 * nj + 1][1],
                                bo + static_cast<uint32_t>(nj * 16 * ROW_B));
    }

    for (int ks = 0; ks < n_steps; ++ks)
    {
        const int krem = p.k - (ks << 5);
        #pragma unroll
        for (int kh = 0; kh < KH; ++kh)
        {
            const int nk = (kh + 1) & 1;
            const uint32_t st = sbase + rd;
            const uint32_t bo = st + b_row_off + static_cast<uint32_t>((((nk << 1) ^ yb)) << 4);
            #pragma unroll
            for (int nj = 0; nj < NI / 2; ++nj)
                pqx_ldmatrix_x4_u32(bf[nk][2 * nj][0], bf[nk][2 * nj][1], bf[nk][2 * nj + 1][0], bf[nk][2 * nj + 1][1],
                                    bo + static_cast<uint32_t>(nj * 16 * ROW_B));
            if (kh == 0)
            {
                issue(ks + STAGES - 1, wr);
                wr = next_slot(wr);
            }
            const bool live = (kh == 0) || (16 < krem);
            const uint32_t ao = st + a_row_off + static_cast<uint32_t>((((nk << 1) ^ ya)) << 4);
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
            {
                if (live)
                {
                    #pragma unroll
                    for (int ni = 0; ni < NI; ++ni)
                        pqx_mma_m16n8k16_f32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                                             af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                             bf[kh & 1][ni][0], bf[kh & 1][ni][1]);
                }
                pqx_ldmatrix_x4_u32(af[mi][0], af[mi][1], af[mi][2], af[mi][3], ao + static_cast<uint32_t>(mi * 16 * ROW_B));
            }
            if (kh == KH - 2)
            {
                pqx_cp_wait<STAGES - 2>();
                __syncthreads();
                rd = next_slot(rd);
            }
        }
    }

    // ---- fused exact Mode H16 epilogue (2 x 64-row smem halves -> 1 copy of epilogue, 0 bank conflicts, 0 spill) ----
    // Stage wm=0 (rows 0..63) then wm=1 (rows 64..127) through sAcc[64][136] (34.8 KiB <= 48 KiB).
    // All 32 lanes of each warp read one full 128-col row (4 contiguous cols/lane, single leaf, 16-B aligned) via
    // conflict-free float4 loads, run one shared Mode H16 fast path + cold non-unrolled fallback, and stream-store.
    pqx_cp_wait<0>();
    float* sAcc = reinterpret_cast<float*>(smem);
    const int ep_col = lane << 2;
    const int gc = n0 + ep_col;
    const bool col_valid = gc < p.n_strip;
    const int gcol = p.col_begin + gc;
    UtqLeaf ep_leaf{};
    int ep_lc = 0;
    uint32_t sv_b[4] = {};
    uint32_t sv_emin = 255u, sv_emax = 0u;
    if (col_valid)
    {
        ep_leaf = utq_prefill_pick_leaf(p.leaf, utq_prefill_leaf_of_col(p.leaf, p.num_leaves, gcol));
        ep_lc = gcol - ep_leaf.col_offset;
        const uint2 sv_v = *reinterpret_cast<const uint2*>(ep_leaf.sv + ep_lc);
        const uint32_t sv_w[2] = { sv_v.x, sv_v.y };
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const float f = utq_h2f(static_cast<uint16_t>(sv_w[i >> 1] >> (16 * (i & 1))), ep_leaf.scale_bf16);
            const uint32_t b = pqx_bf16_fbits(f);
            sv_b[i] = b;
            const uint32_t ve = (b >> 23) & 0xFFu;
            sv_emin = ve < sv_emin ? ve : sv_emin;
            sv_emax = ve > sv_emax ? ve : sv_emax;
        }
    }
    const bool sv_norm = col_valid && (sv_emin >= 1u) && (sv_emax <= 254u);
    const bool is_f32 = p.out_fmt == kUtqOutF32;
    const bool out_bf16 = p.out_fmt == kUtqOutBF16;
    const int g = lane >> 2;
    const int t2 = (lane & 3) << 1;

    #pragma unroll 1
    for (int half = 0; half < 2; ++half)
    {
        __syncthreads();
        if (wm == half)
        {
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
            {
                const int rl = mi * 16 + g;
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni)
                {
                    const int cl = wn * WN + ni * 8 + t2;
                    *reinterpret_cast<float2*>(&sAcc[rl * kAccLd + cl]) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(&sAcc[(rl + 8) * kAccLd + cl]) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();
        if (col_valid)
        {
            #pragma unroll 1
            for (int r = warp; r < 64; r += 8)
            {
                const int gr = m0 + half * 64 + r;
                if (gr >= p.m) break;
                const int row_e = __ldg(p.row_exp + gr);
                const float4 cv = *reinterpret_cast<const float4*>(&sAcc[r * kAccLd + ep_col]);
                const float cs[4] = { cv.x, cv.y, cv.z, cv.w };
                const int64_t o_off = static_cast<int64_t>(gr) * p.n_total + gcol;
                const bool e_ok = sv_norm &&
                                  (static_cast<int>(sv_emin) + row_e >= 1) &&
                                  (static_cast<int>(sv_emax) + row_e <= 254);
                const uint32_t e_add = static_cast<uint32_t>(row_e) << 23;
                if (is_f32)
                {
                    float out_f[4];
                    bool fast_ok = e_ok;
                    if (e_ok)
                    {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            const float pr = pqx_bf16_fmul_hw(cs[i], pqx_bf16_ffrom(sv_b[i] + e_add));
                            const uint32_t pa = pqx_bf16_fbits(pr) & 0x7FFFFFFFu;
                            fast_ok = fast_ok && (pa >= 0x00800000u) && (pa < 0x7F800000u);
                            out_f[i] = pr;
                        }
                    }
                    if (__builtin_expect(!fast_ok, 0))
                    {
                        #pragma unroll 1
                        for (int i = 0; i < 4; ++i)
                        {
                            float v = utq_h16_elem_f32(sAcc[r * kAccLd + ep_col + i],
                                                       utq_h2f(ep_leaf.sv[ep_lc + i], ep_leaf.scale_bf16), row_e);
                            if (p.bias) v = pqx_bf16_fadd(v, static_cast<const float*>(p.bias)[gcol + i]);
                            static_cast<float*>(p.out)[o_off + i] = v;
                        }
                        continue;
                    }
                    if (p.bias)
                    {
                        const float4 bv = *reinterpret_cast<const float4*>(static_cast<const float*>(p.bias) + gcol);
                        out_f[0] = pqx_bf16_fadd(out_f[0], bv.x);
                        out_f[1] = pqx_bf16_fadd(out_f[1], bv.y);
                        out_f[2] = pqx_bf16_fadd(out_f[2], bv.z);
                        out_f[3] = pqx_bf16_fadd(out_f[3], bv.w);
                    }
                    pqx_stream_store_u4(static_cast<float*>(p.out) + o_off,
                                        make_uint4(pqx_bf16_fbits(out_f[0]), pqx_bf16_fbits(out_f[1]),
                                                   pqx_bf16_fbits(out_f[2]), pqx_bf16_fbits(out_f[3])));
                }
                else
                {
                    uint16_t vh[4];
                    bool fast_ok = e_ok;
                    if (e_ok)
                    {
                        if (out_bf16)
                        {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float pr = pqx_bf16_fmul_hw(cs[i], pqx_bf16_ffrom(sv_b[i] + e_add));
                                const uint32_t pb = pqx_bf16_fbits(pr);
                                const uint32_t pa = pb & 0x7FFFFFFFu;
                                fast_ok = fast_ok && (pa >= 0x00800000u) && (pa < 0x7F800000u) && ((pb & 0xFFFFu) != 0x8000u);
                                vh[i] = static_cast<uint16_t>((pb + 0x7FFFu + ((pb >> 16) & 1u)) >> 16);
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i)
                            {
                                const float pr = pqx_bf16_fmul_hw(cs[i], pqx_bf16_ffrom(sv_b[i] + e_add));
                                const uint32_t pb = pqx_bf16_fbits(pr);
                                const uint32_t pa = pb & 0x7FFFFFFFu;
                                fast_ok = fast_ok && (pa >= 0x38800000u) && (pa < 0x7F800000u) && ((pb & 0x1FFFu) != 0x1000u);
                                const uint32_t sign = (pb >> 16) & 0x8000u;
                                const uint32_t r16 = pa - 0x38000000u;
                                vh[i] = (pa >= 0x477FF000u)
                                            ? static_cast<uint16_t>(sign | 0x7C00u)
                                            : static_cast<uint16_t>(sign | ((r16 + 0x0FFFu + ((r16 >> 13) & 1u)) >> 13));
                            }
                        }
                    }
                    if (__builtin_expect(!fast_ok, 0))
                    {
                        #pragma unroll 1
                        for (int i = 0; i < 4; ++i)
                        {
                            uint16_t v = utq_h16_elem_16(sAcc[r * kAccLd + ep_col + i],
                                                         utq_h2f(ep_leaf.sv[ep_lc + i], ep_leaf.scale_bf16),
                                                         row_e, out_bf16);
                            if (p.bias)
                            {
                                const uint16_t b_h = static_cast<const uint16_t*>(p.bias)[gcol + i];
                                const float s = pqx_bf16_fadd(utq_h2f(v, out_bf16), utq_h2f(b_h, out_bf16));
                                v = out_bf16 ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
                            }
                            static_cast<uint16_t*>(p.out)[o_off + i] = v;
                        }
                        continue;
                    }
                    if (p.bias)
                    {
                        const uint2 bv = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(p.bias) + gcol);
                        const uint32_t bw[2] = { bv.x, bv.y };
                        #pragma unroll
                        for (int i = 0; i < 4; ++i)
                        {
                            const uint16_t b_h = static_cast<uint16_t>(bw[i >> 1] >> (16 * (i & 1)));
                            const float s = pqx_bf16_fadd(utq_h2f(vh[i], out_bf16), utq_h2f(b_h, out_bf16));
                            vh[i] = out_bf16 ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
                        }
                    }
                    pqx_stream_store_u2(static_cast<uint16_t*>(p.out) + o_off,
                                        make_uint2(static_cast<uint32_t>(vh[0]) | (static_cast<uint32_t>(vh[1]) << 16),
                                                   static_cast<uint32_t>(vh[2]) | (static_cast<uint32_t>(vh[3]) << 16)));
                }
            }
        }
    }
#endif
}
