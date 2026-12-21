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
    const uint32_t sb = pqx_bf16_fbits(s);
    const uint32_t vb = pqx_bf16_fbits(sv);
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
    const uint32_t sb = pqx_bf16_fbits(s);
    const uint32_t vb = pqx_bf16_fbits(sv);
    const uint32_t sa = sb & 0x7FFFFFFFu;
    const uint32_t va = vb & 0x7FFFFFFFu;
    if (sa != 0u && va != 0u && sa < 0x7F800000u && va < 0x7F800000u)
        return pqx_bf16_ffrom(utq_h16_exact_finite<8, 23, 127>(sb, vb, row_e));
    return pqx_d2f_rn(ldexp(static_cast<double>(s) * static_cast<double>(sv), row_e));
}

// Vectorized Mode H16 epilogue: each thread processes 8 contiguous columns (guaranteed single leaf, 16 B aligned)
// from L2/L3-hot C_f32 [m_strip, n_strip] into out [m, n_total].
__global__ __launch_bounds__(kUtqThreads)
void utq_h16_epilogue(UtqPrefillEpiParams p)
{
    const int n_vec8 = p.n_strip >> 3;
    const int64_t total_vec8 = static_cast<int64_t>(p.m_strip) * n_vec8;
    const int64_t stride = static_cast<int64_t>(gridDim.x) * kUtqThreads;
    for (int64_t idx = static_cast<int64_t>(blockIdx.x) * kUtqThreads + threadIdx.x; idx < total_vec8; idx += stride)
    {
        const int m_loc = static_cast<int>(idx / n_vec8);
        const int j = static_cast<int>(idx % n_vec8);
        const int n_loc = j << 3;
        const int row = p.m0 + m_loc;
        const int col = p.col_begin + n_loc;
        const UtqLeaf L = utq_prefill_pick_leaf(p.leaf, utq_prefill_leaf_of_col(p.leaf, p.num_leaves, col));
        const int lc = col - L.col_offset;
        const int row_e = p.row_exp[row];

        const int64_t c_off = static_cast<int64_t>(m_loc) * p.n_strip + n_loc;
        const uint4 c0u = pqx_stream_load_u4(p.c32 + c_off);
        const uint4 c1u = pqx_stream_load_u4(p.c32 + c_off + 4);
        const float cs[8] = {
            pqx_bf16_ffrom(c0u.x), pqx_bf16_ffrom(c0u.y), pqx_bf16_ffrom(c0u.z), pqx_bf16_ffrom(c0u.w),
            pqx_bf16_ffrom(c1u.x), pqx_bf16_ffrom(c1u.y), pqx_bf16_ffrom(c1u.z), pqx_bf16_ffrom(c1u.w)
        };

        const uint4 sv_v = *reinterpret_cast<const uint4*>(L.sv + lc);
        const uint32_t sv_w[4] = { sv_v.x, sv_v.y, sv_v.z, sv_v.w };
        const int64_t o_off = static_cast<int64_t>(row) * p.n_total + col;

        if (p.out_fmt == kUtqOutF32)
        {
            float out_f[8];
            if (p.bias)
            {
                const float4 b0 = *reinterpret_cast<const float4*>(static_cast<const float*>(p.bias) + col);
                const float4 b1 = *reinterpret_cast<const float4*>(static_cast<const float*>(p.bias) + col + 4);
                const float bs[8] = { b0.x, b0.y, b0.z, b0.w, b1.x, b1.y, b1.z, b1.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const uint16_t sv_h = static_cast<uint16_t>(sv_w[i >> 1] >> (16 * (i & 1)));
                    const float y = utq_h16_elem_f32(cs[i], utq_h2f(sv_h, L.scale_bf16), row_e);
                    out_f[i] = pqx_bf16_fadd(y, bs[i]);
                }
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const uint16_t sv_h = static_cast<uint16_t>(sv_w[i >> 1] >> (16 * (i & 1)));
                    out_f[i] = utq_h16_elem_f32(cs[i], utq_h2f(sv_h, L.scale_bf16), row_e);
                }
            }
            float* dst = static_cast<float*>(p.out) + o_off;
            pqx_stream_store_u4(dst, make_uint4(pqx_bf16_fbits(out_f[0]), pqx_bf16_fbits(out_f[1]),
                                                pqx_bf16_fbits(out_f[2]), pqx_bf16_fbits(out_f[3])));
            pqx_stream_store_u4(dst + 4, make_uint4(pqx_bf16_fbits(out_f[4]), pqx_bf16_fbits(out_f[5]),
                                                    pqx_bf16_fbits(out_f[6]), pqx_bf16_fbits(out_f[7])));
        }
        else
        {
            const bool bf = p.out_fmt == kUtqOutBF16;
            uint32_t out_w[4] = { 0u, 0u, 0u, 0u };
            if (p.bias)
            {
                const uint4 bv = *reinterpret_cast<const uint4*>(static_cast<const uint16_t*>(p.bias) + col);
                const uint32_t bw[4] = { bv.x, bv.y, bv.z, bv.w };
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const uint16_t sv_h = static_cast<uint16_t>(sv_w[i >> 1] >> (16 * (i & 1)));
                    const uint16_t b_h = static_cast<uint16_t>(bw[i >> 1] >> (16 * (i & 1)));
                    uint16_t v = utq_h16_elem_16(cs[i], utq_h2f(sv_h, L.scale_bf16), row_e, bf);
                    const float s = pqx_bf16_fadd(utq_h2f(v, bf), utq_h2f(b_h, bf));
                    v = bf ? pqx_f32_to_bf16(s) : pqx_f32_to_f16(s);
                    out_w[i >> 1] |= static_cast<uint32_t>(v) << (16 * (i & 1));
                }
            }
            else
            {
                #pragma unroll
                for (int i = 0; i < 8; ++i)
                {
                    const uint16_t sv_h = static_cast<uint16_t>(sv_w[i >> 1] >> (16 * (i & 1)));
                    const uint16_t v = utq_h16_elem_16(cs[i], utq_h2f(sv_h, L.scale_bf16), row_e, bf);
                    out_w[i >> 1] |= static_cast<uint32_t>(v) << (16 * (i & 1));
                }
            }
            pqx_stream_store_u4(static_cast<uint16_t*>(p.out) + o_off, make_uint4(out_w[0], out_w[1], out_w[2], out_w[3]));
        }
    }
}
