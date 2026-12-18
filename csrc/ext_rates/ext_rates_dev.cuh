#pragma once

// SPDX-License-Identifier: MIT
// Device code of the extended mul1 half rates K = KA + 0.5, KA in 4..6 (and 1..3 for reconstruct).
//
// Adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp):
//   quant/exl3_dq.cuh            dq8_half and the 3-word K = 5..7 extractors -> xr_lane_meta, xr_extract8
//   quant/codebook.cuh           mul1 multiplier and affine constants        -> xr_centered, K_INV, K_BIAS
//   quant/exl3_moe_coop_kernel.cuh, quant/hadamard_inner.cuh  had128         -> xr_had128
//   quant/exl3_moe_coop_dp4a.cu  4 tiles per warp, double-buffered staging   -> xr_gemv_kernel
//   quant/reconstruct.cu         one tile per warp                           -> xr_recon_kernel
// Why upstream cannot be called for KA >= 4: a tile has 36, 44 or 52 words, more than the 5-bit
// word-index fields of DqLaneMeta<KA, true> hold, and four windows span 18 + 3 * KA = 33 or 36 bits
// at KA = 5 or 6, more than one funnel shift returns. xr_extract8 takes three words and two funnel
// shifts for all eight windows (20 + 7 * KA <= 62 bits) with 6-bit index fields.

#include "pqx_compat.cuh"

namespace ext_rates {

constexpr uint32_t MUL1_M  = 0x83DCD12Du;
constexpr uint32_t MAGIC_U = 0x4B000000u;           // 2^23 as fp32 bits
constexpr float    MAGIC_F = 8389118.0f;            // 2^23 + 510
constexpr float    K_INV   = 0.00676727294921875f;  // fp16 0x1eee = 1774 / 2^18
constexpr float    K_RESID = -0.0018157958984375f;  // -476 / 2^18
constexpr float    K_BIAS  = -10.3828125f;          // fp16 0xc931 = -1534 * K_INV + K_RESID
constexpr float    R_SCALE = 0.088388347648f;       // 1 / sqrt(128)

constexpr int XR_MAX_ROWS = 16;                     // scratch rows; the tensor-core step reads 16 rows
constexpr int XR_KSPLIT_MAX = 8;
constexpr int XR_THREADS = 256;
constexpr int XR_WARPS = 8;
constexpr int XR_FMT_F16 = 0, XR_FMT_BF16 = 1, XR_FMT_U8_LUT = 2, XR_FMT_F32 = 3;

struct XrParams
{
    const uint32_t* trellis;    // [tiles_k, tiles_n, 4 * k2] uint32 view of the extended trellis tensor
    const half* suh;            // [in_pad]
    const half* svh;            // [out_pad], or null: no output scale
    const half* x;              // [m, in_f]
    void* out;                  // [m, out_f] (serve) or the reconstruct target
    float* xh;                  // [XR_MAX_ROWS, in_pad] rotated input, fp32
    half* xh16;                 // [XR_MAX_ROWS, in_pad] rotated input, fp16
    float* sa_part;             // [XR_MAX_ROWS, in_pad / 128] sums of the rotated input
    float* row_scale;           // [XR_MAX_ROWS] exact power-of-two per-row MMA input downscale (>= 1.0)
    float* acc;                 // [XR_KSPLIT_MAX, XR_MAX_ROWS, out_pad] partial sums
    const uint8_t* lut;         // [1024] byte per mul1 byte sum (reconstruct, XR_FMT_U8_LUT)
    int m, in_f, out_f, in_pad, out_pad, tiles_k, tiles_n;
    int ksplit, out_fmt, has_out_had, transposed, use_f16_sa;
    float kc, out_scale, out_scale2;
};

template <int KA> constexpr int XR_TWORDS = 4 * (2 * KA + 1);    // uint32 words of one tile

// Lane constant: idx0 | idx1 << 6 | idx2 << 12 | shift << 18 (ext_rates.lane_meta is the model)
template <int KA>
__device__ __forceinline__ uint32_t xr_lane_meta(int lane_id)
{
    constexpr int bits2 = 2 * KA + 1;
    constexpr int words = 4 * bits2;
    static_assert(KA >= 1 && KA <= 6 && 7 * KA + 4 + 16 <= 64 && words <= 64, "eight windows in 64 bits");
    const int e7 = (4 * lane_id + 132) * bits2;     // end bit of window 7, plus one tile for the wrap
    const uint32_t idx2 = (uint32_t) (((e7 - 1) >> 5) - words);
    const uint32_t idx1 = idx2 ? idx2 - 1u : (uint32_t) (words - 1);
    const uint32_t idx0 = idx1 ? idx1 - 1u : (uint32_t) (words - 1);
    return idx0 | (idx1 << 6) | (idx2 << 12) | ((uint32_t) ((-e7) & 31) << 18);
}

// Window J of 8: its end is O bits before the end of window 7 (odd positions carry KA + 1 bits)
template <int KA, int J>
__device__ __forceinline__ uint32_t xr_win(uint32_t lo, uint32_t mid)
{
    constexpr int O = (7 - J) * KA + (8 - J) / 2;
    if constexpr (O + 16 <= 32) return (lo >> O) & 0xffffu;
    else if constexpr (O >= 32) return (mid >> (O - 32)) & 0xffffu;
    else return xr_fsr(lo, mid, O) & 0xffffu;
}

template <int KA>
__device__ __forceinline__ void xr_extract8(const uint32_t* tile, uint32_t p0,
    uint32_t& w0, uint32_t& w1, uint32_t& w2, uint32_t& w3,
    uint32_t& w4, uint32_t& w5, uint32_t& w6, uint32_t& w7)
{
    const uint32_t u0 = tile[p0 & 63u];
    const uint32_t u1 = tile[(p0 >> 6) & 63u];
    const uint32_t u2 = tile[(p0 >> 12) & 63u];
    const uint32_t sh = p0 >> 18;
    const uint32_t lo = xr_fsr(u2, u1, sh);         // the 32 ring bits that end at window 7
    const uint32_t mid = xr_fsr(u1, u0, sh);        // the 32 bits before them
    w0 = xr_win<KA, 0>(lo, mid); w1 = xr_win<KA, 1>(lo, mid);
    w2 = xr_win<KA, 2>(lo, mid); w3 = xr_win<KA, 3>(lo, mid);
    w4 = xr_win<KA, 4>(lo, mid); w5 = xr_win<KA, 5>(lo, mid);
    w6 = xr_win<KA, 6>(lo, mid); w7 = xr_win<KA, 7>(lo, mid);
}

// Byte sum s in 0..1020 of the mul1 product; the weight is K_INV * (s - 510) + K_RESID
__device__ __forceinline__ uint32_t xr_bsum(uint32_t w, uint32_t add) { return xr_bytesum_add(w * MUL1_M, add); }

// s - 510 as fp32, exact
__device__ __forceinline__ float xr_centered(uint32_t w) { return __uint_as_float(xr_bsum(w, MAGIC_U)) - MAGIC_F; }

// (1024 + s0, 1024 + s1) as two exact fp16
__device__ __forceinline__ uint32_t xr_raw_h2(uint32_t w0, uint32_t w1)
{
    return xr_bsum(w0, 0x6400u) | (xr_bsum(w1, 0x6400u) << 16);
}

// FP32 -> BF16 bits, round to nearest even (ext_rates.bf16_bits is the model)
__device__ __forceinline__ uint16_t xr_bf16_rn(float f)
{
    const uint32_t b = __float_as_uint(f);
    return (uint16_t) ((b + 0x7FFFu + ((b >> 16) & 1u)) >> 16);
}

// 128-point normalized Hadamard across the warp, 4 values per lane
__device__ __forceinline__ void xr_had128(float& v0, float& v1, float& v2, float& v3, int lane)
{
    const float s0 = v0 + v1, d0 = v0 - v1, s1 = v2 + v3, d1 = v2 - v3;
    float h0 = s0 + s1, h1 = d0 + d1, h2 = s0 - s1, h3 = d0 - d1;
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        h0 = fmaf(h0, sign, __shfl_xor_sync(0xffffffffu, h0, i));
        h1 = fmaf(h1, sign, __shfl_xor_sync(0xffffffffu, h1, i));
        h2 = fmaf(h2, sign, __shfl_xor_sync(0xffffffffu, h2, i));
        h3 = fmaf(h3, sign, __shfl_xor_sync(0xffffffffu, h3, i));
    }
    v0 = h0 * R_SCALE; v1 = h1 * R_SCALE; v2 = h2 * R_SCALE; v3 = h3 * R_SCALE;
}

__device__ __forceinline__ float xr_warp_sum(float s)
{
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        s += __shfl_xor_sync(0xffffffffu, s, o);
    return s;
}

// k-slices [k0, k1) of split `split` out of p.ksplit
__device__ __forceinline__ void xr_split_range(const XrParams& p, int split, int& k0, int& k1)
{
    const int per = (p.tiles_k + p.ksplit - 1) / p.ksplit;
    k0 = min(p.tiles_k, split * per);
    k1 = min(p.tiles_k, k0 + per);
}

// ---------------------------------------------------------------------------------------------------
// Input rotation: xh[row] = had128((x[row] * suh) padded with zeros to in_pad), per 128 block.
// One block (XR_WARPS warps) per row. For MMA (use_f16_sa != 0), finds the row maximum first, applies
// an exact power-of-two downscale when > 65504 so xh16 never overflows FP16, and accumulates sa_part
// from the exact rounded FP16 operands consumed by xr_mma_kernel.

__global__ __launch_bounds__(XR_THREADS, 1)
void xr_rot_kernel(XrParams p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x;
    const int nparts = p.in_pad >> 7;
    const half* xr = p.x + (size_t) row * p.in_f;
    float* xh_row = p.xh + (size_t) row * p.in_pad;
    float* sa_row = p.sa_part + (size_t) row * nparts;
    __shared__ float s_wmax[XR_WARPS];
    __shared__ float s_inv;

    float my_max = 0.0f;
    for (int chunk = warp; chunk < nparts; chunk += XR_WARPS)
    {
        const int col = chunk * 128 + lane * 4;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        if (col + 0 < p.in_f) v0 = __half2float(xr[col + 0]) * __half2float(p.suh[col + 0]);
        if (col + 1 < p.in_f) v1 = __half2float(xr[col + 1]) * __half2float(p.suh[col + 1]);
        if (col + 2 < p.in_f) v2 = __half2float(xr[col + 2]) * __half2float(p.suh[col + 2]);
        if (col + 3 < p.in_f) v3 = __half2float(xr[col + 3]) * __half2float(p.suh[col + 3]);
        xr_had128(v0, v1, v2, v3, lane);
        *((float4*) (xh_row + col)) = make_float4(v0, v1, v2, v3);
        if (p.use_f16_sa)
            my_max = fmaxf(my_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
        else
        {
            const float s = xr_warp_sum(v0 + v1 + v2 + v3);
            if (lane == 0) sa_row[chunk] = s;
        }
    }

    if (!p.use_f16_sa)
    {
        if (threadIdx.x == 0) p.row_scale[row] = 1.0f;
        return;
    }

    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        my_max = fmaxf(my_max, __shfl_xor_sync(0xffffffffu, my_max, o));
    if (lane == 0) s_wmax[warp] = my_max;
    __syncthreads();

    if (threadIdx.x == 0)
    {
        float rmax = 0.0f;
        #pragma unroll
        for (int w = 0; w < XR_WARPS; ++w) rmax = fmaxf(rmax, s_wmax[w]);
        float rscale = 1.0f, inv_rscale = 1.0f;
        const uint32_t rb = __float_as_uint(rmax);
        if (rmax > 65504.0f && (rb & 0x7F800000u) < 0x7F800000u)
        {
            const uint32_t exp_bits = ((rb + 0x007FFFFFu) & 0x7F800000u) - (15u << 23);
            rscale = __uint_as_float(exp_bits);
            inv_rscale = __uint_as_float((254u << 23) - exp_bits);
        }
        p.row_scale[row] = rscale;
        s_inv = inv_rscale;
    }
    __syncthreads();

    const float inv_rscale = s_inv;
    half* xh16_row = p.xh16 + (size_t) row * p.in_pad;
    for (int chunk = warp; chunk < nparts; chunk += XR_WARPS)
    {
        const int col = chunk * 128 + lane * 4;
        const float4 t = *((const float4*) (xh_row + col));
        const half2 h01 = __floats2half2_rn(t.x * inv_rscale, t.y * inv_rscale);
        const half2 h23 = __floats2half2_rn(t.z * inv_rscale, t.w * inv_rscale);
        *((half2*) (xh16_row + col)) = h01;
        *((half2*) (xh16_row + col + 2)) = h23;
        const float s = xr_warp_sum(__low2float(h01) + __high2float(h01) + __low2float(h23) + __high2float(h23));
        if (lane == 0) sa_row[chunk] = s;
    }
}

// ---------------------------------------------------------------------------------------------------
// dp4a GEMV. A block serves 4 output tiles (64 columns), one k split and ROWS input rows. Each of the
// 8 warps takes one part of the k range. A lane owns two output columns and 32 weights per k slice.

template <int KA, int ROWS>
__device__ __forceinline__ void xr_gemv_run(const uint32_t* tile, uint32_t meta, const float* ak, size_t a_stride,
                                            int r, float (&acc)[2 * ROWS])
{
    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    xr_extract8<KA>(tile, meta, w0, w1, w2, w3, w4, w5, w6, w7);
    const float f0 = xr_centered(w0), f1 = xr_centered(w1), f2 = xr_centered(w2), f3 = xr_centered(w3);
    const float f4 = xr_centered(w4), f5 = xr_centered(w5), f6 = xr_centered(w6), f7 = xr_centered(w7);
    #pragma unroll
    for (int q = 0; q < ROWS; ++q)
    {
        const float2* a2 = (const float2*) (ak + (size_t) q * a_stride);
        const float2 p01 = a2[r];           // input rows 2r, 2r + 1 of the k tile
        const float2 p89 = a2[r + 4];       // input rows 2r + 8, 2r + 9
        float e0 = acc[2 * q], e1 = acc[2 * q + 1];
        e0 = fmaf(p01.x, f0, e0); e0 = fmaf(p01.y, f1, e0); e0 = fmaf(p89.x, f2, e0); e0 = fmaf(p89.y, f3, e0);
        e1 = fmaf(p01.x, f4, e1); e1 = fmaf(p01.y, f5, e1); e1 = fmaf(p89.x, f6, e1); e1 = fmaf(p89.y, f7, e1);
        acc[2 * q] = e0; acc[2 * q + 1] = e1;
    }
}

template <int KA, int ROWS>
__global__ __launch_bounds__(XR_THREADS, 1)
void xr_gemv_kernel(XrParams p)
{
    constexpr int TWORDS = XR_TWORDS<KA>;
    constexpr int GWORDS = 4 * TWORDS;              // 144, 176, 208 words
    constexpr int CHUNKS = GWORDS / 4;              // 36, 44, 52 chunks of 16 B
    static_assert(CHUNKS > 32 && CHUNKS <= 64 && ROWS * 64 <= XR_THREADS, "gemv geometry");
    __shared__ __align__(16) uint32_t s_stage[XR_WARPS][XR_STAGE_BUFS * GWORDS];
    __shared__ float s_red[XR_WARPS][ROWS][64];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = blockIdx.x;
    const int split = blockIdx.y;
    const int row0 = blockIdx.z * ROWS;
    int kb0, kb1;
    xr_split_range(p, split, kb0, kb1);
    const int part = (kb1 - kb0 + XR_WARPS - 1) / XR_WARPS;
    const int ks0 = min(kb1, kb0 + warp * part);
    const int ks1 = min(kb1, ks0 + part);

    const size_t slice_stride = (size_t) p.tiles_n * TWORDS;
    const uint32_t* bp = p.trellis + (size_t) ks0 * slice_stride + (size_t) (group * 4) * TWORDS + lane * 4;
    uint32_t* stage = s_stage[warp];
    const int lid0 = (lane & 7) << 2;
    const uint32_t m0 = xr_lane_meta<KA>(lid0 | 0), m1 = xr_lane_meta<KA>(lid0 | 1);
    const uint32_t m2 = xr_lane_meta<KA>(lid0 | 2), m3 = xr_lane_meta<KA>(lid0 | 3);
    const int tile_off = (lane >> 3) * TWORDS;
    const float* a = p.xh + (size_t) row0 * p.in_pad;

    float acc[2 * ROWS];
    #pragma unroll
    for (int i = 0; i < 2 * ROWS; ++i) acc[i] = 0.0f;

#if XR_STAGE_BUFS == 1
    // Direct loads (HIP): one slice buffer per warp. The warp is both the producer and the consumer of its
    // buffer, so the first __syncwarp() orders the copy before the reads (RAW) and the second orders every
    // read of this slice before the next copy overwrites it (WAR).
    for (int ks = ks0; ks < ks1; ++ks)
    {
        xr_cp16(stage + lane * 4, bp);
        if (lane + 32 < CHUNKS) xr_cp16(stage + (lane + 32) * 4, bp + 32 * 4);
        bp += slice_stride;
        __syncwarp();
        const uint32_t* tile = stage + tile_off;
        const float* ak = a + (ks << 4);
        xr_gemv_run<KA, ROWS>(tile, m0, ak, (size_t) p.in_pad, 0, acc);
        xr_gemv_run<KA, ROWS>(tile, m1, ak, (size_t) p.in_pad, 1, acc);
        xr_gemv_run<KA, ROWS>(tile, m2, ak, (size_t) p.in_pad, 2, acc);
        xr_gemv_run<KA, ROWS>(tile, m3, ak, (size_t) p.in_pad, 3, acc);
        __syncwarp();
    }
#else
    if (ks0 < ks1)
    {
        xr_cp16(stage + lane * 4, bp);
        if (lane + 32 < CHUNKS) xr_cp16(stage + (lane + 32) * 4, bp + 32 * 4);
        bp += slice_stride;
        xr_cp_commit();
        int cur = 0;
        for (int ks = ks0; ks < ks1; ++ks)
        {
            const int nxt = cur ^ 1;
            if (ks + 1 < ks1)
            {
                uint32_t* dst = stage + nxt * GWORDS;
                xr_cp16(dst + lane * 4, bp);
                if (lane + 32 < CHUNKS) xr_cp16(dst + (lane + 32) * 4, bp + 32 * 4);
                bp += slice_stride;
                xr_cp_commit();
                xr_cp_wait<1>();
            }
            else
            {
                xr_cp_wait<0>();
            }
            __syncwarp();
            const uint32_t* tile = stage + cur * GWORDS + tile_off;
            const float* ak = a + (ks << 4);
            xr_gemv_run<KA, ROWS>(tile, m0, ak, (size_t) p.in_pad, 0, acc);
            xr_gemv_run<KA, ROWS>(tile, m1, ak, (size_t) p.in_pad, 1, acc);
            xr_gemv_run<KA, ROWS>(tile, m2, ak, (size_t) p.in_pad, 2, acc);
            xr_gemv_run<KA, ROWS>(tile, m3, ak, (size_t) p.in_pad, 3, acc);
            __syncwarp();
            cur = nxt;
        }
    }
#endif

    const int c0 = (lane >> 3) * 16 + (lane & 7);
    #pragma unroll
    for (int q = 0; q < ROWS; ++q)
    {
        s_red[warp][q][c0] = acc[2 * q];
        s_red[warp][q][c0 + 8] = acc[2 * q + 1];
    }
    __syncthreads();
    if (threadIdx.x < ROWS * 64)
    {
        const int q = threadIdx.x >> 6;
        const int c = threadIdx.x & 63;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < XR_WARPS; ++w) s += s_red[w][q][c];
        p.acc[((size_t) split * XR_MAX_ROWS + row0 + q) * p.out_pad + group * 64 + c] = s;
    }
}

#if !XR_HIP
// ---------------------------------------------------------------------------------------------------
// Tensor-core GEMM tile for 1..16 rows (CUDA only; on HIP ExtRatesPlan::mma refuses). A warp serves one output tile (16 columns) over one k split.
// The weight operand is the raw (1024 + s) fp16 pair; xr_post_kernel applies K_INV and K_BIAS in fp32.

template <int KA>
__global__ __launch_bounds__(XR_THREADS, 1)
void xr_mma_kernel(XrParams p)
{
    constexpr int TWORDS = XR_TWORDS<KA>;
    constexpr int CHUNKS = TWORDS / 4;              // 9, 11, 13 chunks of 16 B
    __shared__ __align__(16) uint32_t s_stage[XR_WARPS][2 * TWORDS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int tn = blockIdx.x * XR_WARPS + warp;
    const int split = blockIdx.y;
    int ks0, ks1;
    xr_split_range(p, split, ks0, ks1);

    const size_t slice_stride = (size_t) p.tiles_n * TWORDS;
    const uint32_t* bp = p.trellis + (size_t) ks0 * slice_stride + (size_t) tn * TWORDS + lane * 4;
    uint32_t* stage = s_stage[warp];
    const uint32_t meta = xr_lane_meta<KA>(lane);
    const int g = lane >> 2;                        // output row g and g + 8, weight column g
    const int tid = lane & 3;                       // k rows 2 tid .. 2 tid + 1 (+ 8)
    const uint32_t* a_lo = (const uint32_t*) (p.xh16 + (size_t) g * p.in_pad) + tid;
    const uint32_t* a_hi = (const uint32_t*) (p.xh16 + (size_t) (g + 8) * p.in_pad) + tid;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f, c5 = 0.0f, c6 = 0.0f, c7 = 0.0f;

    if (ks0 < ks1)
    {
        if (lane < CHUNKS) xr_cp16(stage + lane * 4, bp);
        bp += slice_stride;
        xr_cp_commit();
        int cur = 0;
        for (int ks = ks0; ks < ks1; ++ks)
        {
            const int nxt = cur ^ 1;
            if (ks + 1 < ks1)
            {
                if (lane < CHUNKS) xr_cp16(stage + nxt * TWORDS + lane * 4, bp);
                bp += slice_stride;
                xr_cp_commit();
                xr_cp_wait<1>();
            }
            else
            {
                xr_cp_wait<0>();
            }
            __syncwarp();
            uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
            xr_extract8<KA>(stage + cur * TWORDS, meta, w0, w1, w2, w3, w4, w5, w6, w7);
            const int ko = ks << 3;                 // fp16 pairs per k slice
            const uint32_t a0 = a_lo[ko], a1 = a_hi[ko], a2 = a_lo[ko + 4], a3 = a_hi[ko + 4];
            xr_mma16816(a0, a1, a2, a3, xr_raw_h2(w0, w1), xr_raw_h2(w2, w3), c0, c1, c2, c3);
            xr_mma16816(a0, a1, a2, a3, xr_raw_h2(w4, w5), xr_raw_h2(w6, w7), c4, c5, c6, c7);
            __syncwarp();
            cur = nxt;
        }
    }

    float* o_lo = p.acc + ((size_t) split * XR_MAX_ROWS + g) * p.out_pad + tn * 16 + tid * 2;
    float* o_hi = o_lo + (size_t) 8 * p.out_pad;
    o_lo[0] = c0; o_lo[1] = c1; o_lo[8] = c4; o_lo[9] = c5;
    o_hi[0] = c2; o_hi[1] = c3; o_hi[8] = c6; o_hi[9] = c7;
}
#endif

// ---------------------------------------------------------------------------------------------------
// Epilogue: sum the k splits, apply the mul1 affine in fp32, then the optional output Hadamard, the
// optional svh and the output factors. One warp per (128 block, row).

__device__ __forceinline__ void xr_store(const XrParams& p, size_t i, float v)
{
    if (p.out_fmt == XR_FMT_F32)       ((float*) p.out)[i] = v;
    else if (p.out_fmt == XR_FMT_BF16) ((uint16_t*) p.out)[i] = xr_bf16_rn(v);
    else                               ((half*) p.out)[i] = __float2half_rn(v);
}

__global__ __launch_bounds__(32)
void xr_post_kernel(XrParams p)
{
    const int lane = threadIdx.x;
    const int chunk = blockIdx.x;
    const int row = blockIdx.y;
    const int nparts = p.in_pad >> 7;
    const float* sp = p.sa_part + (size_t) row * nparts;
    float sa = 0.0f;
    for (int i = lane; i < nparts; i += 32) sa += sp[i];
    sa = xr_warp_sum(sa);

    const int col = chunk * 128 + lane * 4;
    float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
    for (int s = 0; s < p.ksplit; ++s)
    {
        const float4 t = *((const float4*) (p.acc + ((size_t) s * XR_MAX_ROWS + row) * p.out_pad + col));
        v0 += t.x; v1 += t.y; v2 += t.z; v3 += t.w;
    }
    const float bias = p.kc * sa;
    v0 = fmaf(K_INV, v0, bias); v1 = fmaf(K_INV, v1, bias); v2 = fmaf(K_INV, v2, bias); v3 = fmaf(K_INV, v3, bias);
    if (p.has_out_had) xr_had128(v0, v1, v2, v3, lane);
    const float rs = p.row_scale[row];
    if (p.out_scale != 1.0f || p.out_scale2 != 1.0f || rs != 1.0f)
    {
        // Combine compensation and row_scale in FP64 (no FMUL.FTZ flush or intermediate overflow).
        const double cs = (double) p.out_scale * (double) p.out_scale2 * (double) rs;
        const double s0 = p.svh ? (double) __half2float(p.svh[col + 0]) : 1.0;
        const double s1 = p.svh ? (double) __half2float(p.svh[col + 1]) : 1.0;
        const double s2 = p.svh ? (double) __half2float(p.svh[col + 2]) : 1.0;
        const double s3 = p.svh ? (double) __half2float(p.svh[col + 3]) : 1.0;
        // Use xr_d2f_rn (cvt.rn.f32.f64 without .ftz; integer rounding on HIP) so FTZ builds keep FP32 subnormals.
        v0 = xr_d2f_rn((double) v0 * s0 * cs);
        v1 = xr_d2f_rn((double) v1 * s1 * cs);
        v2 = xr_d2f_rn((double) v2 * s2 * cs);
        v3 = xr_d2f_rn((double) v3 * s3 * cs);
    }
    else if (p.svh)                                 // null svh: unit output scale, never dereferenced
    {
        v0 *= __half2float(p.svh[col + 0]); v1 *= __half2float(p.svh[col + 1]);
        v2 *= __half2float(p.svh[col + 2]); v3 *= __half2float(p.svh[col + 3]);
    }

    const size_t o = (size_t) row * p.out_f + col;
    if (col + 0 < p.out_f) xr_store(p, o + 0, v0);
    if (col + 1 < p.out_f) xr_store(p, o + 1, v1);
    if (col + 2 < p.out_f) xr_store(p, o + 2, v2);
    if (col + 3 < p.out_f) xr_store(p, o + 3, v3);
}

// ---------------------------------------------------------------------------------------------------
// Reconstruct W_inner [in_pad, out_pad] (or transposed [out_pad, in_pad]) from the extended trellis tensor.
// One tile per warp. XR_FMT_F16: one rounding of the exact fp32 weight (equal to the upstream fp16
// decode). XR_FMT_BF16: round to nearest even. XR_FMT_U8_LUT: lut[s], one byte per weight.

__device__ __forceinline__ void xr_put(const XrParams& p, const uint32_t* s_lut, uint16_t* t, int kr, int nc, uint32_t w)
{
    const int slot = p.transposed ? nc * 16 + kr : kr * 16 + nc;
    const uint32_t s = xr_bsum(w, 0u);
    if (p.out_fmt == XR_FMT_U8_LUT)
    {
        ((uint8_t*) t)[slot] = (uint8_t) (s_lut[s >> 2] >> ((s & 3u) << 3));
    }
    else
    {
        const float f = fmaf(K_INV, (float) ((int) s - 510), K_RESID);
        t[slot] = p.out_fmt == XR_FMT_BF16 ? xr_bf16_rn(f) : __half_as_ushort(__float2half_rn(f));
    }
}

template <int KA>
__global__ __launch_bounds__(XR_THREADS, 1)
void xr_recon_kernel(XrParams p)
{
    constexpr int TWORDS = XR_TWORDS<KA>;
    __shared__ __align__(16) uint32_t s_packed[XR_WARPS][64];
    __shared__ __align__(16) uint16_t s_tile[XR_WARPS][256];
    __shared__ uint32_t s_lut[256];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (p.out_fmt == XR_FMT_U8_LUT) s_lut[threadIdx.x] = ((const uint32_t*) p.lut)[threadIdx.x];
    const size_t tile = (size_t) blockIdx.x * XR_WARPS + warp;
    const int tk = (int) (tile / (size_t) p.tiles_n);
    const int tn = (int) (tile % (size_t) p.tiles_n);
    if (lane < TWORDS / 4)
        ((uint4*) s_packed[warp])[lane] = ((const uint4*) (p.trellis + tile * TWORDS))[lane];
    __syncthreads();

    uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
    xr_extract8<KA>(s_packed[warp], xr_lane_meta<KA>(lane), w0, w1, w2, w3, w4, w5, w6, w7);
    const int kr = (lane & 3) * 2;
    const int nc = lane >> 2;
    uint16_t* t = s_tile[warp];
    xr_put(p, s_lut, t, kr + 0, nc, w0);     xr_put(p, s_lut, t, kr + 1, nc, w1);
    xr_put(p, s_lut, t, kr + 8, nc, w2);     xr_put(p, s_lut, t, kr + 9, nc, w3);
    xr_put(p, s_lut, t, kr + 0, nc + 8, w4); xr_put(p, s_lut, t, kr + 1, nc + 8, w5);
    xr_put(p, s_lut, t, kr + 8, nc + 8, w6); xr_put(p, s_lut, t, kr + 9, nc + 8, w7);
    __syncwarp();

    // A stored tile row is 16 elements: one 16 B vector (1 B elements) or two (2 B elements)
    const int esz = p.out_fmt == XR_FMT_U8_LUT ? 1 : 2;
    if (lane < 16 * esz)
    {
        const int r = esz == 2 ? lane >> 1 : lane;
        const size_t row = (size_t) (p.transposed ? tn : tk) * 16 + r;
        const size_t col = (size_t) (p.transposed ? tk : tn) * 16 + (esz == 2 ? (lane & 1) * 8 : 0);
        const size_t row_len = (size_t) (p.transposed ? p.in_pad : p.out_pad);
        *((uint4*) ((char*) p.out + (row * row_len + col) * esz)) = *((const uint4*) ((const char*) t + lane * 16));
    }
}

}  // namespace ext_rates
