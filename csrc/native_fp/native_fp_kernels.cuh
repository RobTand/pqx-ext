#pragma once

// SPDX-License-Identifier: MIT
// Zero-spill CUDA (sm_80..sm_121a) and HIP/ROCm (gfx1151, gfx1201 wave32) kernels for
// native 8-bit (fp8_e4m3 channel/128x128 block) linear ops.
// Compiled with -DPQX_NO_VENDOR, no --use_fast_math, no -fgpu-flush-denormals-to-zero.
// Zero inline asm, zero dynamic-indexed local arrays, <= 4 KB shared memory per block.

#include "pqx_compat.cuh"
#include "native_fp/native_fp_guards.h"

// Wave32 butterfly shuffle without inline asm.
__device__ __forceinline__ float nfp_shfl_xor(float v, int delta)
{
#if PQX_HIP
    return __shfl_xor(v, delta, 32);
#else
    return __shfl_xor_sync(0xFFFFFFFFu, v, delta);
#endif
}

__device__ __forceinline__ float nfp_shfl_bcast(float v, int src_lane)
{
#if PQX_HIP
    return __shfl(v, src_lane, 32);
#else
    return __shfl_sync(0xFFFFFFFFu, v, src_lane);
#endif
}

__device__ __forceinline__ float nfp_warp_sum(float v)
{
    v += nfp_shfl_xor(v, 16);
    v += nfp_shfl_xor(v, 8);
    v += nfp_shfl_xor(v, 4);
    v += nfp_shfl_xor(v, 2);
    v += nfp_shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float nfp_warp_max(float v)
{
    float t;
    t = nfp_shfl_xor(v, 16); v = t > v ? t : v;
    t = nfp_shfl_xor(v, 8);  v = t > v ? t : v;
    t = nfp_shfl_xor(v, 4);  v = t > v ? t : v;
    t = nfp_shfl_xor(v, 2);  v = t > v ? t : v;
    t = nfp_shfl_xor(v, 1);  v = t > v ? t : v;
    return v;
}

__device__ __forceinline__ float nfp_load_f16_or_bf16(const uint16_t* p, int64_t idx, int is_bf16)
{
    const uint16_t raw = p[idx];
    if (is_bf16) return nfp_bf16_to_f32(raw);
    __half h;
    __builtin_memcpy(&h, &raw, sizeof(h));
    return __half2float(h);
}

__device__ __forceinline__ uint16_t nfp_f32_to_f16_bits(float v)
{
    const __half h = __float2half_rn(v);
    uint16_t raw;
    __builtin_memcpy(&raw, &h, sizeof(raw));
    return raw;
}

__device__ __forceinline__ void nfp_store_elem(void* out, int64_t idx, float v, int dtype_code)
{
    if (dtype_code == kNfpDtypeFp16) {
        static_cast<uint16_t*>(out)[idx] = nfp_f32_to_f16_bits(v);
    } else if (dtype_code == kNfpDtypeBf16) {
        static_cast<uint16_t*>(out)[idx] = nfp_f32_to_bf16_rn(v);
    } else {
        static_cast<float*>(out)[idx] = v;
    }
}

// Single-rounded binary64 -> FP16 / BF16 / FP32 store (Boldo-Melquiond round-to-odd prevents double rounding).
__device__ __forceinline__ void nfp_store_elem_f64(void* out, int64_t idx, double v, int dtype_code)
{
    if (dtype_code == kNfpDtypeFp32) {
        static_cast<float*>(out)[idx] = static_cast<float>(v);
    } else if (dtype_code == kNfpDtypeBf16) {
        static_cast<uint16_t*>(out)[idx] = nfp_f64_to_bf16_rn(v);
    } else {
        static_cast<uint16_t*>(out)[idx] = nfp_f32_to_f16_bits(nfp_f64_to_f32_rto(v));
    }
}

__device__ __forceinline__ float nfp_load_bias(const void* bias, int64_t idx, int bias_dtype)
{
    if (!bias) return 0.0f;
    if (bias_dtype == kNfpDtypeFp32) return static_cast<const float*>(bias)[idx];
    return nfp_load_f16_or_bf16(static_cast<const uint16_t*>(bias), idx, bias_dtype == kNfpDtypeBf16 ? 1 : 0);
}

// ============================================================================
// 1. Dequantization Kernels (exact 0-bit-delta binary64 parity + N-strip support)
// ============================================================================

struct NfpDequantParams {
    const void*  w;
    const void*  s;
    void*        out;            // [n_rows, k] in out_dtype
    int64_t      n_total;
    int64_t      k;
    int64_t      n_offset;       // starting row in [0, n_total)
    int64_t      n_rows;         // rows to write into out
    int64_t      scale_k_stride; // K/16, K/32, or ceil(K/128); or src_is_bf16 for passthrough cast
    int          out_dtype;      // 0=fp16, 1=bf16, 2=fp32
};

// Per-channel FP8 E4M3fn dequant (supports arbitrary N, K >= 1, unaligned slices, single-rounded binary64).
__global__ void nfp_dequant_fp8_ch(NfpDequantParams p)
{
    const int64_t c0 = (static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x) << 2;
    const int64_t local_r = static_cast<int64_t>(blockIdx.x);
    if (local_r >= p.n_rows || c0 >= p.k) return;
    const int64_t r = p.n_offset + local_r;
    const double sc = static_cast<double>(static_cast<const float*>(p.s)[r]);
    const uint8_t* w_row = static_cast<const uint8_t*>(p.w) + r * p.k;
    const int64_t out_base = local_r * p.k + c0;

    if (c0 + 4 <= p.k && ((reinterpret_cast<uintptr_t>(w_row + c0) & 3u) == 0u)) {
        const uint32_t pack = *reinterpret_cast<const uint32_t*>(w_row + c0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = static_cast<uint8_t>((pack >> (i * 8)) & 0xFFu);
            nfp_store_elem_f64(p.out, out_base + i, static_cast<double>(nfp_e4m3fn_to_f32(b)) * sc, p.out_dtype);
        }
    } else {
        for (int i = 0; i < 4 && (c0 + i) < p.k; ++i) {
            nfp_store_elem_f64(p.out, out_base + i, static_cast<double>(nfp_e4m3fn_to_f32(w_row[c0 + i])) * sc, p.out_dtype);
        }
    }
}

// 128x128 block FP8 E4M3fn dequant (supports arbitrary N, K >= 1; weight_scale_inv is multiplier).
__global__ void nfp_dequant_fp8_blk(NfpDequantParams p)
{
    const int64_t c0 = (static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x) << 2;
    const int64_t local_r = static_cast<int64_t>(blockIdx.x);
    if (local_r >= p.n_rows || c0 >= p.k) return;
    const int64_t r = p.n_offset + local_r;
    // c0 is a multiple of 4, which divides 128, so all 4 elements share block (r>>7, c0>>7).
    const double sc = static_cast<double>(static_cast<const float*>(p.s)[(r >> 7) * p.scale_k_stride + (c0 >> 7)]);
    const uint8_t* w_row = static_cast<const uint8_t*>(p.w) + r * p.k;
    const int64_t out_base = local_r * p.k + c0;

    if (c0 + 4 <= p.k && ((reinterpret_cast<uintptr_t>(w_row + c0) & 3u) == 0u)) {
        const uint32_t pack = *reinterpret_cast<const uint32_t*>(w_row + c0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint8_t b = static_cast<uint8_t>((pack >> (i * 8)) & 0xFFu);
            nfp_store_elem_f64(p.out, out_base + i, static_cast<double>(nfp_e4m3fn_to_f32(b)) * sc, p.out_dtype);
        }
    } else {
        for (int i = 0; i < 4 && (c0 + i) < p.k; ++i) {
            nfp_store_elem_f64(p.out, out_base + i, static_cast<double>(nfp_e4m3fn_to_f32(w_row[c0 + i])) * sc, p.out_dtype);
        }
    }
}

// Exact FP32 cast of 16-bit rows: weights and activations of a passthrough expert whose two dtypes differ.
// p.scale_k_stride holds src_is_bf16 (1=bf16, 0=fp16).
__global__ void nfp_cast_h16_strip(NfpDequantParams p)
{
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t local_r = static_cast<int64_t>(blockIdx.x);
    if (local_r >= p.n_rows || col >= p.k) return;
    const int64_t r = p.n_offset + local_r;
    const uint16_t* w_row = static_cast<const uint16_t*>(p.w) + r * p.k;
    const float v = nfp_load_f16_or_bf16(w_row, col, static_cast<int>(p.scale_k_stride));
    nfp_store_elem(p.out, local_r * p.k + col, v, p.out_dtype);
}

// ============================================================================
// 2. Zero-Spill Fused Decode GEMV Kernels (M = 1 and M = 2..8, W8A16)
//    4 warps (128 threads) per block, 1 warp per output row, 0 B shared memory.
//    Exponent-safe: y = sum ((w * hi) * x) * lo with scale = hi * lo (nfp_split_scale).
// ============================================================================

struct NfpGemvParams {
    const void*  x;              // [M, K], fp16 or bf16
    const void*  w;              // [N, K]
    const void*  s;              // scale tensor
    const void*  bias;           // optional [N]
    void*        out;            // [M, N], same dtype as x
    float*       partials;       // [ksplit, M, N] when ksplit > 1
    int64_t      m;
    int64_t      n;
    int64_t      k;
    int64_t      scale_k_stride; // K/16, K/32, or ceil(K/128)
    int          ksplit;
    int          x_is_bf16;
    int          bias_dtype;     // 0=fp16, 1=bf16, 2=fp32
};

// Dot product of 4 FP8 E4M3fn bytes scaled by `sc` (the hi part of nfp_split_scale) in u32 `w` against 4 activations at `x_row + k_pos`.
__device__ __forceinline__ float nfp_dot4_fp8_scaled(uint32_t w, float sc, const uint16_t* x_row, int64_t k_pos, int is_bf16)
{
    const uint2 xv = *reinterpret_cast<const uint2*>(x_row + k_pos);
    const float w0 = nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >>  0) & 0xFFu)) * sc;
    const float w1 = nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >>  8) & 0xFFu)) * sc;
    const float w2 = nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu)) * sc;
    const float w3 = nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu)) * sc;
    if (is_bf16) {
        return w0 * nfp_bf16_to_f32(static_cast<uint16_t>(xv.x & 0xFFFFu))
             + w1 * nfp_bf16_to_f32(static_cast<uint16_t>(xv.x >> 16))
             + w2 * nfp_bf16_to_f32(static_cast<uint16_t>(xv.y & 0xFFFFu))
             + w3 * nfp_bf16_to_f32(static_cast<uint16_t>(xv.y >> 16));
    }
    __half2 h0, h1;
    __builtin_memcpy(&h0, &xv.x, 4); __builtin_memcpy(&h1, &xv.y, 4);
    const float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
    return w0 * f0.x + w1 * f0.y + w2 * f1.x + w3 * f1.y;
}

__device__ __forceinline__ void nfp_gemv_epilogue_one(const NfpGemvParams& p, int64_t row, int64_t m_idx, float val, int lane)
{
    val = nfp_warp_sum(val);
    if (lane != 0) return;
    if (p.ksplit > 1) {
        p.partials[(static_cast<int64_t>(blockIdx.y) * p.m + m_idx) * p.n + row] = val;
    } else {
        val += nfp_load_bias(p.bias, row, p.bias_dtype);
        nfp_store_elem(p.out, m_idx * p.n + row, val, p.x_is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp16);
    }
}

// Compute K range [k_beg, k_end) for split `blockIdx.y`, aligned to `align_k`.
__device__ __forceinline__ void nfp_split_range(int64_t k, int ksplit, int split_id, int64_t align_k, int64_t& k_beg, int64_t& k_end)
{
    if (ksplit <= 1) {
        k_beg = 0;
        k_end = k;
        return;
    }
    const int64_t chunks = nfp_cdiv64(k, align_k);
    const int64_t per = nfp_cdiv64(chunks, ksplit);
    k_beg = nfp_imin64(static_cast<int64_t>(split_id) * per * align_k, k);
    k_end = nfp_imin64(static_cast<int64_t>(split_id + 1) * per * align_k, k);
}

template <int FMT, bool MULTI_ROW>
__device__ __forceinline__ void nfp_gemv_8bit_impl(const NfpGemvParams& p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= p.n) return;

    int64_t k_beg = 0, k_end = p.k;
    nfp_split_range(p.k, p.ksplit, static_cast<int>(blockIdx.y), 32, k_beg, k_end);

    const uint8_t* w_row = static_cast<const uint8_t*>(p.w) + row * p.k;
    const uint16_t* x_base = static_cast<const uint16_t*>(p.x);
    float sc = 1.0f, lo = 1.0f;
    if (FMT == kNfpFmtFp8Channel) nfp_split_scale(static_cast<const float*>(p.s)[row], sc, lo);
    const float* blk_s_row = (FMT == kNfpFmtFp8Block) ? (static_cast<const float*>(p.s) + (row >> 7) * p.scale_k_stride) : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;

    const int64_t k_vec_end = k_end & ~7LL;
    const bool vec_aligned = ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
                          && ((reinterpret_cast<uintptr_t>(x_base) & 7u) == 0u)
                          && ((p.k & 7LL) == 0LL);

    if (vec_aligned) {
        for (int64_t k = k_beg + (static_cast<int64_t>(lane) << 3); k < k_vec_end; k += 256) {
            const uint2 wp = *reinterpret_cast<const uint2*>(w_row + k);
            if (FMT == kNfpFmtFp8Block) nfp_split_scale(blk_s_row[k >> 7], sc, lo);
            a0 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 0 * p.k, k, p.x_is_bf16)
                 + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 0 * p.k, k + 4, p.x_is_bf16)) * lo;
            if (MULTI_ROW) {
                if (p.m > 1) a1 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 1 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 1 * p.k, k + 4, p.x_is_bf16)) * lo;
                if (p.m > 2) a2 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 2 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 2 * p.k, k + 4, p.x_is_bf16)) * lo;
                if (p.m > 3) a3 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 3 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 3 * p.k, k + 4, p.x_is_bf16)) * lo;
                if (p.m > 4) a4 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 4 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 4 * p.k, k + 4, p.x_is_bf16)) * lo;
                if (p.m > 5) a5 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 5 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 5 * p.k, k + 4, p.x_is_bf16)) * lo;
                if (p.m > 6) a6 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 6 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 6 * p.k, k + 4, p.x_is_bf16)) * lo;
                if (p.m > 7) a7 += (nfp_dot4_fp8_scaled(wp.x, sc, x_base + 7 * p.k, k, p.x_is_bf16) + nfp_dot4_fp8_scaled(wp.y, sc, x_base + 7 * p.k, k + 4, p.x_is_bf16)) * lo;
            }
        }
    } else {
        for (int64_t k = k_beg + lane; k < k_end; k += 32) {
            if (FMT == kNfpFmtFp8Block) nfp_split_scale(blk_s_row[k >> 7], sc, lo);
            const float wv = nfp_e4m3fn_to_f32(w_row[k]) * sc;
            a0 += (wv * nfp_load_f16_or_bf16(x_base + 0 * p.k, k, p.x_is_bf16)) * lo;
            if (MULTI_ROW) {
                if (p.m > 1) a1 += (wv * nfp_load_f16_or_bf16(x_base + 1 * p.k, k, p.x_is_bf16)) * lo;
                if (p.m > 2) a2 += (wv * nfp_load_f16_or_bf16(x_base + 2 * p.k, k, p.x_is_bf16)) * lo;
                if (p.m > 3) a3 += (wv * nfp_load_f16_or_bf16(x_base + 3 * p.k, k, p.x_is_bf16)) * lo;
                if (p.m > 4) a4 += (wv * nfp_load_f16_or_bf16(x_base + 4 * p.k, k, p.x_is_bf16)) * lo;
                if (p.m > 5) a5 += (wv * nfp_load_f16_or_bf16(x_base + 5 * p.k, k, p.x_is_bf16)) * lo;
                if (p.m > 6) a6 += (wv * nfp_load_f16_or_bf16(x_base + 6 * p.k, k, p.x_is_bf16)) * lo;
                if (p.m > 7) a7 += (wv * nfp_load_f16_or_bf16(x_base + 7 * p.k, k, p.x_is_bf16)) * lo;
            }
        }
    }

    nfp_gemv_epilogue_one(p, row, 0, a0, lane);
    if (MULTI_ROW) {
        if (p.m > 1) nfp_gemv_epilogue_one(p, row, 1, a1, lane);
        if (p.m > 2) nfp_gemv_epilogue_one(p, row, 2, a2, lane);
        if (p.m > 3) nfp_gemv_epilogue_one(p, row, 3, a3, lane);
        if (p.m > 4) nfp_gemv_epilogue_one(p, row, 4, a4, lane);
        if (p.m > 5) nfp_gemv_epilogue_one(p, row, 5, a5, lane);
        if (p.m > 6) nfp_gemv_epilogue_one(p, row, 6, a6, lane);
        if (p.m > 7) nfp_gemv_epilogue_one(p, row, 7, a7, lane);
    }
}

// Non-template __global__ entrypoints (required by audit_repo.py hipify launch rule & kernel roster).
__global__ void nfp_gemv_fp8_ch_r1(NfpGemvParams p)  { nfp_gemv_8bit_impl<kNfpFmtFp8Channel, false>(p); }
__global__ void nfp_gemv_fp8_ch_r8(NfpGemvParams p)  { nfp_gemv_8bit_impl<kNfpFmtFp8Channel, true>(p); }
__global__ void nfp_gemv_fp8_blk_r1(NfpGemvParams p) { nfp_gemv_8bit_impl<kNfpFmtFp8Block, false>(p); }
__global__ void nfp_gemv_fp8_blk_r8(NfpGemvParams p) { nfp_gemv_8bit_impl<kNfpFmtFp8Block, true>(p); }

// Deterministic ordered split-K reduction (sums splits 0..ksplit-1 in exact order + bias + cast).
__global__ void nfp_splitk_reduce(NfpGemvParams p)
{
    const int64_t row = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t m_idx = static_cast<int64_t>(blockIdx.y);
    if (row >= p.n || m_idx >= p.m) return;
    float sum = 0.0f;
    const int64_t stride = p.m * p.n;
    const int64_t off = m_idx * p.n + row;
    for (int s = 0; s < p.ksplit; ++s) {
        sum += p.partials[static_cast<int64_t>(s) * stride + off];
    }
    sum += nfp_load_bias(p.bias, row, p.bias_dtype);
    nfp_store_elem(p.out, off, sum, p.x_is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp16);
}

// ============================================================================
// 3. Prefill Epilogue & Dynamic Activation Quantization Kernels (HW FP8)
// ============================================================================

struct NfpEpilogueParams {
    const float* c32;        // [M, n_strip] FP32 GEMM output (or nullptr for in-place bias)
    const float* scale_a;    // optional [M] rowwise act scale (for FP8 SCALAR_32F postscale)
    const float* scale_b;    // optional [N] colwise weight scale (for FP8 SCALAR_32F postscale)
    const void*  bias;       // optional [N]
    void*        out;        // [M, n_total] FP16 or BF16
    int64_t      m;
    int64_t      n_total;
    int64_t      n_offset;
    int64_t      n_strip;
    int          out_is_bf16;
    int          bias_dtype;
};

__global__ void nfp_bias_cast_epilogue(NfpEpilogueParams p)
{
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= p.m || col >= p.n_strip) return;
    const int64_t global_col = p.n_offset + col;
    float v = p.c32[row * p.n_strip + col];
    if (p.scale_a) v = static_cast<float>(static_cast<double>(v) * p.scale_a[row] * p.scale_b[global_col]);  // no FP32 overflow between the scales
    v += nfp_load_bias(p.bias, global_col, p.bias_dtype);
    nfp_store_elem(p.out, row * p.n_total + global_col, v, p.out_is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp16);
}

struct NfpActQuantParams {
    const void*  x;           // [M, K], fp16 or bf16
    void*        q_out;       // [M, K] FP8
    void*        scale_out;   // [M] FP32
    int64_t      m;
    int64_t      k;
    int          x_is_bf16;
};

// Dynamic per-row FP8 E4M3fn activation quantization (1 warp per row, 4 warps/block, 0 B smem, 0 barriers).
// Uses direct division (v / sc) instead of reciprocal multiply to avoid 0 * Inf = NaN on tiny BF16 rows.
__global__ void nfp_quant_act_fp8_rowwise(NfpActQuantParams p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (row >= p.m) return;
    const uint16_t* x_row = static_cast<const uint16_t*>(p.x) + row * p.k;
    float local_max = 0.0f;
    for (int64_t c = lane; c < p.k; c += 32) {
        const float v = fabsf(nfp_load_f16_or_bf16(x_row, c, p.x_is_bf16));
        if (v > local_max) local_max = v;
    }
    const float m_all = nfp_warp_max(local_max);
    float sc = 1.0f;
    if (lane == 0) {
        if (m_all > 0.0f && isfinite(m_all)) {
            sc = m_all / 448.0f;
            if (!(sc > 0.0f)) sc = nfp_bits_to_f32(0x00000001u); // smallest positive FP32 subnormal (2^-149)
        } else if (m_all > 0.0f) {
            sc = nfp_bits_to_f32(0x7FC00000u); // Inf row: the encoder saturates Inf to 448, so a NaN scale makes each code of the row NaN
        }
        static_cast<float*>(p.scale_out)[row] = sc;
    }
    sc = nfp_shfl_bcast(sc, 0);
    uint8_t* q_row = static_cast<uint8_t*>(p.q_out) + row * p.k;
    for (int64_t c = lane; c < p.k; c += 32) {
        const float v = nfp_load_f16_or_bf16(x_row, c, p.x_is_bf16) / sc;
        q_row[c] = nfp_f32_to_e4m3fn_rn(v);
    }
}
