#pragma once

// SPDX-License-Identifier: MIT
// Zero-spill fused MoE kernels for pqx_ext._native_fp supporting homogeneous and
// heterogeneous per-expert codec tables (nvfp4, mxfp4, fp8_e4m3 channel/block, mxfp8_e4m3, bf16, fp16)
// and hybrid UTQ1+NativeFP composition via g2l (-1 skips remote/other-codec experts) + accumulate flag.

#include "native_fp/native_fp_kernels.cuh"

struct alignas(16) NativeFpExpertEntry {
    const void*  weight;         // [out_dim, in_packed]
    const void*  scale;          // scale tensor (nullptr for bf16/fp16)
    const float* global_scale;   // [1] fp32 for nvfp4 (nullptr otherwise)
    int64_t      scale_k_stride; // K/16, K/32, ceil(K/128), or 0
    int32_t      fmt;            // NativeFpFmt (1..7)
    int32_t      out_dim;        // 2*I (or I for relu2) for gate_up; H for down
    int32_t      in_dim;         // H for gate_up; I for down
    int32_t      _pad;
    uint64_t     _pad64[2];      // pad to 64 B cacheline
};
static_assert(sizeof(NativeFpExpertEntry) == 64, "64 bytes per expert role entry");

struct NfpMoeParams {
    const NativeFpExpertEntry* entries; // [2 * E_local]: [2*e+0] = gate_up, [2*e+1] = down
    const int32_t* g2l;                 // optional [e_global] (-1 = skip)
    const void*    x;                   // [M, H] fp16 or bf16
    const void*    ids;                 // [M, topk] i32 or i64
    const void*    weights;             // [M, topk] fp32, fp16, or bf16
    float*         inter;               // [M * topk, I] FP32 intermediate (zero FP16 underflow/overflow)
    float*         down_out;            // [M * topk, H] FP32 expert down projection
    void*          out;                 // [M, H] fp16 or bf16
    int64_t        m;
    int64_t        h;
    int64_t        i_dim;
    int64_t        e_local;
    int64_t        e_global;
    int            topk;
    int            x_is_bf16;
    int            ids_is_i64;
    int            w_dtype;             // 0=fp16, 1=bf16, 2=fp32
    int            act_kind;            // NativeFpAct (0..3)
    int            accumulate;          // 0=overwrite out, 1=add into existing out
    float          limit;               // optional clamp limit (0 = unclamped)
};

// Full-width 64-bit expert ID read & bounds check BEFORE narrowing (prevents 2^32 -> 0 wrap).
__device__ __forceinline__ int64_t nfp_read_expert_id64(const void* ids, int64_t slot, int ids_is_i64)
{
    if (ids_is_i64) return static_cast<const int64_t*>(ids)[slot];
    return static_cast<int64_t>(static_cast<const int32_t*>(ids)[slot]);
}

__device__ __forceinline__ int32_t nfp_map_local_expert(int64_t raw_e, const int32_t* g2l, int64_t e_global, int64_t e_local)
{
    if (raw_e < 0) return -1;
    if (g2l) {
        if (raw_e >= e_global) return -1;
        const int32_t le = g2l[raw_e];
        return (le >= 0 && static_cast<int64_t>(le) < e_local) ? le : -1;
    }
    return (raw_e < e_local) ? static_cast<int32_t>(raw_e) : -1;
}

__device__ __forceinline__ float nfp_read_route_weight(const void* weights, int64_t slot, int w_dtype)
{
    if (w_dtype == kNfpDtypeFp32) return static_cast<const float*>(weights)[slot];
    return nfp_load_f16_or_bf16(static_cast<const uint16_t*>(weights), slot, w_dtype == kNfpDtypeBf16 ? 1 : 0);
}

__device__ __forceinline__ float nfp_apply_act(float g, float u, int act_kind, float limit)
{
    if (act_kind == kNfpActRelu2) {
        if (isnan(g)) return g;
        const float r = g > 0.0f ? g : 0.0f;
        return r * r;
    }
    if (act_kind == kNfpActGelu) {
        const float inner = 0.7978845608028654f * (g + 0.044715f * g * g * g);
        return 0.5f * g * (1.0f + tanhf(inner)) * u;
    }
    if (act_kind == kNfpActSwigluOai) {
        float cg = g;
        float cu = u;
        if (limit > 0.0f) {
            if (!isnan(cg) && cg > limit) cg = limit;
            if (!isnan(cu) && cu > limit) cu = limit;
            if (!isnan(cu) && cu < -limit) cu = -limit;
        }
        return (cg / (1.0f + expf(-1.702f * cg))) * (cu + 1.0f);
    }
    // Default: kNfpActSilu (upper-only gate clamp + symmetric up clamp when limit > 0, matching pqx_moe_swiglu_clamp)
    if (limit > 0.0f) {
        if (!isnan(g) && g > limit) g = limit;
        if (!isnan(u) && u > limit) u = limit;
        if (!isnan(u) && u < -limit) u = -limit;
    }
    return (g / (1.0f + expf(-g))) * u;
}

// Exponent-safe scaled dots against FP32 activation vector (for MoE decode down projection).
__device__ __forceinline__ float nfp_dot8_e2m1_scaled_f32(uint32_t w, float sc, const float* x_row, int64_t k_pos)
{
    return (nfp_e2m1_to_f32((w >>  0) & 0xFu) * sc) * x_row[k_pos + 0]
         + (nfp_e2m1_to_f32((w >>  4) & 0xFu) * sc) * x_row[k_pos + 1]
         + (nfp_e2m1_to_f32((w >>  8) & 0xFu) * sc) * x_row[k_pos + 2]
         + (nfp_e2m1_to_f32((w >> 12) & 0xFu) * sc) * x_row[k_pos + 3]
         + (nfp_e2m1_to_f32((w >> 16) & 0xFu) * sc) * x_row[k_pos + 4]
         + (nfp_e2m1_to_f32((w >> 20) & 0xFu) * sc) * x_row[k_pos + 5]
         + (nfp_e2m1_to_f32((w >> 24) & 0xFu) * sc) * x_row[k_pos + 6]
         + (nfp_e2m1_to_f32((w >> 28) & 0xFu) * sc) * x_row[k_pos + 7];
}

__device__ __forceinline__ float nfp_dot4_fp8_scaled_f32(uint32_t w, float sc, const float* x_row, int64_t k_pos)
{
    return (nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >>  0) & 0xFFu)) * sc) * x_row[k_pos + 0]
         + (nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >>  8) & 0xFFu)) * sc) * x_row[k_pos + 1]
         + (nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >> 16) & 0xFFu)) * sc) * x_row[k_pos + 2]
         + (nfp_e4m3fn_to_f32(static_cast<uint8_t>((w >> 24) & 0xFFu)) * sc) * x_row[k_pos + 3];
}

// Compute a single warp-distributed dot product for row `row` of `ent` against 16-bit `x_row` [0..K).
// Exponent-safe: scales weights BEFORE multiplying by activations.
__device__ __forceinline__ float nfp_moe_warp_dot_one(const NativeFpExpertEntry& ent, int64_t row,
                                                      const uint16_t* x_row, int64_t k_dim,
                                                      int x_is_bf16, int lane)
{
    float acc = 0.0f;
    if (ent.fmt == kNfpFmtNvfp4 || ent.fmt == kNfpFmtMxfp4) {
        const uint8_t* w_row = static_cast<const uint8_t*>(ent.weight) + row * (k_dim >> 1);
        const uint8_t* s_row = static_cast<const uint8_t*>(ent.scale) + row * ent.scale_k_stride;
        const float g_div = (ent.fmt == kNfpFmtNvfp4) ? ent.global_scale[0] : 1.0f;
        for (int64_t k = static_cast<int64_t>(lane) << 4; k < k_dim; k += 512) {
            const uint2 wp = *reinterpret_cast<const uint2*>(w_row + (k >> 1));
            const float sc = (ent.fmt == kNfpFmtNvfp4)
                ? (nfp_e4m3fn_to_f32(s_row[k >> 4]) / g_div)
                : nfp_ue8m0_to_f32(s_row[k >> 5]);
            acc += nfp_dot8_e2m1_scaled(wp.x, sc, x_row, k, x_is_bf16)
                 + nfp_dot8_e2m1_scaled(wp.y, sc, x_row, k + 8, x_is_bf16);
        }
    } else if (ent.fmt == kNfpFmtFp8Channel || ent.fmt == kNfpFmtFp8Block || ent.fmt == kNfpFmtMxfp8) {
        const uint8_t* w_row = static_cast<const uint8_t*>(ent.weight) + row * k_dim;
        const bool vec_ok = ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u)
                         && ((reinterpret_cast<uintptr_t>(x_row) & 7u) == 0u)
                         && ((k_dim & 7LL) == 0LL);
        const float ch_scale = (ent.fmt == kNfpFmtFp8Channel)
            ? static_cast<const float*>(ent.scale)[row] : 1.0f;
        const float* blk_s_row = (ent.fmt == kNfpFmtFp8Block)
            ? (static_cast<const float*>(ent.scale) + (row >> 7) * ent.scale_k_stride) : nullptr;
        const uint8_t* mx_s_row = (ent.fmt == kNfpFmtMxfp8)
            ? (static_cast<const uint8_t*>(ent.scale) + row * ent.scale_k_stride) : nullptr;
        if (vec_ok) {
            for (int64_t k = static_cast<int64_t>(lane) << 3; k < k_dim; k += 256) {
                const uint2 wp = *reinterpret_cast<const uint2*>(w_row + k);
                const float sc = (ent.fmt == kNfpFmtFp8Channel) ? ch_scale
                               : (ent.fmt == kNfpFmtFp8Block)   ? blk_s_row[k >> 7]
                               : nfp_ue8m0_to_f32(mx_s_row[k >> 5]);
                acc += nfp_dot4_fp8_scaled(wp.x, sc, x_row, k, x_is_bf16)
                     + nfp_dot4_fp8_scaled(wp.y, sc, x_row, k + 4, x_is_bf16);
            }
        } else {
            for (int64_t k = lane; k < k_dim; k += 32) {
                const float sc = (ent.fmt == kNfpFmtFp8Channel) ? ch_scale
                               : (ent.fmt == kNfpFmtFp8Block)   ? blk_s_row[k >> 7]
                               : nfp_ue8m0_to_f32(mx_s_row[k >> 5]);
                acc += (nfp_e4m3fn_to_f32(w_row[k]) * sc) * nfp_load_f16_or_bf16(x_row, k, x_is_bf16);
            }
        }
    } else {
        // Dense BF16 / FP16 passthrough expert
        const int w_bf16 = (ent.fmt == kNfpFmtBf16) ? 1 : 0;
        const uint16_t* w_row = static_cast<const uint16_t*>(ent.weight) + row * k_dim;
        for (int64_t k = lane; k < k_dim; k += 32) {
            acc += nfp_load_f16_or_bf16(w_row, k, w_bf16) * nfp_load_f16_or_bf16(x_row, k, x_is_bf16);
        }
    }
    return nfp_warp_sum(acc);
}

// Compute a single warp-distributed dot product for row `row` of `ent` against FP32 `x_row` [0..K).
__device__ __forceinline__ float nfp_moe_warp_dot_one_f32(const NativeFpExpertEntry& ent, int64_t row,
                                                          const float* x_row, int64_t k_dim, int lane)
{
    float acc = 0.0f;
    if (ent.fmt == kNfpFmtNvfp4 || ent.fmt == kNfpFmtMxfp4) {
        const uint8_t* w_row = static_cast<const uint8_t*>(ent.weight) + row * (k_dim >> 1);
        const uint8_t* s_row = static_cast<const uint8_t*>(ent.scale) + row * ent.scale_k_stride;
        const float g_div = (ent.fmt == kNfpFmtNvfp4) ? ent.global_scale[0] : 1.0f;
        for (int64_t k = static_cast<int64_t>(lane) << 4; k < k_dim; k += 512) {
            const uint2 wp = *reinterpret_cast<const uint2*>(w_row + (k >> 1));
            const float sc = (ent.fmt == kNfpFmtNvfp4)
                ? (nfp_e4m3fn_to_f32(s_row[k >> 4]) / g_div)
                : nfp_ue8m0_to_f32(s_row[k >> 5]);
            acc += nfp_dot8_e2m1_scaled_f32(wp.x, sc, x_row, k)
                 + nfp_dot8_e2m1_scaled_f32(wp.y, sc, x_row, k + 8);
        }
    } else if (ent.fmt == kNfpFmtFp8Channel || ent.fmt == kNfpFmtFp8Block || ent.fmt == kNfpFmtMxfp8) {
        const uint8_t* w_row = static_cast<const uint8_t*>(ent.weight) + row * k_dim;
        const bool vec_ok = ((reinterpret_cast<uintptr_t>(w_row) & 7u) == 0u) && ((k_dim & 7LL) == 0LL);
        const float ch_scale = (ent.fmt == kNfpFmtFp8Channel)
            ? static_cast<const float*>(ent.scale)[row] : 1.0f;
        const float* blk_s_row = (ent.fmt == kNfpFmtFp8Block)
            ? (static_cast<const float*>(ent.scale) + (row >> 7) * ent.scale_k_stride) : nullptr;
        const uint8_t* mx_s_row = (ent.fmt == kNfpFmtMxfp8)
            ? (static_cast<const uint8_t*>(ent.scale) + row * ent.scale_k_stride) : nullptr;
        if (vec_ok) {
            for (int64_t k = static_cast<int64_t>(lane) << 3; k < k_dim; k += 256) {
                const uint2 wp = *reinterpret_cast<const uint2*>(w_row + k);
                const float sc = (ent.fmt == kNfpFmtFp8Channel) ? ch_scale
                               : (ent.fmt == kNfpFmtFp8Block)   ? blk_s_row[k >> 7]
                               : nfp_ue8m0_to_f32(mx_s_row[k >> 5]);
                acc += nfp_dot4_fp8_scaled_f32(wp.x, sc, x_row, k)
                     + nfp_dot4_fp8_scaled_f32(wp.y, sc, x_row, k + 4);
            }
        } else {
            for (int64_t k = lane; k < k_dim; k += 32) {
                const float sc = (ent.fmt == kNfpFmtFp8Channel) ? ch_scale
                               : (ent.fmt == kNfpFmtFp8Block)   ? blk_s_row[k >> 7]
                               : nfp_ue8m0_to_f32(mx_s_row[k >> 5]);
                acc += (nfp_e4m3fn_to_f32(w_row[k]) * sc) * x_row[k];
            }
        }
    } else {
        // Dense BF16 / FP16 passthrough expert
        const int w_bf16 = (ent.fmt == kNfpFmtBf16) ? 1 : 0;
        const uint16_t* w_row = static_cast<const uint16_t*>(ent.weight) + row * k_dim;
        for (int64_t k = lane; k < k_dim; k += 32) {
            acc += nfp_load_f16_or_bf16(w_row, k, w_bf16) * x_row[k];
        }
    }
    return nfp_warp_sum(acc);
}

// Fused heterogeneous-codec gate+up GEMV + activation for MoE decode (stores FP32 inter).
// Grid: (ceil(I / 4), M * topk), Block: 128 (4 warps, 1 warp per intermediate col).
__global__ void nfp_moe_decode_gu(NfpMoeParams p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t i_col = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t slot = static_cast<int64_t>(blockIdx.y);
    if (i_col >= p.i_dim || slot >= p.m * p.topk) return;

    const int64_t raw_e = nfp_read_expert_id64(p.ids, slot, p.ids_is_i64);
    const int32_t local_e = nfp_map_local_expert(raw_e, p.g2l, p.e_global, p.e_local);
    if (local_e < 0) {
        if (lane == 0) p.inter[slot * p.i_dim + i_col] = 0.0f;
        return;
    }

    const int64_t tok = slot / p.topk;
    const uint16_t* x_row = static_cast<const uint16_t*>(p.x) + tok * p.h;
    const NativeFpExpertEntry ent = p.entries[static_cast<int64_t>(local_e) * 2 + 0];

    const float gate = nfp_moe_warp_dot_one(ent, i_col, x_row, p.h, p.x_is_bf16, lane);
    float up = 0.0f;
    if (p.act_kind != kNfpActRelu2) {
        up = nfp_moe_warp_dot_one(ent, i_col + p.i_dim, x_row, p.h, p.x_is_bf16, lane);
    }
    if (lane == 0) {
        p.inter[slot * p.i_dim + i_col] = nfp_apply_act(gate, up, p.act_kind, p.limit);
    }
}

// Fused heterogeneous-codec down GEMV for MoE decode (reads FP32 inter, stores FP32 down_out).
// Grid: (ceil(H / 4), M * topk), Block: 128.
__global__ void nfp_moe_decode_down(NfpMoeParams p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t h_col = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    const int64_t slot = static_cast<int64_t>(blockIdx.y);
    if (h_col >= p.h || slot >= p.m * p.topk) return;

    const int64_t raw_e = nfp_read_expert_id64(p.ids, slot, p.ids_is_i64);
    const int32_t local_e = nfp_map_local_expert(raw_e, p.g2l, p.e_global, p.e_local);
    if (local_e < 0) {
        if (lane == 0) p.down_out[slot * p.h + h_col] = 0.0f;
        return;
    }

    const float* inter_row = p.inter + slot * p.i_dim;
    const NativeFpExpertEntry ent = p.entries[static_cast<int64_t>(local_e) * 2 + 1];
    const float y = nfp_moe_warp_dot_one_f32(ent, h_col, inter_row, p.i_dim, lane);
    if (lane == 0) {
        p.down_out[slot * p.h + h_col] = y;
    }
}

// Deterministic FP32 weighted scatter-reduce across topk slots (supports accumulate=1 for hybrid UTQ1+NativeFP).
// Grid: (M, ceil(H / 256)), Block: 256.
__global__ void nfp_moe_scatter_reduce(NfpMoeParams p)
{
    const int64_t h_col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t tok = static_cast<int64_t>(blockIdx.x);
    if (tok >= p.m || h_col >= p.h) return;

    float sum = p.accumulate ? nfp_load_f16_or_bf16(static_cast<const uint16_t*>(p.out), tok * p.h + h_col, p.x_is_bf16) : 0.0f;
    const float* dn = p.down_out;
    const int64_t slot_base = tok * p.topk;
    for (int s = 0; s < p.topk; ++s) {
        const int64_t slot = slot_base + s;
        const int64_t raw_e = nfp_read_expert_id64(p.ids, slot, p.ids_is_i64);
        const int32_t local_e = nfp_map_local_expert(raw_e, p.g2l, p.e_global, p.e_local);
        if (local_e >= 0) {
            const float rw = nfp_read_route_weight(p.weights, slot, p.w_dtype);
            const float dv = dn[slot * p.h + h_col];
            sum += rw * dv;
        }
    }
    nfp_store_elem(p.out, tok * p.h + h_col, sum, p.x_is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp16);
}

// Prefill routing & fused activation kernels
struct NfpMoeRouteParams {
    const int32_t* g2l;
    const void*    ids;
    const void*    x;            // [M, H]
    void*          x_sorted;     // [S, H]
    void*          down_sorted;  // [S, H] FP32
    void*          down_slots;   // [S, H] FP32 (unsorted by slot for scatter_reduce)
    int32_t*       counts;       // [E_local]
    int32_t*       offsets;      // [E_local + 1]
    int32_t*       sorted_slots; // [S]
    int64_t        m;
    int64_t        h;
    int64_t        e_local;
    int64_t        e_global;
    int            topk;
    int            ids_is_i64;
};

// Deterministic per-expert token count (1 warp per local expert, 4 warps/block, 0 B smem, 0 atomics, 0 barriers).
__global__ void nfp_moe_route_count(NfpMoeRouteParams p)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int64_t e = static_cast<int64_t>(blockIdx.x) * 4 + warp;
    if (e >= p.e_local) return;
    const int64_t total_slots = p.m * p.topk;
    int32_t v = 0;
    for (int64_t s = lane; s < total_slots; s += 32) {
        const int64_t raw_e = nfp_read_expert_id64(p.ids, s, p.ids_is_i64);
        if (nfp_map_local_expert(raw_e, p.g2l, p.e_global, p.e_local) == static_cast<int32_t>(e)) {
            ++v;
        }
    }
    // Warp sum in int32 via float-free shuffle
#if PQX_HIP
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
#else
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
#endif
    if (lane == 0) p.counts[e] = v;
}

// Deterministic per-expert slot list scatter + prefix sum (1 block per expert, thread 0 computes offset & writes sorted_slots).
__global__ void nfp_moe_route_scatter(NfpMoeRouteParams p)
{
    const int64_t e = static_cast<int64_t>(blockIdx.x);
    if (e >= p.e_local) return;
    if (threadIdx.x != 0) return;
    int32_t off = 0;
    for (int64_t j = 0; j < e; ++j) off += p.counts[j];
    p.offsets[e] = off;
    if (e == p.e_local - 1) p.offsets[p.e_local] = off + p.counts[e];
    const int64_t total_slots = p.m * p.topk;
    int32_t pos = off;
    for (int64_t s = 0; s < total_slots; ++s) {
        const int64_t raw_e = nfp_read_expert_id64(p.ids, s, p.ids_is_i64);
        if (nfp_map_local_expert(raw_e, p.g2l, p.e_global, p.e_local) == static_cast<int32_t>(e)) {
            p.sorted_slots[pos++] = static_cast<int32_t>(s);
        }
    }
}

// Gather x[slot / topk, :] -> x_sorted[pos, :] (is_unsort=0, elem_bytes=2)
// or unsort FP32 down_sorted[pos, :] -> down_slots[slot, :] (is_unsort=1, elem_bytes=4).
struct NfpMoeGatherParams {
    const int32_t* sorted_slots;
    const void*    src;
    void*          dst;
    int64_t        n_active;
    int64_t        h;
    int            topk;
    int            is_unsort;
    int            elem_bytes; // 2 or 4
};

__global__ void nfp_moe_gather_rows(NfpMoeGatherParams p)
{
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t pos = static_cast<int64_t>(blockIdx.x);
    if (pos >= p.n_active || col >= p.h) return;
    const int64_t slot = static_cast<int64_t>(p.sorted_slots[pos]);
    if (p.elem_bytes == 4) {
        const uint32_t* s = static_cast<const uint32_t*>(p.src);
        uint32_t* d = static_cast<uint32_t*>(p.dst);
        if (!p.is_unsort) {
            const int64_t tok = slot / p.topk;
            d[pos * p.h + col] = s[tok * p.h + col];
        } else {
            d[slot * p.h + col] = s[pos * p.h + col];
        }
    } else {
        const uint16_t* s = static_cast<const uint16_t*>(p.src);
        uint16_t* d = static_cast<uint16_t*>(p.dst);
        if (!p.is_unsort) {
            const int64_t tok = slot / p.topk;
            d[pos * p.h + col] = s[tok * p.h + col];
        } else {
            d[slot * p.h + col] = s[pos * p.h + col];
        }
    }
}

// Standalone fused gate+up activation for MoE prefill FP32 GEMM output.
struct NfpMoeActParams {
    const float* gu_out;  // [n_rows, 2*I] (or [n_rows, I] for relu2) FP32
    void*        act_out; // [n_rows, I] in act_dtype (BF16 for bf16 x, FP32 for fp16 x)
    int64_t      n_rows;
    int64_t      i_dim;
    int          act_dtype; // NativeFpDtype (0=fp16, 1=bf16, 2=fp32)
    int          act_kind;
    float        limit;
};

__global__ void nfp_moe_act_mul(NfpMoeActParams p)
{
    const int64_t col = static_cast<int64_t>(blockIdx.y) * blockDim.x + threadIdx.x;
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    if (row >= p.n_rows || col >= p.i_dim) return;
    const int64_t stride = (p.act_kind == kNfpActRelu2) ? p.i_dim : (p.i_dim * 2);
    const float g = p.gu_out[row * stride + col];
    const float u = (p.act_kind == kNfpActRelu2) ? 0.0f : p.gu_out[row * stride + p.i_dim + col];
    const float y = nfp_apply_act(g, u, p.act_kind, p.limit);
    nfp_store_elem(p.act_out, row * p.i_dim + col, y, p.act_dtype);
}
