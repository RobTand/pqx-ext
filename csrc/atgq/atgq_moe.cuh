#pragma once

// SPDX-License-Identifier: MIT
// Kernel D of pqx_ext._atgq: the routed experts of a layer with at least one ATGQ expert (Atgq1MoePlan, mode F32).
//   atgq_moe_route   block b: expert e = order[b]; every active slot (valid local id, nonzero weight) of e in slot order
//                    at sorted position off[b] + i, off[b] = the active slots of the experts before b. No atomics.
//   atgq_moe_gu      one block: one 128-column group of I, up to 4 sorted slots of one expert; gate and up per role
//                    codec, then the activation in FP32: silu with the pre-SiLU clamp (csrc/pqx_moe_bf16_swiglu.cuh),
//                    gelu_tanh, or relu2_no_mul. act [S, Ia] FP32 (zeros from I to Ia).
//   atgq_moe_down    the same over H, input act: y [S, H] FP32 per slot, unreduced.
//   atgq_moe_reduce  out[t] = cast(sum over slots k in order of w_k * y_k) in FP32; inactive slots add nothing.
// A role is ATGQ (q = RN32(in * su), atgq1_cubic codewords, y = RN32(acc * sv)) or legacy mul1/rtq1 on the 128-padded
// shape (weight (1774 (z - 510) - 476) / 2^18, exact in FP32; rotation in: q = had128(in * suh) per 128 inputs; out:
// y = had128(acc) * svh per 128 outputs). A warp takes 128 inputs at a time; lane l holds tiles l >> 3 and (l >> 3) + 4
// of the group, columns c = l & 7 and c + 8 of each.

#include "atgq/atgq_gemv.cuh"
#include "pqx_moe_bf16_swiglu.cuh"

constexpr int kAtgqMoeRows = 4;
constexpr int kAtgqMoeCols = 128;
enum AtgqAct : int { kAtgqActSilu = 0, kAtgqActGeluTanh = 1, kAtgqActRelu2 = 2 };

struct AtgqMoeEntry                 // 48 bytes per (expert, role): the device table of the plan
{
    const uint32_t* trellis;
    const uint16_t* su;
    const uint16_t* sv;
    int k2, codec, rot, kp, np, scale_bf16;   // codec 1 ATGQ, 0 legacy; rot bit 0: input had128, bit 1: output had128
};
static_assert(sizeof(AtgqMoeEntry) == 48, "48 bytes per (expert, role)");

struct AtgqMoeParams
{
    const AtgqMoeEntry* table;      // [E * R]
    const int32_t* order;           // [E] local experts in (cohort, expert) order
    const int64_t* g2l;             // [e_global]
    const void* x;                  // [M, H] F16 / BF16
    const void* ids;                // [M, topk] I32 / I64
    const void* weights;            // [M, topk] F16 / BF16 / F32
    void* out;                      // [M, H] x dtype
    int32_t* off;                   // [E + 1] sorted start of each expert (work)
    int32_t* sorted;                // [S] slot of each sorted position (work)
    float* act;                     // [S, ia] (work)
    float* y;                       // [S, h] (work)
    int64_t e_global;
    int m, h, i, ia, topk, e, r, x_bf16, ids_i64, w_fmt, act_kind;
    float limit;
};

// Normalized 128-point Hadamard (Sylvester order) across the warp: lane l holds elements 4l .. 4l + 3; the order and
// scale of the extended-rate rotation (csrc/ext_rates/ext_rates_dev.cuh xr_had128)
__device__ __forceinline__ void atgq_had128(float (&v)[4], int lane)
{
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    float h[4] = { s0 + s1, d0 + d1, s0 - s1, d0 - d1 };
    #pragma unroll
    for (int i = 1; i < 32; i <<= 1)
    {
        const float sign = (lane & i) ? -1.0f : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) h[j] = fmaf(h[j], sign, pqx_shfl_xor(h[j], i));
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) v[j] = h[j] * 0.088388347648f;
}

__device__ __forceinline__ float atgq_moe_weight(const AtgqMoeParams& p, int64_t s)
{
    if (p.w_fmt == 2) return static_cast<const float*>(p.weights)[s];
    return atgq_h2f(static_cast<const uint16_t*>(p.weights)[s], p.w_fmt);
}

// The local expert of slot s, or -1 (invalid, remote or zero weight): decided before any data read of the slot
__device__ __forceinline__ int atgq_moe_local(const AtgqMoeParams& p, int64_t s)
{
    const int64_t gid = p.ids_i64 ? static_cast<const int64_t*>(p.ids)[s] : static_cast<const int32_t*>(p.ids)[s];
    if (gid < 0 || gid >= p.e_global) return -1;
    const int64_t l = p.g2l[gid];
    return (l < 0 || l >= p.e || atgq_moe_weight(p, s) == 0.0f) ? -1 : static_cast<int>(l);
}

__global__ __launch_bounds__(kAtgqThreads)
void atgq_moe_route(AtgqMoeParams p)
{
    __shared__ int32_t rank[1024];                  // rank of each local expert in the sorted order (e <= 1024)
    __shared__ int32_t wsum[kAtgqWarps], wbase[kAtgqWarps];
    const int b = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < p.e; i += kAtgqThreads) rank[p.order[i]] = i;
    __syncthreads();
    const int64_t S = static_cast<int64_t>(p.m) * p.topk;
    int32_t before = 0, mine = 0;
    for (int64_t s = threadIdx.x; s < S; s += kAtgqThreads)
    {
        const int l = atgq_moe_local(p, s);
        before += l >= 0 && rank[l] < b;
        mine += l >= 0 && rank[l] == b;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { before += pqx_shfl_xor(before, o); mine += pqx_shfl_xor(mine, o); }
    if (lane == 0) { wsum[warp] = before; wbase[warp] = mine; }
    __syncthreads();
    int32_t base = 0, count = 0;
    for (int w = 0; w < kAtgqWarps; ++w) { base += wsum[w]; count += wbase[w]; }
    if (threadIdx.x == 0)
    {
        p.off[b] = base;
        if (b == p.e - 1) p.off[p.e] = base + count;
    }
    // stable placement: the slots of expert b in slot order, 256 slots per round (warp ballots, then warp prefixes)
    const int e = p.order[b];
    __syncthreads();
    int32_t pos = base;
    for (int64_t s0 = 0; s0 < S; s0 += kAtgqThreads)
    {
        const int64_t s = s0 + threadIdx.x;
        const bool hit = s < S && atgq_moe_local(p, s) == e;
        int32_t pre = hit, tot;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1)            // inclusive prefix within the warp (Hillis-Steele)
        {
            const int32_t v = pqx_shfl_up(pre, o);
            if (lane >= o) pre += v;
        }
        __syncthreads();
        if (lane == 31) wsum[warp] = pre;
        __syncthreads();
        int32_t wb = 0;
        tot = 0;
        for (int w = 0; w < kAtgqWarps; ++w) { wb += w < warp ? wsum[w] : 0; tot += wsum[w]; }
        if (hit) p.sorted[pos + wb + pre - 1] = static_cast<int32_t>(s);
        pos += tot;
    }
}

// The 128-input block kb of role entry E for the rows of the block, into q[r][0..127] (lane l: inputs 4l .. 4l + 3)
template <bool GU>
__device__ __forceinline__ void atgq_moe_stage(const AtgqMoeParams& p, const AtgqMoeEntry& E, const int32_t (&slot)[kAtgqMoeRows],
                                               int kb, int klog, int lane, float (&q)[kAtgqMoeRows][kAtgqMoeCols])
{
    #pragma unroll
    for (int r = 0; r < kAtgqMoeRows; ++r)
    {
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int k = 128 * kb + 4 * lane + j;
            float in = 0.0f;
            if (slot[r] >= 0 && k < klog)
                in = GU ? atgq_h2f(static_cast<const uint16_t*>(p.x)[static_cast<int64_t>(slot[r] / p.topk) * p.h + k], p.x_bf16)
                        : p.act[static_cast<int64_t>(slot[r]) * p.ia + k];
            v[j] = k < E.kp ? pqx_bf16_fmul(in, atgq_h2f(E.su[k], E.scale_bf16)) : 0.0f;
        }
        if (E.rot & 1) atgq_had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) q[r][4 * lane + j] = v[j];
    }
}

// acc[r][t][h]: tile t (lane >> 3, + 4), column half h (c, c + 8) of the group, over the k tiles of one 128 block
template <int K2, bool ATGQ>
__device__ __forceinline__ void atgq_moe_tiles(const AtgqMoeEntry& E, int tn0, int kb, int lane, const float (&q)[kAtgqMoeRows][kAtgqMoeCols],
                                               float (&acc)[kAtgqMoeRows][2][2])
{
    const int c = lane & 7, tiles_n = E.np / 16;
    #pragma unroll 1
    for (int kk = 0; kk < 8; ++kk)
    {
        const int kt = 8 * kb + kk;
        if (16 * kt >= E.kp) break;
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt)
        {
            const int tn = tn0 + (lane >> 3) + 4 * tt;
            if (tn >= tiles_n) continue;
            const uint32_t* tile = E.trellis + (static_cast<int64_t>(kt) * tiles_n + tn) * 4 * K2;
            #pragma unroll
            for (int i = 0; i < 4; ++i)
            {
                uint32_t w[8];
                pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, 4 * c + i), w, K2 >= 14 ? pqx_ring_lane_meta(K2, 4 * c + i, 3) : 0u);
                float f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if (ATGQ)
                    {
                        const __half2 h = atgq_cw2(w[2 * j], w[2 * j + 1]);
                        f[2 * j] = __low2float(h);
                        f[2 * j + 1] = __high2float(h);
                    }
                    else
                    {
                        f[2 * j] = static_cast<float>(1774 * static_cast<int>(pqx_bytesum_add(atgq_hash(w[2 * j]), 0u)) - 905216) * 0x1p-18f;
                        f[2 * j + 1] = static_cast<float>(1774 * static_cast<int>(pqx_bytesum_add(atgq_hash(w[2 * j + 1]), 0u)) - 905216) * 0x1p-18f;
                    }
                }
                #pragma unroll
                for (int r = 0; r < kAtgqMoeRows; ++r)
                {
                    const float* qk = q[r] + 16 * kk + 2 * i;
                    float a = acc[r][tt][0], b = acc[r][tt][1];
                    a = fmaf(f[0], qk[0], a); a = fmaf(f[1], qk[1], a); a = fmaf(f[2], qk[8], a); a = fmaf(f[3], qk[9], a);
                    b = fmaf(f[4], qk[0], b); b = fmaf(f[5], qk[1], b); b = fmaf(f[6], qk[8], b); b = fmaf(f[7], qk[9], b);
                    acc[r][tt][0] = a; acc[r][tt][1] = b;
                }
            }
        }
    }
}

struct AtgqMoeSmem
{
    float q[kAtgqWarps][kAtgqMoeRows][kAtgqMoeCols];
    float red[kAtgqWarps][kAtgqMoeRows][kAtgqMoeCols];
    float y[2][kAtgqMoeRows][kAtgqMoeCols];         // gate (or the only role), up
};

// The FP32 sums acc[r][tile][half] of one role over all K: the codec and rate are template arguments of the whole loop
template <int K2, bool ATGQ, bool GU>
__device__ __forceinline__ void atgq_moe_accumulate(const AtgqMoeParams& p, const AtgqMoeEntry& E, const int32_t (&slot)[kAtgqMoeRows],
                                                    int g, int klog, AtgqMoeSmem& sm, float (&acc)[kAtgqMoeRows][2][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int kb = warp; 128 * kb < E.kp; kb += kAtgqWarps)
    {
        atgq_moe_stage<GU>(p, E, slot, kb, klog, lane, sm.q[warp]);
        pqx_syncwarp();
        atgq_moe_tiles<K2, ATGQ>(E, 8 * g, kb, lane, sm.q[warp], acc);
        pqx_syncwarp();
    }
}

// y[r][col] (col < 128 of group g) of role entry E for the rows of the block: FP32 sum, output had128, then sv
template <bool GU>
__device__ __forceinline__ void atgq_moe_role(const AtgqMoeParams& p, const AtgqMoeEntry& E, const int32_t (&slot)[kAtgqMoeRows],
                                              int g, int klog, AtgqMoeSmem& sm, float (&y)[kAtgqMoeRows][kAtgqMoeCols])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[kAtgqMoeRows][2][2] = {};
    if (E.codec) { ATGQ_K2_SWITCH(E.k2, (atgq_moe_accumulate<K2, true, GU>(p, E, slot, g, klog, sm, acc))); }
    else { ATGQ_K2_SWITCH(E.k2, (atgq_moe_accumulate<K2, false, GU>(p, E, slot, g, klog, sm, acc))); }
    const int c = lane & 7, t = lane >> 3;
    #pragma unroll
    for (int r = 0; r < kAtgqMoeRows; ++r)
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt)
        {
            sm.red[warp][r][16 * (t + 4 * tt) + c] = acc[r][tt][0];
            sm.red[warp][r][16 * (t + 4 * tt) + c + 8] = acc[r][tt][1];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < kAtgqMoeRows * kAtgqMoeCols; i += kAtgqThreads)
    {
        const int r = i / kAtgqMoeCols, col = i % kAtgqMoeCols;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kAtgqWarps; ++w) s = pqx_bf16_fadd(s, sm.red[w][r][col]);
        y[r][col] = s;
    }
    __syncthreads();
    if (E.rot & 2)                                  // output had128 per row (warp r)
    {
        if (warp < kAtgqMoeRows)
        {
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = y[warp][4 * lane + j];
            atgq_had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[warp][4 * lane + j] = v[j];
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < kAtgqMoeRows * kAtgqMoeCols; i += kAtgqThreads)
    {
        const int r = i / kAtgqMoeCols, col = i % kAtgqMoeCols, n = kAtgqMoeCols * g + col;
        y[r][col] = n < E.np ? pqx_bf16_fmul(y[r][col], atgq_h2f(E.sv[n], E.scale_bf16)) : 0.0f;
    }
    __syncthreads();
}

// slot[r] for a runtime r through constant indices (a dynamic index would put the array in local memory)
__device__ __forceinline__ int32_t atgq_moe_slot(const int32_t (&slot)[kAtgqMoeRows], int r)
{
    int32_t v = slot[0];
    #pragma unroll
    for (int k = 1; k < kAtgqMoeRows; ++k) v = k == r ? slot[k] : v;
    return v;
}

// The expert and the 4 sorted slots of block chunk c (slot -1: none); false when c is past the work
__device__ __forceinline__ bool atgq_moe_chunk(const AtgqMoeParams& p, int c, int& e, int32_t (&slot)[kAtgqMoeRows])
{
    for (int b = 0; b < p.e; ++b)
    {
        const int beg = p.off[b], cnt = p.off[b + 1] - beg, n = (cnt + kAtgqMoeRows - 1) / kAtgqMoeRows;
        if (c < n)
        {
            e = p.order[b];
            #pragma unroll
            for (int r = 0; r < kAtgqMoeRows; ++r)
                slot[r] = kAtgqMoeRows * c + r < cnt ? p.sorted[beg + kAtgqMoeRows * c + r] : -1;
            return true;
        }
        c -= n;
    }
    return false;
}

__global__ __launch_bounds__(kAtgqThreads, 1)
void atgq_moe_gu(AtgqMoeParams p)
{
    __shared__ AtgqMoeSmem sm;
    int e;
    int32_t slot[kAtgqMoeRows];
    if (!atgq_moe_chunk(p, blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    atgq_moe_role<true>(p, p.table[e * p.r + 0], slot, g, p.h, sm, sm.y[0]);
    if (p.r == 3) atgq_moe_role<true>(p, p.table[e * p.r + 1], slot, g, p.h, sm, sm.y[1]);
    for (int i = threadIdx.x; i < kAtgqMoeRows * kAtgqMoeCols; i += kAtgqThreads)
    {
        const int r = i / kAtgqMoeCols, col = i % kAtgqMoeCols, n = kAtgqMoeCols * g + col;
        const int32_t sr = atgq_moe_slot(slot, r);
        if (sr < 0 || n >= p.ia) continue;
        const float gv = sm.y[0][r][col];
        float a = 0.0f;
        if (n < p.i)
        {
            if (p.act_kind == kAtgqActRelu2)
                a = gv > 0.0f ? pqx_bf16_fmul(gv, gv) : (gv != gv ? gv : 0.0f);
            else if (p.act_kind == kAtgqActGeluTanh)
            {
                const float t = tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv));
                a = 0.5f * gv * (1.0f + t) * sm.y[1][r][col];
            }
            else
                a = pqx_moe_swiglu_one(gv, sm.y[1][r][col], p.limit, 1.0f);
        }
        p.act[static_cast<int64_t>(sr) * p.ia + n] = a;
    }
}

__global__ __launch_bounds__(kAtgqThreads, 1)
void atgq_moe_down(AtgqMoeParams p)
{
    __shared__ AtgqMoeSmem sm;
    int e;
    int32_t slot[kAtgqMoeRows];
    if (!atgq_moe_chunk(p, blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    atgq_moe_role<false>(p, p.table[e * p.r + p.r - 1], slot, g, p.i, sm, sm.y[0]);
    for (int i = threadIdx.x; i < kAtgqMoeRows * kAtgqMoeCols; i += kAtgqThreads)
    {
        const int r = i / kAtgqMoeCols, col = i % kAtgqMoeCols, n = kAtgqMoeCols * g + col;
        const int32_t sr = atgq_moe_slot(slot, r);
        if (sr >= 0 && n < p.h) p.y[static_cast<int64_t>(sr) * p.h + n] = sm.y[0][r][col];
    }
}

__global__ __launch_bounds__(kAtgqThreads)
void atgq_moe_reduce(AtgqMoeParams p)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kAtgqThreads + threadIdx.x;
    if (i >= static_cast<int64_t>(p.m) * p.h) return;
    const int64_t t = i / p.h, n = i % p.h;
    float acc = 0.0f;
    for (int k = 0; k < p.topk; ++k)
    {
        const int64_t s = t * p.topk + k;
        if (atgq_moe_local(p, s) >= 0) acc = pqx_bf16_fadd(acc, pqx_bf16_fmul(atgq_moe_weight(p, s), p.y[s * p.h + n]));
    }
    static_cast<uint16_t*>(p.out)[i] = p.x_bf16 ? pqx_f32_to_bf16(acc) : pqx_f32_to_f16(acc);
}
