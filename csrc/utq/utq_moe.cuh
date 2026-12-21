#pragma once

// SPDX-License-Identifier: MIT
// Kernel D of pqx_ext._utq: the routed experts of a layer with at least one UTQ expert (Utq1MoePlan). Decode
// (M <= kUtqMGemv rows) runs mode F32 in chunks of 4 slots; prefill runs mode H16 (utq_moe_rowexp, utq_moe_gu_mma,
// utq_moe_down_mma) in chunks of 32 slots. Chunk grids have a static size (S / rows + min(S, E) for S = M * topk) and
// launch in parts of at most 65535 (chunk_base), so routes and graphs never change the launch sequence of a shape.
//   utq_moe_route   block b: expert e = order[b]; every active slot (valid local id, nonzero weight) of e in slot order
//                    at sorted position off[b] + i, off[b] = the active slots of the experts before b. No atomics.
//   utq_moe_gu      one block: one 128-column group of I, up to 4 sorted slots of one expert; gate and up per role
//                    codec, then the activation in FP32: silu with the pre-SiLU clamp (csrc/pqx_moe_bf16_swiglu.cuh),
//                    gelu_tanh, or relu2_no_mul. act [S, Ia] FP32 (zeros from I to Ia).
//   utq_moe_down    the same over H, input act: y [S, H] FP32 per slot, unreduced.
//   utq_moe_reduce  out[t] = cast(sum over slots k in order of w_k * y_k) in FP32; inactive slots add nothing.
// A layer whose roles are all UTQ runs the decode kernels as the GEMV's staged core over 64-column groups (p.staged,
// utq_moe_staged_*, 1, 2 or 4 rows by the chunk's slots); a layer with a legacy role keeps the 128-column decode below (its output had128 needs 128 columns).
// A role is UTQ (q = RN32(in * su), utq1_cubic codewords, y = RN32(acc * sv)) or legacy mul1/rtq1 on the 128-padded
// shape (weight (1774 (z - 510) - 476) / 2^18, exact in FP32; rotation in: q = had128(in * suh) per 128 inputs; out:
// y = had128(acc) * svh per 128 outputs). A warp takes 128 inputs at a time; lane l holds tiles l >> 3 and (l >> 3) + 4
// of the group, columns c = l & 7 and c + 8 of each.

#include "utq/utq_mma.cuh"
#include "pqx_moe_bf16_swiglu.cuh"

constexpr int kUtqMoeRows = 4;
constexpr int kUtqMoeCols = 128;
enum UtqAct : int { kUtqActSilu = 0, kUtqActGeluTanh = 1, kUtqActRelu2 = 2 };

struct UtqMoeEntry                 // 48 bytes per (expert, role): the device table of the plan
{
    const uint32_t* trellis;
    const uint16_t* su;
    const uint16_t* sv;
    int k2, codec, rot, kp, np, scale_bf16;   // codec 1 UTQ, 0 legacy; rot bit 0: input had128, bit 1: output had128
};
static_assert(sizeof(UtqMoeEntry) == 48, "48 bytes per (expert, role)");

struct UtqMoeParams
{
    const UtqMoeEntry* table;      // [E * R]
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
    int32_t* ex;                    // [S, 2] row exponents of the H16 routes (gate, up; then down in column 0) (work)
    uint16_t* a16;                  // H16 FP16 operands: [S, R - 1, hp] (gate, up) then [S, ia] (down) (work)
    int64_t e_global, chunk_base;
    int m, h, i, ia, topk, e, r, x_bf16, ids_i64, w_fmt, act_kind, stage;   // stage of utq_moe_rowexp: 0 gu, 1 down
    int hp;                         // H rounded up to 128 (the gate/up operand row)
    float limit;
    int staged;                     // every role is UTQ: the decode kernels run the staged decode over 64-column groups
};

// BODY once per legacy rate (mul1 / rtq1: k2 2..14 and 16), with constexpr int K2 bound
#define UTQ_K2_SWITCH_LEGACY(k2, ...)                                                                       \
    switch (k2)                                                                                            \
    {                                                                                                      \
        UTQ_K2_CASE(2, __VA_ARGS__) UTQ_K2_CASE(3, __VA_ARGS__) UTQ_K2_CASE(4, __VA_ARGS__)               \
        UTQ_K2_CASE(5, __VA_ARGS__) UTQ_K2_CASE(6, __VA_ARGS__) UTQ_K2_CASE(7, __VA_ARGS__)               \
        UTQ_K2_CASE(8, __VA_ARGS__) UTQ_K2_CASE(9, __VA_ARGS__) UTQ_K2_CASE(10, __VA_ARGS__)              \
        UTQ_K2_CASE(11, __VA_ARGS__) UTQ_K2_CASE(12, __VA_ARGS__) UTQ_K2_CASE(13, __VA_ARGS__)            \
        UTQ_K2_CASE(14, __VA_ARGS__) UTQ_K2_CASE(16, __VA_ARGS__)                                          \
        default: break;                                                                                    \
    }

// The legacy mul1 weight of a state: (1774 (z - 510) - 476) / 2^18, exact in FP32
__device__ __forceinline__ float utq_mul1_w(uint32_t s)
{
    return static_cast<float>(1774 * static_cast<int>(pqx_bytesum_add(utq_hash(s), 0u)) - 905216) * 0x1p-18f;
}

// Normalized 128-point Hadamard (Sylvester order) across the warp: lane l holds elements 4l .. 4l + 3; the order and
// scale of the extended-rate rotation (csrc/ext_rates/ext_rates_dev.cuh xr_had128)
__device__ __forceinline__ void utq_had128(float (&v)[4], int lane)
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

__device__ __forceinline__ float utq_moe_weight(const UtqMoeParams& p, int64_t s)
{
    if (p.w_fmt == 2) return static_cast<const float*>(p.weights)[s];
    return utq_h2f(static_cast<const uint16_t*>(p.weights)[s], p.w_fmt);
}

// The local expert of slot s, or -1 (invalid, remote or zero weight): decided before any data read of the slot
__device__ __forceinline__ int utq_moe_local(const UtqMoeParams& p, int64_t s)
{
    const int64_t gid = p.ids_i64 ? static_cast<const int64_t*>(p.ids)[s] : static_cast<const int32_t*>(p.ids)[s];
    if (gid < 0 || gid >= p.e_global) return -1;
    const int64_t l = p.g2l[gid];
    return (l < 0 || l >= p.e || utq_moe_weight(p, s) == 0.0f) ? -1 : static_cast<int>(l);
}

__global__ __launch_bounds__(kUtqThreads)
void utq_moe_route(UtqMoeParams p)
{
    __shared__ int32_t rank[1024];                  // rank of each local expert in the sorted order (e <= 1024)
    __shared__ int32_t wsum[kUtqWarps], wbase[kUtqWarps];
    const int b = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int i = threadIdx.x; i < p.e; i += kUtqThreads) rank[p.order[i]] = i;
    __syncthreads();
    const int64_t S = static_cast<int64_t>(p.m) * p.topk;
    int32_t before = 0, mine = 0;
    for (int64_t s = threadIdx.x; s < S; s += kUtqThreads)
    {
        const int l = utq_moe_local(p, s);
        before += l >= 0 && rank[l] < b;
        mine += l >= 0 && rank[l] == b;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { before += pqx_shfl_xor(before, o); mine += pqx_shfl_xor(mine, o); }
    if (lane == 0) { wsum[warp] = before; wbase[warp] = mine; }
    __syncthreads();
    int32_t base = 0, count = 0;
    for (int w = 0; w < kUtqWarps; ++w) { base += wsum[w]; count += wbase[w]; }
    if (threadIdx.x == 0)
    {
        p.off[b] = base;
        if (b == p.e - 1) p.off[p.e] = base + count;
    }
    // stable placement: the slots of expert b in slot order, 256 slots per round (warp ballots, then warp prefixes)
    const int e = p.order[b];
    __syncthreads();
    int32_t pos = base;
    for (int64_t s0 = 0; s0 < S; s0 += kUtqThreads)
    {
        const int64_t s = s0 + threadIdx.x;
        const bool hit = s < S && utq_moe_local(p, s) == e;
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
        for (int w = 0; w < kUtqWarps; ++w) { wb += w < warp ? wsum[w] : 0; tot += wsum[w]; }
        if (hit) p.sorted[pos + wb + pre - 1] = static_cast<int32_t>(s);
        pos += tot;
    }
}

// The 128-input block kb of role entry E for the first ROWS rows of the block, into q[r][0..127] (lane l: inputs
// 4l .. 4l + 3)
template <bool GU, int ROWS>
__device__ __forceinline__ void utq_moe_stage(const UtqMoeParams& p, const UtqMoeEntry& E, const int32_t (&slot)[kUtqMoeRows],
                                               int kb, int klog, int lane, float (&q)[kUtqMoeRows][kUtqMoeCols])
{
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int64_t k = 128 * static_cast<int64_t>(kb) + 4 * lane + j;
            float in = 0.0f;
            if (slot[r] >= 0 && k < klog)
                in = GU ? utq_h2f(static_cast<const uint16_t*>(p.x)[static_cast<int64_t>(slot[r] / p.topk) * p.h + k], p.x_bf16)
                        : p.act[static_cast<int64_t>(slot[r]) * p.ia + k];
            v[j] = k < E.kp ? pqx_bf16_fmul(in, utq_h2f(E.su[k], E.scale_bf16)) : 0.0f;
        }
        if (E.rot & 1) utq_had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) q[r][4 * lane + j] = v[j];
    }
}

// acc[r][t][h]: tile t (lane >> 3, + 4), column half h (c, c + 8) of the group, over the k tiles of one 128 block
template <int K2, bool UTQ, int ROWS>
__device__ __forceinline__ void utq_moe_tiles(const UtqMoeEntry& E, int tn0, int kb, int lane, const float (&q)[kUtqMoeRows][kUtqMoeCols],
                                               float (&acc)[ROWS][2][2])
{
    const int c = lane & 7, tiles_n = E.np / 16;
    #pragma unroll 1
    for (int kk = 0; kk < 8; ++kk)
    {
        const int kt = 8 * kb + kk;
        if (kt >= E.kp / 16) break;
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt)
        {
            const int tn = tn0 + (lane >> 3) + 4 * tt;
            if (tn >= tiles_n) continue;
            const uint32_t* tile = E.trellis + (static_cast<int64_t>(kt) * tiles_n + tn) * 4 * K2;
            const auto quarter = [&](int i)
            {
                uint32_t w[8];
                pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, 4 * c + i), w, K2 >= 14 ? pqx_ring_lane_meta(K2, 4 * c + i, 3) : 0u);
                float f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if (UTQ)
                    {
                        const __half2 h = utq_cw2(w[2 * j], w[2 * j + 1]);
                        f[2 * j] = __low2float(h);
                        f[2 * j + 1] = __high2float(h);
                    }
                    else
                    {
                        f[2 * j] = utq_mul1_w(w[2 * j]);
                        f[2 * j + 1] = utq_mul1_w(w[2 * j + 1]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < ROWS; ++r)
                {
                    const float* qk = q[r] + 16 * kk + 2 * i;
                    float a = acc[r][tt][0], b = acc[r][tt][1];
                    a = fmaf(f[0], qk[0], a); a = fmaf(f[1], qk[1], a); a = fmaf(f[2], qk[8], a); a = fmaf(f[3], qk[9], a);
                    b = fmaf(f[4], qk[0], b); b = fmaf(f[5], qk[1], b); b = fmaf(f[6], qk[8], b); b = fmaf(f[7], qk[9], b);
                    acc[r][tt][0] = a; acc[r][tt][1] = b;
                }
            };
            #pragma unroll 1                                  // one quarter at a time: the kernel's register count is
            for (int i = 0; i < 4; ++i) quarter(i);           // the largest of its paths, and the staged decode shares it
        }
    }
}

struct UtqMoeStagedSmem
{
    uint4 tiles[kUtqWarps][64];                    // a warp's 4 tiles of one k row (k2 <= 16: at most 64 uint4)
    float q[kUtqWarps][kUtqMoeRows][16];          // its q of that k row for the chunk's rows
};

struct UtqMoeSmem
{
    union                                           // a warp writes red[w] over its own q[w] after its K loop
    {
        float q[kUtqWarps][kUtqMoeRows][kUtqMoeCols];
        float red[kUtqWarps][kUtqMoeRows][kUtqMoeCols];
        UtqMoeStagedSmem st;                       // the staged decode (red is written after a barrier)
    } u;
    float y[2][kUtqMoeRows][kUtqMoeCols];         // gate (or the only role), up
};

// Two blocks per SM / CU (20 KB shared each): on sm_121 the staged decode took 131 registers unbounded, one block per SM
#define UTQ_MOE_F32_BOUNDS __launch_bounds__(kUtqThreads, 2)

// The FP32 sums acc[r][tile][half] of one role over all K: the codec and rate are template arguments of the whole loop
template <int K2, bool UTQ, bool GU, int ROWS>
__device__ __forceinline__ void utq_moe_accumulate(const UtqMoeParams& p, const UtqMoeEntry& E, const int32_t (&slot)[kUtqMoeRows],
                                                    int g, int klog, UtqMoeSmem& sm, float (&acc)[ROWS][2][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int kb = warp; kb < (E.kp + 127) / 128; kb += kUtqWarps)
    {
        utq_moe_stage<GU, ROWS>(p, E, slot, kb, klog, lane, sm.u.q[warp]);
        pqx_syncwarp();
        utq_moe_tiles<K2, UTQ, ROWS>(E, 8 * g, kb, lane, sm.u.q[warp], acc);
        pqx_syncwarp();
    }
}

// y[r][col] (col < 128 of group g) of role entry E for the first ROWS rows of the block (the chunk's slots rounded up
// to 1 or 4; each row's sums are independent of the others): FP32 sum, output had128, then sv
template <bool GU, int ROWS>
__device__ __forceinline__ void utq_moe_role(const UtqMoeParams& p, const UtqMoeEntry& E, const int32_t (&slot)[kUtqMoeRows],
                                              int g, int klog, UtqMoeSmem& sm, float (&y)[kUtqMoeRows][kUtqMoeCols])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[ROWS][2][2] = {};
    if (E.codec) { UTQ_K2_SWITCH(E.k2, (utq_moe_accumulate<K2, true, GU, ROWS>(p, E, slot, g, klog, sm, acc))); }
    else { UTQ_K2_SWITCH_LEGACY(E.k2, (utq_moe_accumulate<K2, false, GU, ROWS>(p, E, slot, g, klog, sm, acc))); }
    const int c = lane & 7, t = lane >> 3;
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
        #pragma unroll
        for (int tt = 0; tt < 2; ++tt)
        {
            sm.u.red[warp][r][16 * (t + 4 * tt) + c] = acc[r][tt][0];
            sm.u.red[warp][r][16 * (t + 4 * tt) + c + 8] = acc[r][tt][1];
        }
    __syncthreads();
    for (int i = threadIdx.x; i < ROWS * kUtqMoeCols; i += kUtqThreads)
    {
        const int r = i / kUtqMoeCols, col = i % kUtqMoeCols;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUtqWarps; ++w) s = pqx_bf16_fadd(s, sm.u.red[w][r][col]);
        y[r][col] = s;
    }
    __syncthreads();
    if (E.rot & 2)                                  // output had128 per row (warp r)
    {
        if (warp < ROWS)
        {
            float v[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) v[j] = y[warp][4 * lane + j];
            utq_had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[warp][4 * lane + j] = v[j];
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < ROWS * kUtqMoeCols; i += kUtqThreads)
    {
        const int r = i / kUtqMoeCols, col = i % kUtqMoeCols, n = kUtqMoeCols * g + col;
        y[r][col] = n < E.np ? pqx_bf16_fmul(y[r][col], utq_h2f(E.sv[n], E.scale_bf16)) : 0.0f;
    }
    __syncthreads();
}

// slot[r] for a runtime r through constant indices (a dynamic index would put the array in local memory)
__device__ __forceinline__ int32_t utq_moe_slot(const int32_t (&slot)[kUtqMoeRows], int r)
{
    int32_t v = slot[0];
    #pragma unroll
    for (int k = 1; k < kUtqMoeRows; ++k) v = k == r ? slot[k] : v;
    return v;
}

// The expert, the first sorted position and the slot count of block chunk c of ROWS slots; false past the work. Every
// thread of the block calls it (block barriers): thread t counts the chunks ceil(n_b / ROWS) of experts b = 4t .. 4t + 3,
// a block prefix sum places c, and the thread that holds c publishes its expert.
template <int ROWS>
__device__ __forceinline__ bool utq_moe_find(const UtqMoeParams& p, int64_t c, int& e, int64_t& beg, int& cnt)
{
    // the chunks with work are sum over experts of ceil(n_b / ROWS) <= floor(S / ROWS) + min(S, E) for S active slots:
    // a block past that bound (block-uniform) stops before the barriers
    const int32_t S = p.off[p.e];
    if (c >= S / ROWS + (S < p.e ? S : p.e)) return false;
    __shared__ int32_t s_tot[kUtqWarps], s_hit[3];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, b0 = 4 * threadIdx.x;   // E <= 1024 = 4 x 256
    int32_t n[4], tot = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        n[j] = b0 + j < p.e ? (p.off[b0 + j + 1] - p.off[b0 + j] + ROWS - 1) / ROWS : 0;
        tot += n[j];
    }
    int32_t inc = tot;                              // inclusive prefix within the warp
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        const int32_t v = pqx_shfl_up(inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) s_tot[warp] = inc;
    if (threadIdx.x == 0) s_hit[0] = -1;           // no expert holds c (c below the bound, past the work)
    __syncthreads();
    int32_t before = inc - tot;
    for (int w = 0; w < warp; ++w) before += s_tot[w];
    int32_t k = static_cast<int32_t>(c) - before;
    if (k >= 0 && k < tot)
    {
        int hit = -1;
        #pragma unroll
        for (int j = 0; j < 4; ++j)                 // constant indices: n stays in registers
            if (hit < 0) { if (k < n[j]) hit = j; else k -= n[j]; }
        const int32_t first = p.off[b0 + hit] + ROWS * k, left = p.off[b0 + hit + 1] - first;
        s_hit[0] = p.order[b0 + hit]; s_hit[1] = first; s_hit[2] = left < ROWS ? left : ROWS;
    }
    __syncthreads();
    e = s_hit[0];
    if (e < 0) return false;
    beg = s_hit[1]; cnt = s_hit[2];
    return true;
}

// The expert and the 4 sorted slots of block chunk c (slot -1: none); false when c is past the work
__device__ __forceinline__ bool utq_moe_chunk(const UtqMoeParams& p, int64_t c, int& e, int32_t (&slot)[kUtqMoeRows])
{
    int64_t beg;
    int cnt;
    if (!utq_moe_find<kUtqMoeRows>(p, c, e, beg, cnt)) return false;
    #pragma unroll
    for (int r = 0; r < kUtqMoeRows; ++r) slot[r] = r < cnt ? p.sorted[beg + r] : -1;
    return true;
}

// The activation of column n (n < ia) from the gate value gv and the up value uv (role outputs after sv); 0 past I
__device__ __forceinline__ float utq_moe_act(const UtqMoeParams& p, int n, float gv, float uv)
{
    if (n >= p.i) return 0.0f;
    if (p.act_kind == kUtqActRelu2) return gv > 0.0f ? pqx_bf16_fmul(gv, gv) : (gv != gv ? gv : 0.0f);
    if (p.act_kind == kUtqActGeluTanh)
    {
        const float t = tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv));
        return 0.5f * gv * (1.0f + t) * uv;
    }
    return pqx_moe_swiglu_one(gv, uv, p.limit, 1.0f);
}

// ---------------------------------------------------------------- staged decode (p.staged: every role UTQ)
// The GEMV's staged core over a 64-column group g of one role: the 8 warps take every 8th k tile; per k tile a warp
// stages q = RN32(in * su) of the chunk's ROWS rows at utq_q_slot (in: the token row of x, or the slot row of act) and
// the 4 tiles' words (16 B loads, the next k tile's in flight); each lane reads its 32-window span once (16 B / 8 B
// loads, cutting shared bank conflicts ~10x at k2=8 with only the wrap words sharing a bank) and utq_gemv_span sums it (lane l: tile l / 8, columns l % 8 and + 8, all 16 k rows). The block sums its warps in a fixed
// order into y[r][col] = RN32(sum * sv).
template <int K2, int ROWS, bool GU>
__device__ __forceinline__ void utq_moe_staged_range(const UtqMoeParams& p, const UtqMoeEntry& E, const int32_t (&slot)[kUtqMoeRows],
                                                      int tn0, int ntiles, UtqMoeStagedSmem& st, float (&acc)[ROWS][2])
{
    if (ntiles == 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 7, t = lane >> 3;
    const int tiles_k = E.kp / 16, chunks = ntiles * K2;
    const int64_t kstride = static_cast<int64_t>(E.np / 16) * K2;    // uint4 per k row of tiles
    const uint4* src = reinterpret_cast<const uint4*>(E.trellis) + static_cast<int64_t>(tn0) * K2;
    uint4* stage = st.tiles[warp];
    // The lane's span in its staged tile. Tiles at or past ntiles are staged as zeros (lanes >= chunks keep pre = 0):
    // their lanes decode zeros, and utq_moe_staged_role masks n >= E.np to 0.
    const uint32_t* tile = reinterpret_cast<const uint32_t*>(stage + t * K2);
    const uint32_t* wrap = tile + pqx_span_wrap(K2, c);
    const uint32_t* body = tile + pqx_span_first(K2, c);
    const uint32_t sh16 = 16u - 16u * static_cast<uint32_t>(c & 1);
    constexpr int NQ = (ROWS * 16 + 31) / 32;                         // q entries lane, lane + 32, .. of a k tile
    uint32_t qin[NQ] = {}, sin[NQ] = {};                              // their input bits (x half or act float) and su
    const auto load_q = [&](int kq)
    {
        #pragma unroll
        for (int j = 0; j < NQ; ++j)
        {
            const int i = lane + 32 * j;
            const int64_t k = 16 * static_cast<int64_t>(kq) + (i & 15);
            const int32_t sr = i < ROWS * 16 ? utq_moe_slot(slot, i >> 4) : -1;
            if (sr >= 0)
            {
                qin[j] = GU ? static_cast<const uint16_t*>(p.x)[static_cast<int64_t>(sr / p.topk) * p.h + k]
                            : __float_as_uint(p.act[static_cast<int64_t>(sr) * p.ia + k]);
                sin[j] = E.su[k];
            }
        }
    };
    int kt = warp;
    uint4 pre0 = make_uint4(0, 0, 0, 0), pre1 = pre0;
    if (kt < tiles_k)
    {
        if (lane < chunks) pre0 = src[kt * kstride + lane];
        if (lane + 32 < chunks) pre1 = src[kt * kstride + lane + 32];
        load_q(kt);
    }
    for (; kt < tiles_k; kt += kUtqWarps)
    {
        stage[lane] = pre0;
        stage[lane + 32] = pre1;
        #pragma unroll
        for (int j = 0; j < NQ; ++j)
        {
            const int i = lane + 32 * j;
            if (i >= ROWS * 16) continue;
            const float in = utq_moe_slot(slot, i >> 4) < 0 ? 0.0f
                           : GU ? utq_h2f(static_cast<uint16_t>(qin[j]), p.x_bf16) : __uint_as_float(qin[j]);
            st.q[warp][i >> 4][utq_q_slot(i & 15)] = pqx_bf16_fmul(in, utq_h2f(static_cast<uint16_t>(sin[j]), E.scale_bf16));
        }
        const int nk = kt + kUtqWarps;
        if (nk < tiles_k)                                             // the next k tile's words and q inputs in flight
        {
            if (lane < chunks) pre0 = src[nk * kstride + lane];
            if (lane + 32 < chunks) pre1 = src[nk * kstride + lane + 32];
            load_q(nk);
        }
        pqx_syncwarp();
        uint32_t u[pqx_span_words<K2>()], v[pqx_span_len<K2>()];
        utq_span_load<K2>(wrap, body, u);
        pqx_span_align<K2>(u, sh16, v);
        utq_gemv_span<K2, ROWS>(v, reinterpret_cast<const float (&)[ROWS][16]>(st.q[warp]), acc, std::make_integer_sequence<int, 4>{});
        pqx_syncwarp();
    }
}

template <bool GU, int ROWS>
__device__ __forceinline__ void utq_moe_staged_role(const UtqMoeParams& p, const UtqMoeEntry& E, const int32_t (&slot)[kUtqMoeRows],
                                                     int g, UtqMoeSmem& sm, float (&y)[kUtqMoeRows][kUtqMoeCols])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = 64 * g, left = (E.np - col0) / 16, ntiles = left < 4 ? (left > 0 ? left : 0) : 4;
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    UTQ_K2_SWITCH(E.k2, (utq_moe_staged_range<K2, ROWS, GU>(p, E, slot, col0 / 16, ntiles, sm.u.st, acc)));
    __syncthreads();                                                  // every warp's staging is read: red overlays it
    const int col = 16 * (lane >> 3) + (lane & 7);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        sm.u.red[warp][r][col] = acc[r][0];
        sm.u.red[warp][r][col + 8] = acc[r][1];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < ROWS * 64; i += kUtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = col0 + cc;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUtqWarps; ++w) s = pqx_bf16_fadd(s, sm.u.red[w][r][cc]);
        y[r][cc] = n < E.np ? pqx_bf16_fmul(s, utq_h2f(E.sv[n], E.scale_bf16)) : 0.0f;
    }
    __syncthreads();
}

template <int ROWS>
__device__ __forceinline__ void utq_moe_staged_gu(const UtqMoeParams& p, int e, const int32_t (&slot)[kUtqMoeRows], int g, UtqMoeSmem& sm)
{
    utq_moe_staged_role<true, ROWS>(p, p.table[e * p.r + 0], slot, g, sm, sm.y[0]);
    if (p.r == 3) utq_moe_staged_role<true, ROWS>(p, p.table[e * p.r + 1], slot, g, sm, sm.y[1]);
    for (int i = threadIdx.x; i < ROWS * 64; i += kUtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = 64 * g + cc;
        const int32_t sr = utq_moe_slot(slot, r);
        if (sr >= 0 && n < p.ia) p.act[static_cast<int64_t>(sr) * p.ia + n] = utq_moe_act(p, n, sm.y[0][r][cc], p.r == 3 ? sm.y[1][r][cc] : 0.0f);
    }
}

template <int ROWS>
__device__ __forceinline__ void utq_moe_staged_down(const UtqMoeParams& p, int e, const int32_t (&slot)[kUtqMoeRows], int g, UtqMoeSmem& sm)
{
    utq_moe_staged_role<false, ROWS>(p, p.table[e * p.r + p.r - 1], slot, g, sm, sm.y[0]);
    for (int i = threadIdx.x; i < ROWS * 64; i += kUtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = 64 * g + cc;
        const int32_t sr = utq_moe_slot(slot, r);
        if (sr >= 0 && n < p.h) p.y[static_cast<int64_t>(sr) * p.h + n] = sm.y[0][r][cc];
    }
}

__global__ UTQ_MOE_F32_BOUNDS
void utq_moe_gu(UtqMoeParams p)
{
    __shared__ UtqMoeSmem sm;
    int e;
    int32_t slot[kUtqMoeRows];
    if (!utq_moe_chunk(p, p.chunk_base + blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    if (p.staged)
    {
        if (slot[1] < 0) utq_moe_staged_gu<1>(p, e, slot, g, sm);
        else if (slot[2] < 0) utq_moe_staged_gu<2>(p, e, slot, g, sm);   // a chunk of 2 slots: half the FMAs and q of 4
        else utq_moe_staged_gu<kUtqMoeRows>(p, e, slot, g, sm);
        return;
    }
    if (slot[1] < 0)                                                // one slot (decode over many experts): one row
    {
        utq_moe_role<true, 1>(p, p.table[e * p.r + 0], slot, g, p.h, sm, sm.y[0]);
        if (p.r == 3) utq_moe_role<true, 1>(p, p.table[e * p.r + 1], slot, g, p.h, sm, sm.y[1]);
    }
    else
    {
        utq_moe_role<true, kUtqMoeRows>(p, p.table[e * p.r + 0], slot, g, p.h, sm, sm.y[0]);
        if (p.r == 3) utq_moe_role<true, kUtqMoeRows>(p, p.table[e * p.r + 1], slot, g, p.h, sm, sm.y[1]);
    }
    for (int i = threadIdx.x; i < kUtqMoeRows * kUtqMoeCols; i += kUtqThreads)
    {
        const int r = i / kUtqMoeCols, col = i % kUtqMoeCols, n = kUtqMoeCols * g + col;
        const int32_t sr = utq_moe_slot(slot, r);
        if (sr < 0 || n >= p.ia) continue;
        p.act[static_cast<int64_t>(sr) * p.ia + n] = utq_moe_act(p, n, sm.y[0][r][col], p.r == 3 ? sm.y[1][r][col] : 0.0f);
    }
}

__global__ UTQ_MOE_F32_BOUNDS
void utq_moe_down(UtqMoeParams p)
{
    __shared__ UtqMoeSmem sm;
    int e;
    int32_t slot[kUtqMoeRows];
    if (!utq_moe_chunk(p, p.chunk_base + blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    if (p.staged)
    {
        if (slot[1] < 0) utq_moe_staged_down<1>(p, e, slot, g, sm);
        else if (slot[2] < 0) utq_moe_staged_down<2>(p, e, slot, g, sm);   // a chunk of 2 slots: half the FMAs and q of 4
        else utq_moe_staged_down<kUtqMoeRows>(p, e, slot, g, sm);
        return;
    }
    if (slot[1] < 0) utq_moe_role<false, 1>(p, p.table[e * p.r + p.r - 1], slot, g, p.i, sm, sm.y[0]);
    else utq_moe_role<false, kUtqMoeRows>(p, p.table[e * p.r + p.r - 1], slot, g, p.i, sm, sm.y[0]);
    for (int i = threadIdx.x; i < kUtqMoeRows * kUtqMoeCols; i += kUtqThreads)
    {
        const int r = i / kUtqMoeCols, col = i % kUtqMoeCols, n = kUtqMoeCols * g + col;
        const int32_t sr = utq_moe_slot(slot, r);
        if (sr >= 0 && n < p.h) p.y[static_cast<int64_t>(sr) * p.h + n] = sm.y[0][r][col];
    }
}

// Block (x, y): token y, 64 columns per block (grid-stride in x). Each token's topk slots are decided once in shared
// memory (s_on, s_w) so the per-column loop has zero 64-bit div/mod and skips inactive slots block-uniformly while
// keeping wide SM spread at M = 1 (e.g. 32 blocks for H = 2048).
constexpr int kUtqMoeReduceThreads = 64;

__global__ __launch_bounds__(kUtqMoeReduceThreads)
void utq_moe_reduce(UtqMoeParams p)
{
    __shared__ float s_w[32];                       // topk <= 32 <= kUtqMoeReduceThreads
    __shared__ int32_t s_on[32];
    const int64_t t = blockIdx.y;
    if (threadIdx.x < p.topk)
    {
        const int64_t s = t * p.topk + threadIdx.x;
        const bool on = utq_moe_local(p, s) >= 0;
        s_on[threadIdx.x] = on;
        s_w[threadIdx.x] = on ? utq_moe_weight(p, s) : 0.0f;
    }
    __syncthreads();
    const float* yt = p.y + t * p.topk * p.h;
    for (int64_t n = static_cast<int64_t>(blockIdx.x) * kUtqMoeReduceThreads + threadIdx.x;
         n < p.h; n += static_cast<int64_t>(gridDim.x) * kUtqMoeReduceThreads)
    {
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < p.topk; ++k)
            if (s_on[k])
                acc = pqx_bf16_fadd(acc, pqx_bf16_fmul(s_w[k], yt[k * static_cast<int64_t>(p.h) + n]));
        static_cast<uint16_t*>(p.out)[t * p.h + n] = p.x_bf16 ? pqx_f32_to_bf16(acc) : pqx_f32_to_f16(acc);
    }
}

// ---------------------------------------------------------------- mode H16 prefill (M > kUtqMGemv)
// Row exponents: stage 0 (gu) writes ex[s][j] for role j (gate, up) from x; stage 1 (down) writes ex[s][0] from act.
// A = max |q'| over the inputs of the role, q' = RN32(in * su) after the input had128 of a legacy role; e = 0 if A == 0
// or A is not finite, else floor(log2 A) - 13. One block per slot; an inactive slot reads nothing.
constexpr int kUtqMoeMmaRows = 32;
constexpr int kUtqMoeLd = 128 + 8;                 // padded row stride (halves): 272 B, rows stay 16 B aligned

// Input k of slot s for the role stage: the token row of x (gate/up) or the slot row of act (down); S fits int32
__device__ __forceinline__ float utq_moe_in(const UtqMoeParams& p, bool gu, int64_t s, int64_t k, int64_t klog)
{
    if (k >= klog) return 0.0f;
    const int64_t tok = static_cast<int32_t>(s) / p.topk;
    return gu ? utq_h2f(static_cast<const uint16_t*>(p.x)[tok * p.h + k], p.x_bf16) : p.act[s * p.ia + k];
}

// Mode H16 row exponents of slot blockIdx.x and role blockIdx.y (stage 0: gate/up role j -> ex[2 s + j]; stage 1:
// down -> ex[2 s]): e = floor(log2 max |q|) - 13 over q = RN32(in * su) (after had128 for an input-rotated leaf),
// in = the token row of x (gate/up) or the slot row of act (down); 0 for a zero or nonfinite row
__global__ __launch_bounds__(kUtqThreads)
void utq_moe_rowexp(UtqMoeParams p)
{
    __shared__ uint32_t s_max[kUtqWarps], s_bad[kUtqWarps];
    __shared__ int s_e;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, j = blockIdx.y;
    const int64_t s = blockIdx.x;
    const int l = utq_moe_local(p, s);
    if (l < 0) return;
    const bool gu = p.stage == 0;
    const UtqMoeEntry& E = p.table[l * p.r + (gu ? j : p.r - 1)];
    const int64_t kp = E.kp, klog = gu ? p.h : p.i;
    const uint16_t* su = E.su;
    const int sdt = E.scale_bf16, rot = E.rot & 1;
    const uint16_t* xh = static_cast<const uint16_t*>(p.x) + static_cast<int64_t>(static_cast<int32_t>(s) / p.topk) * p.h;
    const float* xa = p.act + s * p.ia;
    uint32_t amax = 0u, bad = 0u;
    for (int64_t kb = warp; kb < (kp + 127) / 128; kb += kUtqWarps)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int64_t k = 128 * kb + 4 * lane + i;
            const float in = k >= klog ? 0.0f : gu ? utq_h2f(xh[k], p.x_bf16) : xa[k];
            v[i] = k < kp ? pqx_bf16_fmul_hw(in, utq_h2f(su[k], sdt)) : 0.0f;
        }
        if (rot) utq_had128(v, lane);
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t b = pqx_bf16_fbits(v[i]) & 0x7FFFFFFFu;
            bad |= b >= 0x7F800000u;
            amax = b > amax ? b : amax;
        }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        const uint32_t ob = pqx_shfl_xor(amax, o), obad = pqx_shfl_xor(bad, o);
        amax = ob > amax ? ob : amax;
        bad |= obad;
    }
    if (lane == 0) { s_max[warp] = amax; s_bad[warp] = bad; }
    __syncthreads();
    if (threadIdx.x == 0)
    {
        for (int w = 1; w < kUtqWarps; ++w) { amax = s_max[w] > amax ? s_max[w] : amax; bad |= s_bad[w]; }
        s_e = (bad || amax == 0u) ? 0 : utq_floor_log2(amax) - 13;
        p.ex[2 * s + j] = s_e;
    }
    __syncthreads();
    // The FP16 operands a = RN16(q' * 2^-e) of the role (the scale as two normal powers of two, exact), written once for
    // every column group of the MMA
    const int e = s_e, e1 = -e < 127 ? -e : 127;
    const float s1 = utq_pow2(e1), s2 = utq_pow2(-e - e1);
    uint16_t* ar = p.a16 + (gu ? (s * (p.r - 1) + j) * p.hp : s * p.ia);
    for (int64_t kb = warp; kb < (kp + 127) / 128; kb += kUtqWarps)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int64_t k = 128 * kb + 4 * lane + i;
            const float in = k >= klog ? 0.0f : gu ? utq_h2f(xh[k], p.x_bf16) : xa[k];
            v[i] = k < kp ? pqx_bf16_fmul_hw(in, utq_h2f(su[k], sdt)) : 0.0f;
        }
        if (rot) utq_had128(v, lane);
        uint32_t h[2] = {0u, 0u};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            h[i >> 1] |= static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pqx_bf16_fmul_hw(pqx_bf16_fmul_hw(v[i], s1), s2)))) << (16 * (i & 1));
        if (128 * kb + 4 * lane < kp) *reinterpret_cast<uint2*>(ar + 128 * kb + 4 * lane) = make_uint2(h[0], h[1]);
    }
}

struct UtqMoeMmaSmem
{
    __half a[kUtqMoeMmaRows][kUtqMoeLd];          // RN16(q' * 2^-e), [row][k]
    union
    {
        __half b[kUtqMoeCols][kUtqMoeLd];         // codewords of one k step, [n][k]
        float y[kUtqMoeMmaRows][kUtqMoeCols];     // the role result of the block (after the k loop)
    } u;
};

// c += A (rows ra.., k ko..) * B (columns no.., k ko..), one 16 x 16 x 16 step
__device__ __forceinline__ void utq_moe_mma16(const UtqMoeMmaSmem& sm, int ra, int no, int ko, int lane, float (&acc)[8])
{
#if PQX_HIP
    const pqx_v8h a = *reinterpret_cast<const pqx_v8h*>(&sm.a[ra + (lane & 15)][ko + 8 * (lane >> 4)]);
    const pqx_v8h b = *reinterpret_cast<const pqx_v8h*>(&sm.u.b[no + (lane & 15)][ko + 8 * (lane >> 4)]);
    pqx_v8f c;
    #pragma unroll
    for (int i = 0; i < 8; ++i) c[i] = acc[i];
    c = pqx_wmma_f16(a, b, c);
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = c[i];
#else
    const int g = lane >> 2, t = lane & 3;
    const uint32_t* a_lo = reinterpret_cast<const uint32_t*>(&sm.a[ra + g][ko + 2 * t]);
    const uint32_t* a_hi = reinterpret_cast<const uint32_t*>(&sm.a[ra + g + 8][ko + 2 * t]);
    const uint32_t a0 = a_lo[0], a1 = a_hi[0], a2 = a_lo[4], a3 = a_hi[4];
    #pragma unroll
    for (int h = 0; h < 2; ++h)
    {
        const uint32_t* pb = reinterpret_cast<const uint32_t*>(&sm.u.b[no + 8 * h + g][ko + 2 * t]);
        ext_rates::xr_mma16816(a0, a1, a2, a3, pb[0], pb[4], acc[4 * h], acc[4 * h + 1], acc[4 * h + 2], acc[4 * h + 3]);
    }
#endif
}

// One role of an expert on the block's rows: y (FP32, smem) = the H16 result before activation / reduction
// (output had128 of a legacy role on the FP32 sums, then ldexp(FP64(.) * FP64(sv), e) rounded once to FP32)
template <int K2, bool UTQ, bool GU>
__device__ __forceinline__ void utq_moe_mma_role(const UtqMoeParams& p, const UtqMoeEntry& E, int j, const int64_t beg, int cnt,
                                                  int g, UtqMoeMmaSmem& sm)
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, wm = warp >> 2, wn = warp & 3;
    const int tiles_n = E.np / 16, tn0 = 8 * g, c = lane >> 2, r2 = 2 * (lane & 3);
    float acc[2][8] = {};
    for (int64_t kb = 0; kb < (E.kp + 127) / 128; ++kb)
    {
        __syncthreads();
        #pragma unroll 1                                              // unrolled: 88 VGPRs spilled on gfx1201
        for (int h = 0; h < 8; ++h)                                   // decode: warp w -> tiles w + 8 h of 64 (8 k x 8 n)
        {
            const int ti = warp + 8 * h, kk = ti >> 3, tn = ti & 7;
            const int64_t kt = 8 * kb + kk;
            uint32_t v[4] = { 0u, 0u, 0u, 0u };
            if (kt < E.kp / 16 && tn0 + tn < tiles_n)
            {
                const uint32_t* tile = E.trellis + (kt * tiles_n + tn0 + tn) * 4 * K2;
                uint32_t w[8];
                pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, lane), w, K2 >= 14 ? pqx_ring_lane_meta(K2, lane, 3) : 0u);
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    if (UTQ) v[i] = utq_h2bits(utq_cw2(w[2 * i], w[2 * i + 1]));
                    else v[i] = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(utq_mul1_w(w[2 * i])))) |
                                (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(utq_mul1_w(w[2 * i + 1])))) << 16);
                }
            }
            uint32_t* b0 = reinterpret_cast<uint32_t*>(&sm.u.b[16 * tn + c][16 * kk + r2]);
            uint32_t* b8 = reinterpret_cast<uint32_t*>(&sm.u.b[16 * tn + c + 8][16 * kk + r2]);
            b0[0] = v[0]; b0[4] = v[1]; b8[0] = v[2]; b8[4] = v[3];
        }
        #pragma unroll
        for (int ri = 0; ri < kUtqMoeMmaRows / kUtqWarps; ++ri)    // stage: warp per row, 4 inputs per lane, had128
        {
            const int rr = warp + kUtqWarps * ri;
            const int64_t s = rr < cnt ? p.sorted[beg + rr] : -1, k = 128 * kb + 4 * lane;
            uint2 a = make_uint2(0u, 0u);                             // the FP16 operands of utq_moe_rowexp
            if (s >= 0 && k < E.kp) a = *reinterpret_cast<const uint2*>(p.a16 + (GU ? (s * (p.r - 1) + j) * p.hp : s * p.ia) + k);
            *reinterpret_cast<uint2*>(&sm.a[rr][4 * lane]) = a;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                utq_moe_mma16(sm, 16 * wm, 32 * wn + 16 * nt, 16 * ks, lane, acc[nt]);
    }
    __syncthreads();                                                  // y overlays b
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int r, cc;
            utq_acc_pos(lane, i, r, cc);
            sm.u.y[16 * wm + r][32 * wn + 16 * nt + cc] = acc[nt][i];
        }
    __syncthreads();
    for (int rr = warp; rr < kUtqMoeMmaRows; rr += kUtqWarps)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = sm.u.y[rr][4 * lane + i];
        if (E.rot & 2) utq_had128(v, lane);
        const int64_t s = rr < cnt ? p.sorted[beg + rr] : -1;
        const int e = s >= 0 ? p.ex[2 * s + j] : 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int64_t n = kUtqMoeCols * static_cast<int64_t>(g) + 4 * lane + i;
            v[i] = n < E.np ? pqx_d2f_rn(ldexp(static_cast<double>(v[i]) * static_cast<double>(utq_h2f(E.sv[n], E.scale_bf16)), e)) : 0.0f;
            sm.u.y[rr][4 * lane + i] = v[i];
        }
    }
    __syncthreads();
}

template <bool GU>
__device__ __forceinline__ void utq_moe_mma_dispatch(const UtqMoeParams& p, const UtqMoeEntry& E, int j, int64_t beg, int cnt, int g,
                                                      UtqMoeMmaSmem& sm)
{
    if (E.codec) { UTQ_K2_SWITCH(E.k2, (utq_moe_mma_role<K2, true, GU>(p, E, j, beg, cnt, g, sm))); }
    else { UTQ_K2_SWITCH_LEGACY(E.k2, (utq_moe_mma_role<K2, false, GU>(p, E, j, beg, cnt, g, sm))); }
}

// Gate (written to act), then up and the activation (act rewritten in place) for 32 sorted slots of one expert
__global__ __launch_bounds__(kUtqThreads, 1)
void utq_moe_gu_mma(UtqMoeParams p)
{
    __shared__ UtqMoeMmaSmem sm;
    int e, cnt;
    int64_t beg;
    if (!utq_moe_find<kUtqMoeMmaRows>(p, p.chunk_base + blockIdx.y, e, beg, cnt)) return;
    const int g = blockIdx.x;
    for (int j = 0; j < p.r - 1; ++j)
    {
        utq_moe_mma_dispatch<true>(p, p.table[e * p.r + j], j, beg, cnt, g, sm);
        for (int i = threadIdx.x; i < kUtqMoeMmaRows * kUtqMoeCols; i += kUtqThreads)
        {
            const int rr = i / kUtqMoeCols, col = i % kUtqMoeCols;
            const int64_t n = kUtqMoeCols * static_cast<int64_t>(g) + col;
            if (rr >= cnt || n >= p.ia) continue;
            float* a = p.act + static_cast<int64_t>(p.sorted[beg + rr]) * p.ia + n;
            const float y = sm.u.y[rr][col];
            if (n >= p.i) *a = 0.0f;
            else if (p.r == 2) *a = y > 0.0f ? pqx_bf16_fmul(y, y) : (y != y ? y : 0.0f);
            else if (j == 0) *a = y;                                   // the gate, until the up role of this block
            else if (p.act_kind == kUtqActGeluTanh)
            {
                const float gv = *a, t = tanhf(0.7978845608028654f * (gv + 0.044715f * gv * gv * gv));
                *a = 0.5f * gv * (1.0f + t) * y;
            }
            else *a = pqx_moe_swiglu_one(*a, y, p.limit, 1.0f);
        }
        __syncthreads();
    }
}

// Down for 32 sorted slots of one expert: y [S, H] FP32, unreduced
__global__ __launch_bounds__(kUtqThreads, 1)
void utq_moe_down_mma(UtqMoeParams p)
{
    __shared__ UtqMoeMmaSmem sm;
    int e, cnt;
    int64_t beg;
    if (!utq_moe_find<kUtqMoeMmaRows>(p, p.chunk_base + blockIdx.y, e, beg, cnt)) return;
    const int g = blockIdx.x;
    utq_moe_mma_dispatch<false>(p, p.table[e * p.r + p.r - 1], 0, beg, cnt, g, sm);
    for (int i = threadIdx.x; i < kUtqMoeMmaRows * kUtqMoeCols; i += kUtqThreads)
    {
        const int rr = i / kUtqMoeCols, col = i % kUtqMoeCols;
        const int64_t n = kUtqMoeCols * static_cast<int64_t>(g) + col;
        if (rr < cnt && n < p.h) p.y[static_cast<int64_t>(p.sorted[beg + rr]) * p.h + n] = sm.u.y[rr][col];
    }
}
