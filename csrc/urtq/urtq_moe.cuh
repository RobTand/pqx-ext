#pragma once

// SPDX-License-Identifier: MIT
// Kernel D of pqx_ext._urtq: the routed experts of a layer with at least one URTQ expert (Urtq1MoePlan). Decode
// (M <= kUrtqMGemv rows) runs mode F32 in chunks of 4 slots; prefill runs mode H16 (urtq_moe_rowexp, urtq_moe_gu_mma,
// urtq_moe_down_mma) in chunks of 32 slots. Chunk grids have a static size (S / rows + min(S, E) for S = M * topk) and
// launch in parts of at most 65535 (chunk_base), so routes and graphs never change the launch sequence of a shape.
//   urtq_moe_route   up to 32 blocks partition order[0..E-1]: each block builds a shared-memory histogram over all
//                    active slots (valid local id, nonzero weight) in slot order, prefix-sums off[], and scatters its
//                    assigned experts into sorted[] without atomics. Skipped on direct-slot decode (M == 1 or sparse
//                    M <= 8 with 4*S < E on HIP / 4*S <= E on CUDA: chunk c = slot c).
//   urtq_moe_gu      one block: one 128-column group of I, up to 4 sorted slots of one expert; gate and up per role
//                    codec, then the activation in FP32: silu with the pre-SiLU clamp (csrc/pqx_bf16_math.cuh),
//                    gelu_tanh, or relu2_no_mul. act [S, Ia] FP32 (zeros from I to Ia).
//   urtq_moe_down    the same over H, input act: y [S, H] FP32 per slot, unreduced.
//   urtq_moe_reduce  out[t] = cast(sum over slots k in order of w_k * y_k) in FP32; inactive slots add nothing. A plan with reference
//                    boundaries applies w_k in urtq_moe_gu (pqx_moe_slot_act) and adds pqx_moe_term.
// A layer whose roles are all URTQ runs the decode kernels as the GEMV's staged core over 64-column groups (p.staged,
// urtq_moe_staged_*, 1, 2 or 4 rows by the chunk's slots); a layer with a legacy role keeps the 128-column decode below (its output had128 needs 128 columns).
// A role is URTQ (q = RN32(in * su), urtq1_cubic codewords, y = RN32(acc * sv)) or legacy mul1/rtq1 on the 128-padded
// shape (weight (1774 (z - 510) - 476) / 2^18, exact in FP32; rotation in: q = had128(in * suh) per 128 inputs; out:
// y = had128(acc) * svh per 128 outputs). A warp takes 128 inputs at a time; lane l holds tiles l >> 3 and (l >> 3) + 4
// of the group, columns c = l & 7 and c + 8 of each.

#include "urtq/urtq_mma.cuh"
#include "pqx_bf16_math.cuh"

constexpr int kUrtqMoeRows = 4;
constexpr int kUrtqMoeCols = 128;
enum UrtqAct : int { kUrtqActSilu = 0, kUrtqActGeluTanh = 1, kUrtqActRelu2 = 2 };

struct UrtqMoeParams
{
    const UrtqMoeEntry* table;      // [E * R]
    const int32_t* order;           // [E] local experts in (cohort, expert) order
    const int64_t* g2l;             // [e_global]
    const void* x;                  // [M, H] F16 / BF16
    const void* ids;                // [M, topk] I32 / I64
    const void* weights;            // [M, topk] F16 / BF16 / F32
    void* out;                      // [M, H] x dtype or FP32
    int32_t* off;                   // [E + 1] sorted start of each expert (work)
    int32_t* sorted;                // [S] slot of each sorted position (work)
    float* act;                     // [S, ia] (work)
    float* y;                       // [S, h] (work)
    int32_t* ex;                    // [S, 2] row exponents of the H16 routes (gate, up; then down in column 0) (work)
    uint16_t* a16;                  // H16 FP16 operands of the stage: [S, R - 1, hp] (gate, up), over y; or [S, ia] (down) (work)
    int64_t e_global, chunk_base;
    int m, h, i, ia, topk, e, r, x_bf16, ids_i64, w_fmt, act_kind, stage;   // stage of urtq_moe_rowexp: 0 gu, 1 down
    int hp;                         // H rounded up to 128 (the gate/up operand row)
    float limit;
    int staged;                     // every role is URTQ: the decode kernels run the staged decode over 64-column groups
    int shared_su_mode;             // 0: distinct, 1: gate/up share su per expert, 2: all experts share input su
    int direct_slots;               // 1: decode skips urtq_moe_route and maps chunk c directly to slot c in [0, m * topk)
    int reference;                  // UrtqMoeReference
    int rate_factor;               // multiply field zero by 2 for ABI 1 or 1 for ABI 2
    int out_fmt;                    // UrtqOutFmt
};

// The legacy mul1 weight of a state: (1774 (z - 510) - 476) / 2^18, exact in FP32
__device__ __forceinline__ float urtq_mul1_w(uint32_t s)
{
    return static_cast<float>(1774 * static_cast<int>(pqx_bytesum_add(urtq_hash(s), 0u)) - 905216) * 0x1p-18f;
}

// Normalized 128-point Hadamard (Sylvester order) across the warp: lane l holds elements 4l .. 4l + 3.
__device__ __forceinline__ void urtq_had128(float (&v)[4], int lane)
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

// The routing functions also serve the parameters of the MXL1 plan (mxfp4_moe.cuh)
template <class P>
__device__ __forceinline__ float urtq_moe_weight(const P& p, int64_t s)
{
    if (p.w_fmt == 2) return static_cast<const float*>(p.weights)[s];
    return urtq_h2f(static_cast<const uint16_t*>(p.weights)[s], p.w_fmt);
}

// The local expert of slot s, or -1 (invalid, remote or zero weight): decided before any data read of the slot
template <class P>
__device__ __forceinline__ int urtq_moe_local(const P& p, int64_t s)
{
    const int64_t gid = p.ids_i64 ? static_cast<const int64_t*>(p.ids)[s] : static_cast<const int32_t*>(p.ids)[s];
    if (gid < 0 || gid >= p.e_global) return -1;
    const int64_t l = p.g2l[gid];
    return (l < 0 || l >= p.e || urtq_moe_weight(p, s) == 0.0f) ? -1 : static_cast<int>(l);
}

// ROWS = 1: the slots of bucket b of the cohort order are at sorted[off[b] .. off[b + 1]). ROWS > 1: a bucket is a local expert and starts
// at a multiple of ROWS, free places hold -1, and off does not exist. tid is threadIdx.x: the compiler knows its range only in the kernel.
template <int ROWS, class P>
__device__ __forceinline__ void urtq_moe_route_body(const P& p, int tid)
{
    // Multi-block deterministic shared-memory histogram + ascending slot-order scatter (zero extra workspace).
    // Up to 32 blocks partition [0, E) into disjoint ranges of per = ceil(E / 32) <= 32 buckets each.
    __shared__ int32_t rank[1024];                  // rank[local_expert] = cohort-sorted bucket b in [0, E)
    __shared__ int cnt[1024];                       // Pass 1 bucket histogram
    __shared__ int32_t wsum[kUrtqWarps];
    __shared__ int32_t cur[32];                     // Pass 2 per-bucket running scatter offset for [b_lo, b_hi)
    __shared__ uint32_t wcnt[2][kUrtqWarps][32];     // double-buffered per-warp bucket counts / base offsets
    static_assert(sizeof(int) == sizeof(int32_t), "int must be 32-bit for shared atomicAdd");
    const int lane = tid & 31, warp = tid >> 5;
    const int per = (p.e + 31) / 32;                // <= 32 since E <= 1024
    const int b_lo = static_cast<int>(blockIdx.x) * per;
    const int b_hi = b_lo + per < p.e ? b_lo + per : p.e;
    const int nb = b_hi > b_lo ? b_hi - b_lo : 0;
    if (nb == 0 && blockIdx.x != 0) return;
    for (int i = tid; i < p.e; i += kUrtqThreads)
    {
        if constexpr (ROWS == 1) rank[p.order[i]] = i;
        cnt[i] = 0;
    }
    __syncthreads();
    const int64_t S = static_cast<int64_t>(p.m) * p.topk;
    const int hist_lim = blockIdx.x == 0 ? p.e : b_hi;
    // Pass 1: O(S) shared-memory histogram (block 0 counts all E for p.off; block b>0 only needs buckets < b_hi)
    for (int64_t s = tid; s < S; s += kUrtqThreads)
    {
        const int l = urtq_moe_local(p, s);
        if (l >= 0)
        {
            const int b = ROWS == 1 ? rank[l] : l;
            if (b < hist_lim) atomicAdd(&cnt[b], 1);
        }
    }
    __syncthreads();
    // Exclusive prefix sum over E <= 1024 = 4 * 256 buckets
    const int b0 = 4 * tid;
    int32_t c[4], tot = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        c[j] = b0 + j < p.e ? static_cast<int32_t>(cnt[b0 + j]) : 0;
        if constexpr (ROWS > 1) c[j] = (c[j] + ROWS - 1) / ROWS * ROWS;
        tot += c[j];
    }
    int32_t inc = tot;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        const int32_t v = pqx_shfl_up(inc, o);
        if (lane >= o) inc += v;
    }
    if (lane == 31) wsum[warp] = inc;
    __syncthreads();
    int32_t base = inc - tot;
    for (int w = 0; w < warp; ++w) base += wsum[w];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const int b = b0 + j;
        if (b < p.e)
        {
            if constexpr (ROWS == 1) if (blockIdx.x == 0) p.off[b] = base;
            if (b >= b_lo && b < b_hi) cur[b - b_lo] = base;
            base += c[j];
        }
    }
    if (blockIdx.x == 0 && tid == 0)
    {
        int32_t all = 0;
        for (int w = 0; w < kUrtqWarps; ++w) all += wsum[w];
        if constexpr (ROWS == 1) p.off[p.e] = all;
    }
    __syncthreads();
    if constexpr (ROWS > 1)                         // free the places of the own buckets, and in block 0 those after all buckets
    {
        for (int i = cur[0] + tid, end = cur[nb - 1] + (cnt[b_hi - 1] + ROWS - 1) / ROWS * ROWS; i < end; i += kUrtqThreads) p.sorted[i] = -1;
        int32_t all = 0;
        for (int w = 0; w < kUrtqWarps; ++w) all += wsum[w];
        if (blockIdx.x == 0) for (int i = all + tid; i < p.chunks * ROWS; i += kUrtqThreads) p.sorted[i] = -1;
        __syncthreads();
    }
    if (nb == 0) return;
    // Pass 2: parallel deterministic ascending slot-order scatter across nb <= 32 owned buckets
    int round = 0;
    for (int64_t s0 = 0; s0 < S; s0 += kUrtqThreads, ++round)
    {
        const int buf = round & 1;
        if (lane < nb) wcnt[buf][warp][lane] = 0u;
        pqx_syncwarp();
        const int64_t s = s0 + tid;
        int lb = -1;
        if (s < S)
        {
            const int l = urtq_moe_local(p, s);
            if (l >= 0)
            {
                const int b = ROWS == 1 ? rank[l] : l;
                if (b >= b_lo && b < b_hi) lb = b - b_lo;
            }
        }
        const uint32_t hit = pqx_ballot(lb >= 0);
        int eq_before = 0, eq_total = 0;
        if (hit != 0u)
        {
            if ((hit & (hit - 1u)) == 0u)
            {
                if (lb >= 0) { eq_before = 0; eq_total = 1; }
            }
            else
            {
                for (uint32_t m = hit; m; m &= m - 1u)
                {
                    const int k = __ffs(static_cast<int>(m)) - 1;
                    const int lbk = pqx_shfl(lb, k);
                    if (lb >= 0 && lbk == lb)
                    {
                        if (k < lane) ++eq_before;
                        ++eq_total;
                    }
                }
            }
            if (lb >= 0 && eq_before + 1 == eq_total) wcnt[buf][warp][lb] = static_cast<uint32_t>(eq_total);
        }
        __syncthreads();
        if (warp == 0 && lane < nb)
        {
            int32_t off = cur[lane];
            #pragma unroll
            for (int w = 0; w < kUrtqWarps; ++w)
            {
                const uint32_t wc = wcnt[buf][w][lane];
                wcnt[buf][w][lane] = static_cast<uint32_t>(off);
                off += static_cast<int32_t>(wc);
            }
            cur[lane] = off;
        }
        __syncthreads();
        if (lb >= 0) p.sorted[static_cast<int32_t>(wcnt[buf][warp][lb]) + eq_before] = static_cast<int32_t>(s);
    }
}

// Request minBlocksPerMultiprocessor=4 (budget <= 64 regs/thread on sm_80+) so ptxas does not chase 8 blocks/SM (32 regs) and spill 4 B on sm_80.
__global__ __launch_bounds__(kUrtqThreads, 4)
void urtq_moe_route(UrtqMoeParams p) { urtq_moe_route_body<1>(p, threadIdx.x); }

// The 128-input block kb of role entry E for the first ROWS rows of the block, into q[r][0..127] (lane l: inputs
// 4l .. 4l + 3)
template <bool GU, int ROWS>
__device__ __forceinline__ void urtq_moe_stage(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                               int kb, int klog, int lane, float (&q)[kUrtqMoeRows][kUrtqMoeCols])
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
                in = GU ? urtq_h2f(static_cast<const uint16_t*>(p.x)[static_cast<int64_t>(slot[r] / p.topk) * p.h + k], p.x_bf16)
                        : p.act[static_cast<int64_t>(slot[r]) * p.ia + k];
            v[j] = k < E.kp ? pqx_bf16_fmul(in, urtq_h2f(E.su[k], E.scale_bf16)) : 0.0f;
        }
        if (E.rot & 1) urtq_had128(v, lane);
        #pragma unroll
        for (int j = 0; j < 4; ++j) q[r][4 * lane + j] = v[j];
    }
}

// acc[r][t][h]: tile t (lane >> 3, + 4), column half h (c, c + 8) of the group, over the k tiles of one 128 block
template <int K4, bool URTQ, int ROWS>
__device__ __forceinline__ void urtq_moe_tiles(const UrtqMoeEntry& E, int tn0, int kb, int lane, const float (&q)[kUrtqMoeRows][kUrtqMoeCols],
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
            const uint32_t* tile = E.trellis + (static_cast<int64_t>(kt) * tiles_n + tn) * 2 * K4;
            const auto quarter = [&](int i)
            {
                uint32_t w[8];
                pqx_lane_k4<K4>(tile, 4 * c + i, w);
                float f[8];
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if (URTQ)
                    {
                        const __half2 h = urtq_cw2(w[2 * j], w[2 * j + 1]);
                        f[2 * j] = __low2float(h);
                        f[2 * j + 1] = __high2float(h);
                    }
                    else
                    {
                        f[2 * j] = urtq_mul1_w(w[2 * j]);
                        f[2 * j + 1] = urtq_mul1_w(w[2 * j + 1]);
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

struct UrtqMoeStagedSmem
{
    uint4 tiles[kUrtqWarps][64];                    // a warp's 4 tiles of one k row (k4 <= 32: at most 64 uint4)
    float q[kUrtqWarps][kUrtqMoeRows][16];          // its q of that k row for the chunk's rows
};

struct UrtqMoeSmem
{
    union                                           // a warp writes red[w] over its own q[w] after its K loop
    {
        float q[kUrtqWarps][kUrtqMoeRows][kUrtqMoeCols];
        float red[kUrtqWarps][kUrtqMoeRows][kUrtqMoeCols];
        UrtqMoeStagedSmem st;                       // the staged decode (red is written after a barrier)
    } u;
    float y[2][kUrtqMoeRows][kUrtqMoeCols];         // gate (or the only role), up
};

// Two blocks per SM / CU (20 KB shared each): on sm_121 the staged decode took 131 registers unbounded, one block per SM
#define URTQ_MOE_F32_BOUNDS __launch_bounds__(kUrtqThreads, 2)

// The FP32 sums acc[r][tile][half] of one role over all K: the codec and rate are template arguments of the whole loop
template <int K4, bool URTQ, bool GU, int ROWS>
__device__ __forceinline__ void urtq_moe_accumulate(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                                    int g, int klog, UrtqMoeSmem& sm, float (&acc)[ROWS][2][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int kb = warp; kb < (E.kp + 127) / 128; kb += kUrtqWarps)
    {
        urtq_moe_stage<GU, ROWS>(p, E, slot, kb, klog, lane, sm.u.q[warp]);
        pqx_syncwarp();
        urtq_moe_tiles<K4, URTQ, ROWS>(E, 8 * g, kb, lane, sm.u.q[warp], acc);
        pqx_syncwarp();
    }
}

// y[r][col] (col < 128 of group g) of role entry E for the first ROWS rows of the block (the chunk's slots rounded up
// to 1 or 4; each row's sums are independent of the others): FP32 sum, output had128, then sv
template <bool GU, int ROWS>
__device__ __forceinline__ void urtq_moe_role(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                              int g, int klog, UrtqMoeSmem& sm, float (&y)[kUrtqMoeRows][kUrtqMoeCols])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    float acc[ROWS][2][2] = {};
    if (E.codec) { URTQ_K4_SWITCH(E.k4 * p.rate_factor, (urtq_moe_accumulate<K4, true, GU, ROWS>(p, E, slot, g, klog, sm, acc))); }
    else { URTQ_K4_LEGACY(E.k4 * p.rate_factor, (urtq_moe_accumulate<K4, false, GU, ROWS>(p, E, slot, g, klog, sm, acc))); }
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
    for (int i = threadIdx.x; i < ROWS * kUrtqMoeCols; i += kUrtqThreads)
    {
        const int r = i / kUrtqMoeCols, col = i % kUrtqMoeCols;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUrtqWarps; ++w) s = pqx_bf16_fadd(s, sm.u.red[w][r][col]);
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
            urtq_had128(v, lane);
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[warp][4 * lane + j] = v[j];
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < ROWS * kUrtqMoeCols; i += kUrtqThreads)
    {
        const int r = i / kUrtqMoeCols, col = i % kUrtqMoeCols, n = kUrtqMoeCols * g + col;
        y[r][col] = n < E.np ? pqx_bf16_fmul(y[r][col], urtq_h2f(E.sv[n], E.scale_bf16)) : 0.0f;
    }
    __syncthreads();
}

// slot[r] for a runtime r through constant indices (a dynamic index would put the array in local memory)
__device__ __forceinline__ int32_t urtq_moe_slot(const int32_t (&slot)[kUrtqMoeRows], int r)
{
    int32_t v = slot[0];
    #pragma unroll
    for (int k = 1; k < kUrtqMoeRows; ++k) v = k == r ? slot[k] : v;
    return v;
}

// The expert, the first sorted position and the slot count of block chunk c of ROWS slots; false past the work. Every
// thread of the block calls it (block barriers): thread t counts the chunks ceil(n_b / ROWS) of experts b = 4t .. 4t + 3,
// a block prefix sum places c, and the thread that holds c publishes its expert.
template <int ROWS>
__device__ __forceinline__ bool urtq_moe_find(const UrtqMoeParams& p, int64_t c, int& e, int64_t& beg, int& cnt)
{
    // the chunks with work are sum over experts of ceil(n_b / ROWS) <= floor(S / ROWS) + min(S, E) for S active slots:
    // a block past that bound (block-uniform) stops before the barriers
    const int32_t S = p.off[p.e];
    if (c >= S / ROWS + (S < p.e ? S : p.e)) return false;
    __shared__ int32_t s_tot[kUrtqWarps], s_hit[3];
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

// The expert and the 4 sorted slots of block chunk c (slot -1: none); false when c is past the work.
// When direct_slots is set (urtq_moe_route skipped on sparse small-M decode), chunk c maps directly to slot c.
__device__ __forceinline__ bool urtq_moe_chunk(const UrtqMoeParams& p, int64_t c, int& e, int32_t (&slot)[kUrtqMoeRows])
{
    if (p.direct_slots)
    {
        if (c >= static_cast<int64_t>(p.m) * p.topk) return false;
        e = urtq_moe_local(p, c);
        if (e < 0) return false;
        slot[0] = static_cast<int32_t>(c);
        slot[1] = slot[2] = slot[3] = -1;
        return true;
    }
    int64_t beg;
    int cnt;
    if (!urtq_moe_find<kUrtqMoeRows>(p, c, e, beg, cnt)) return false;
    #pragma unroll
    for (int r = 0; r < kUrtqMoeRows; ++r) slot[r] = r < cnt ? p.sorted[beg + r] : -1;
    return true;
}

// The activation of slot s, column n (n < ia) from the gate value gv and the up value uv (role outputs after sv); 0 past I
__device__ __forceinline__ float urtq_moe_act(const UrtqMoeParams& p, int64_t s, int n, float gv, float uv)
{
    if (n >= p.i) return 0.0f;
    if (p.act_kind == kUrtqActRelu2) return gv > 0.0f ? pqx_bf16_fmul(gv, gv) : (gv != gv ? gv : 0.0f);
    if (p.act_kind == kUrtqActGeluTanh)
    {
        const float g2 = pqx_bf16_fmul_hw(gv, gv);
        const float g3 = pqx_bf16_fmul_hw(g2, gv);
        const float inner = pqx_bf16_fadd_hw(gv, pqx_bf16_fmul_hw(0.044715f, g3));
        const float z = pqx_bf16_fmul_hw(0.7978845608028654f, inner);
        const float two_z = pqx_bf16_fmul_hw(2.0f, z);
        const float s = pqx_bf16_fnan(pqx_bf16_fbits(two_z)) ? two_z
                      : !pqx_bf16_flt(pqx_bf16_fbits(two_z), kPqxMoeSigOneBits) ? gv
                      : pqx_bf16_fdiv(gv, pqx_bf16_fadd_hw(1.0f, pqx_moe_exp(-two_z)));
        const float v = pqx_bf16_fmul(s, uv);
        return pqx_bf16_fnan(pqx_bf16_fbits(v)) ? pqx_bf16_ffrom(kPqxMoeQNaN) : v;
    }
    return pqx_moe_slot_act(p.reference, gv, uv, p.limit, p.reference ? urtq_moe_weight(p, s) : 1.0f);
}

// ---------------------------------------------------------------- staged decode (p.staged: every role URTQ)
// Running-offset q source for staged MoE decode: shares urtq_staged_range with GEMV (zero lambdas, no per-k-tile
// slot/topk division, one su load per lane across all ROWS, int64 running k offset with valid-load pointer formation only).
template <int ROWS, bool GU>
struct UrtqMoeQSrc
{
    static constexpr int kN = (ROWS * 16 + 31) / 32;
    const uint16_t* xp_h[kN] = {};
    const float* xp_f[kN] = {};
    const uint16_t* sp = nullptr;
    int x_bf16 = 0;
    int scale_bf16 = 0;
    bool active[kN] = {};
    bool any_active = false;
    uint32_t qin[kN] = {};
    uint32_t s = 0u;

    __device__ __forceinline__ void init(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                         int kt, int kt1, int lane)
    {
        x_bf16 = p.x_bf16;
        scale_bf16 = E.scale_bf16;
        if (kt >= kt1) return;
        const int64_t k0 = 16 * static_cast<int64_t>(kt) + (lane & 15);
        #pragma unroll
        for (int j = 0; j < kN; ++j)
        {
            const int i = lane + 32 * j;
            const int32_t sr = i < ROWS * 16 ? urtq_moe_slot(slot, i >> 4) : -1;
            active[j] = sr >= 0;
            any_active = any_active || active[j];
            if (sr >= 0)
            {
                if constexpr (GU)
                    xp_h[j] = static_cast<const uint16_t*>(p.x) + static_cast<int64_t>(sr / p.topk) * p.h + k0;
                else
                    xp_f[j] = p.act + static_cast<int64_t>(sr) * p.ia + k0;
            }
        }
        if (any_active) sp = E.su + k0;
    }

    __device__ __forceinline__ void load()
    {
        if (!any_active) return;
        s = *sp;
        #pragma unroll
        for (int j = 0; j < kN; ++j)
        {
            if (active[j])
            {
                if constexpr (GU)
                    qin[j] = *xp_h[j];
                else
                    qin[j] = __float_as_uint(*xp_f[j]);
            }
        }
    }

    __device__ __forceinline__ void step_and_load()
    {
        if (!any_active) return;
        sp += 16 * kUrtqWarps;
        #pragma unroll
        for (int j = 0; j < kN; ++j)
        {
            if (active[j])
            {
                if constexpr (GU) xp_h[j] += 16 * kUrtqWarps;
                else xp_f[j] += 16 * kUrtqWarps;
            }
        }
        load();
    }

    __device__ __forceinline__ void stage(int lane, float (&q)[ROWS][16]) const
    {
        const int sl = urtq_q_slot(lane & 15);
        const float sv = any_active ? urtq_h2f(static_cast<uint16_t>(s), scale_bf16) : 0.0f;
        #pragma unroll
        for (int j = 0; j < kN; ++j)
        {
            const int i = lane + 32 * j;
            if (i >= ROWS * 16) continue;
            const float in = !active[j] ? 0.0f
                           : GU ? urtq_h2f(static_cast<uint16_t>(qin[j]), x_bf16) : __uint_as_float(qin[j]);
            q[i >> 4][sl] = pqx_bf16_fmul_hw(in, sv);
        }
    }
};

// Compact shared memory for the staged k4 <= 16 MoE decode entry points (64-column groups, overlaid red, no legacy path).
template <int ROWS, int NY>
struct UrtqMoeLoSmem
{
    union
    {
        UrtqStagedSmem<ROWS, 32> st;
        float red[kUrtqWarps][ROWS][kUrtqGroupCols];
    } u;
    float y[NY][ROWS][kUrtqGroupCols];
};

template <int K4, int ROWS, int MAX_CHUNKS, bool GU>
__device__ __forceinline__ void urtq_moe_staged_range(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                                      int tn0, int ntiles, uint4* stage, float (&q_warp)[ROWS][16],
                                                      float (&acc)[ROWS][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, kt1 = E.kp / 16;
    UrtqMoeQSrc<ROWS, GU> qsrc;
    qsrc.init(p, E, slot, warp, kt1, lane);
    urtq_staged_range<K4, ROWS, MAX_CHUNKS>(E.trellis, E.np / 16, tn0, ntiles, 0, kt1, qsrc, stage, q_warp, acc);
}

template <bool GU, int ROWS>
__device__ __forceinline__ void urtq_moe_staged_role(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                                     int g, UrtqMoeSmem& sm, float (&y)[kUrtqMoeRows][kUrtqMoeCols])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = 64 * g, left = (E.np - col0) / 16, ntiles = left < 4 ? (left > 0 ? left : 0) : 4;
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    URTQ_K4_SWITCH(E.k4 * p.rate_factor, (urtq_moe_staged_range<K4, ROWS, 64, GU>(p, E, slot, col0 / 16, ntiles, sm.u.st.tiles[warp],
                                                                 reinterpret_cast<float (&)[ROWS][16]>(sm.u.st.q[warp]), acc)));
    __syncthreads();                                                  // every warp's staging is read: red overlays it
    const int col = 16 * (lane >> 3) + (lane & 7);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        sm.u.red[warp][r][col] = acc[r][0];
        sm.u.red[warp][r][col + 8] = acc[r][1];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < ROWS * 64; i += kUrtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = col0 + cc;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUrtqWarps; ++w) s = pqx_bf16_fadd(s, sm.u.red[w][r][cc]);
        y[r][cc] = n < E.np ? pqx_bf16_fmul(s, urtq_h2f(E.sv[n], E.scale_bf16)) : 0.0f;
    }
    __syncthreads();
}

template <bool GU, int ROWS, int SM_ROWS, int NY>
__device__ __forceinline__ void urtq_moe_lo_role(const UrtqMoeParams& p, const UrtqMoeEntry& E, const int32_t (&slot)[kUrtqMoeRows],
                                                 int g, UrtqMoeLoSmem<SM_ROWS, NY>& sm, float (&y)[SM_ROWS][kUrtqGroupCols])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = 64 * g, left = (E.np - col0) / 16, ntiles = left < 4 ? (left > 0 ? left : 0) : 4;
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    URTQ_K4_SWITCH_LO(E.k4 * p.rate_factor, (urtq_moe_staged_range<K4, ROWS, 32, GU>(p, E, slot, col0 / 16, ntiles, sm.u.st.tiles[warp],
                                                                    reinterpret_cast<float (&)[ROWS][16]>(sm.u.st.q[warp]), acc)));
    __syncthreads();                                                  // every warp's staging is read: red overlays it
    const int col = 16 * (lane >> 3) + (lane & 7);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        sm.u.red[warp][r][col] = acc[r][0];
        sm.u.red[warp][r][col + 8] = acc[r][1];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < ROWS * 64; i += kUrtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = col0 + cc;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUrtqWarps; ++w) s = pqx_bf16_fadd(s, sm.u.red[w][r][cc]);
        y[r][cc] = n < E.np ? pqx_bf16_fmul(s, urtq_h2f(E.sv[n], E.scale_bf16)) : 0.0f;
    }
    __syncthreads();
}

template <int ROWS, int SM_ROWS>
__device__ __forceinline__ void urtq_moe_lo_gu_body(const UrtqMoeParams& p, int e, const int32_t (&slot)[kUrtqMoeRows],
                                                    int g, UrtqMoeLoSmem<SM_ROWS, 2>& sm)
{
    urtq_moe_lo_role<true, ROWS>(p, p.table[e * p.r + 0], slot, g, sm, sm.y[0]);
    if (p.r == 3) urtq_moe_lo_role<true, ROWS>(p, p.table[e * p.r + 1], slot, g, sm, sm.y[1]);
    for (int i = threadIdx.x; i < ROWS * 64; i += kUrtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = 64 * g + cc;
        const int32_t sr = urtq_moe_slot(slot, r);
        if (sr >= 0 && n < p.ia)
            p.act[static_cast<int64_t>(sr) * p.ia + n] = urtq_moe_act(p, sr, n, sm.y[0][r][cc], p.r == 3 ? sm.y[1][r][cc] : 0.0f);
    }
}

template <int ROWS, int SM_ROWS>
__device__ __forceinline__ void urtq_moe_lo_down_body(const UrtqMoeParams& p, int e, const int32_t (&slot)[kUrtqMoeRows],
                                                      int g, UrtqMoeLoSmem<SM_ROWS, 1>& sm)
{
    urtq_moe_lo_role<false, ROWS>(p, p.table[e * p.r + p.r - 1], slot, g, sm, sm.y[0]);
    for (int i = threadIdx.x; i < ROWS * 64; i += kUrtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = 64 * g + cc;
        const int32_t sr = urtq_moe_slot(slot, r);
        if (sr >= 0 && n < p.h) p.y[static_cast<int64_t>(sr) * p.h + n] = sm.y[0][r][cc];
    }
}

// Dedicated direct-slot (M = 1..8 sparse decode) staged k4 <= 16 MoE decode kernels: single-row 5 KB smem and
// 3 blocks/SM (80 regs) on sm_80/86/89/100/120/121a; relax to 2 blocks/SM on Hopper (sm_90 spills 4 B at 3 blocks/SM,
// matching urtq_tile_m) and on HIP — zero spills across all 7 CUDA and 4 ROCm release architectures.
#if PQX_HIP || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900)
#define URTQ_MOE_LO_R1_BOUNDS __launch_bounds__(kUrtqThreads, 2)
#else
#define URTQ_MOE_LO_R1_BOUNDS __launch_bounds__(kUrtqThreads, 3)
#endif
// Blackwell-DC (sm_100) spills 4 B in urtq_moe_down_reduce_lo_r1 at 3 blocks/SM (80 regs) under CUDA 13.0.3;
// relax to 2 blocks/SM on sm_90/sm_100 and HIP only, preserving 3 blocks/SM on sm_80/86/89/120/121a.
#if PQX_HIP || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000))
#define URTQ_MOE_DOWN_REDUCE_LO_R1_BOUNDS __launch_bounds__(kUrtqThreads, 2)
#else
#define URTQ_MOE_DOWN_REDUCE_LO_R1_BOUNDS __launch_bounds__(kUrtqThreads, 3)
#endif

__global__ URTQ_MOE_LO_R1_BOUNDS
void urtq_moe_gu_lo_r1(UrtqMoeParams p)
{
    __shared__ UrtqMoeLoSmem<1, 2> sm;
    const int64_t c = p.chunk_base + blockIdx.y;
    if (c >= static_cast<int64_t>(p.m) * p.topk) return;
    const int e = urtq_moe_local(p, c);
    if (e < 0) return;
    const int32_t slot[kUrtqMoeRows] = {static_cast<int32_t>(c), -1, -1, -1};
    urtq_moe_lo_gu_body<1>(p, e, slot, blockIdx.x, sm);
}

__global__ URTQ_MOE_LO_R1_BOUNDS
void urtq_moe_down_lo_r1(UrtqMoeParams p)
{
    __shared__ UrtqMoeLoSmem<1, 1> sm;
    const int64_t c = p.chunk_base + blockIdx.y;
    if (c >= static_cast<int64_t>(p.m) * p.topk) return;
    const int e = urtq_moe_local(p, c);
    if (e < 0) return;
    const int32_t slot[kUrtqMoeRows] = {static_cast<int32_t>(c), -1, -1, -1};
    urtq_moe_lo_down_body<1>(p, e, slot, blockIdx.x, sm);
}

// Fused direct-slot down + reduce for staged k4 <= 16 decode (grid = (H / 16, M), 256 threads = 4 slot-pairs x 2 warps):
// each 64-thread slot-pair processes one active slot across the exact 8 mod-8 K-tile buckets (b = 0..7) so per-slot y
// and weighted out match urtq_moe_down_lo_r1 + urtq_moe_reduce to 0 ULP, while writing both p.y (oracle/contract) and
// p.out in one launch (zero atomics, stream-reentrant, 6.5 KB smem on CUDA and HIP).
struct UrtqMoeDownReduceSmem
{
    union
    {
        struct
        {
            uint4 tiles[kUrtqWarps][32];                    // 4 KB (1-stage L1-cached register-prefetched loads)
            float q[kUrtqWarps][4][16];                     // 4 sub-buckets of 16 inputs per warp (2 KB)
        } st;
        float red[4][8][16];                               // [slot_pair][bucket 0..7][col 0..15] (2 KB, overlays st)
    } u;
    float round_y[4][16];                                  // 4 slots of current k_base round (256 B)
    float s_w[32];                                         // routing weights for token's topk <= 32 slots
    int32_t s_e[32];                                       // local expert id or -1 per slot
};

template <int K4>
__device__ __forceinline__ void urtq_moe_down_reduce_slot(const UrtqMoeEntry& E, const float* act_row, int tn0,
                                                          int b, uint4* stage, float (&q_sub)[16], float (&acc)[1][2])
{
    const int lane = threadIdx.x & 31, sb = lane >> 3, c = lane & 7;
    const int tiles_k = E.kp / 16, tiles_n = E.np / 16;
    using Chunk = UrtqChunk<K4>;
    constexpr int C = urtq_chunks<K4>;
    const int64_t kstride = static_cast<int64_t>(tiles_n) * C;
    const int64_t step_src = static_cast<int64_t>(8) * kstride;
    const Chunk* const src = reinterpret_cast<const Chunk*>(E.trellis) + static_cast<int64_t>(tn0) * C;
    auto* buf = reinterpret_cast<Chunk*>(stage);
    const uint32_t* const tile0 = reinterpret_cast<const uint32_t*>(buf + sb * 8);
    const bool col_ok = c < C;
    const int sl0 = 4 * (c & 3) + 2 * (c >> 2);            // urtq_q_slot(2 * c); sl0 + 1 == urtq_q_slot(2 * c + 1)
    int64_t src_off = static_cast<int64_t>(b) * kstride + c;
    int64_t k_off = static_cast<int64_t>(16 * b + 2 * c);
    float a0 = 0.0f, a1 = 0.0f;
    uint16_t su0 = 0u, su1 = 0u;
    const auto load_q = [&](int kt, bool has_next)
    {
        if (kt < tiles_k)
        {
            a0 = act_row[k_off];
            a1 = act_row[k_off + 1];
            su0 = E.su[k_off];
            su1 = E.su[k_off + 1];
            if (has_next) k_off += 128;
        }
    };
    const auto stage_q = [&](int kt)
    {
        if (kt < tiles_k)
        {
            q_sub[sl0] = pqx_bf16_fmul_hw(a0, urtq_h2f(su0, E.scale_bf16));
            q_sub[sl0 + 1] = pqx_bf16_fmul_hw(a1, urtq_h2f(su1, E.scale_bf16));
        }
    };
    Chunk pre{};
    if (tiles_k > 0)
    {
        if (b < tiles_k && col_ok) pre = src[src_off];
        const bool has_next = (b + 8) < tiles_k;
        load_q(b, has_next);
        if (has_next) src_off += step_src;
    }
    for (int kt_base = 0; kt_base < tiles_k; kt_base += 8)
    {
        const int kt = kt_base + b;
        buf[lane] = pre;
        stage_q(kt);
        const int nk_base = kt_base + 8;
        if (nk_base < tiles_k)
        {
            const int nk = nk_base + b;
            if (nk < tiles_k && col_ok) pre = src[src_off];
            const bool has_next = (nk + 8) < tiles_k;
            load_q(nk, has_next);
            if (has_next) src_off += step_src;
        }
        pqx_syncwarp();
        if (kt < tiles_k)
        {
            uint32_t v[pqx_span_size<K4>];
            urtq_read_span<K4>(tile0, c, v);
            urtq_gemv_span<K4, 1>(v, reinterpret_cast<const float (&)[1][16]>(q_sub), acc, std::make_integer_sequence<int, 4>{});
        }
        pqx_syncwarp();
    }
}

__global__ URTQ_MOE_DOWN_REDUCE_LO_R1_BOUNDS
void urtq_moe_down_reduce_lo_r1(UrtqMoeParams p)
{
    __shared__ UrtqMoeDownReduceSmem sm;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int sp = warp >> 1, wp = warp & 1, sb = lane >> 3, c = lane & 7;
    const int b = (wp << 2) | sb;                          // exact 8 mod-8 K-tile buckets (0..7)
    const int tn0 = static_cast<int>(blockIdx.x), col0 = 16 * tn0;
    const int64_t t = blockIdx.y;
    if (tid < p.topk)
    {
        const int64_t s = t * p.topk + tid;
        const int e = urtq_moe_local(p, s);
        sm.s_e[tid] = e;
        sm.s_w[tid] = e >= 0 ? urtq_moe_weight(p, s) : 0.0f;
    }
    __syncthreads();
    float out_acc = 0.0f;
    for (int k_base = 0; k_base < p.topk; k_base += 4)
    {
        const int k_sp = k_base + sp;
        const int e_sp = k_sp < p.topk ? sm.s_e[k_sp] : -1;
        float acc[1][2] = {{0.0f, 0.0f}};
        if (e_sp >= 0)
        {
            const UrtqMoeEntry& E = p.table[e_sp * p.r + p.r - 1];
            const float* const act_row = p.act + (t * p.topk + k_sp) * p.ia;
            URTQ_K4_SWITCH_LO(E.k4 * p.rate_factor, (urtq_moe_down_reduce_slot<K4>(E, act_row, tn0, b, sm.u.st.tiles[warp], sm.u.st.q[warp][sb], acc)));
        }
        __syncthreads();                                   // all warps finished sm.u.st; red overlays st
        if (e_sp >= 0)
        {
            sm.u.red[sp][b][c] = acc[0][0];
            sm.u.red[sp][b][c + 8] = acc[0][1];
        }
        __syncthreads();
        if (tid < 64)
        {
            const int r_sp = tid >> 4, col = tid & 15, k = k_base + r_sp;
            if (k < p.topk && sm.s_e[k] >= 0)
            {
                const UrtqMoeEntry& E = p.table[sm.s_e[k] * p.r + p.r - 1];
                float s = 0.0f;
                #pragma unroll
                for (int bb = 0; bb < 8; ++bb) s = pqx_bf16_fadd(s, sm.u.red[r_sp][bb][col]);
                const float yv = pqx_bf16_fmul(s, urtq_h2f(E.sv[col0 + col], E.scale_bf16));
                p.y[(t * p.topk + k) * p.h + col0 + col] = yv;
                sm.round_y[r_sp][col] = yv;
            }
        }
        __syncthreads();
        if (tid < 16)
        {
            #pragma unroll
            for (int r_sp = 0; r_sp < 4; ++r_sp)
            {
                const int k = k_base + r_sp;
                if (k < p.topk && sm.s_e[k] >= 0)
                    out_acc = pqx_bf16_fadd(out_acc, pqx_moe_term(p.reference, sm.s_w[k], sm.round_y[r_sp][tid]));
            }
        }
        if (k_base + 4 < p.topk) __syncthreads();
    }
    if (tid < 16)
        urtq_store_f32(p.out, t * p.h + col0 + tid, out_acc, nullptr, 0, p.out_fmt);
}

// Multi-row staged k4 <= 16 MoE decode kernels (no legacy 128-col or k4 > 16 paths).
__global__ URTQ_MOE_F32_BOUNDS
void urtq_moe_gu_lo(UrtqMoeParams p)
{
    __shared__ UrtqMoeLoSmem<kUrtqMoeRows, 2> sm;
    int e;
    int32_t slot[kUrtqMoeRows];
    if (!urtq_moe_chunk(p, p.chunk_base + blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    if (slot[1] < 0) urtq_moe_lo_gu_body<1>(p, e, slot, g, sm);
    else if (slot[2] < 0) urtq_moe_lo_gu_body<2>(p, e, slot, g, sm);
    else urtq_moe_lo_gu_body<kUrtqMoeRows>(p, e, slot, g, sm);
}

__global__ URTQ_MOE_F32_BOUNDS
void urtq_moe_down_lo(UrtqMoeParams p)
{
    __shared__ UrtqMoeLoSmem<kUrtqMoeRows, 1> sm;
    int e;
    int32_t slot[kUrtqMoeRows];
    if (!urtq_moe_chunk(p, p.chunk_base + blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    if (slot[1] < 0) urtq_moe_lo_down_body<1>(p, e, slot, g, sm);
    else if (slot[2] < 0) urtq_moe_lo_down_body<2>(p, e, slot, g, sm);
    else urtq_moe_lo_down_body<kUrtqMoeRows>(p, e, slot, g, sm);
}

template <int ROWS>
__device__ __forceinline__ void urtq_moe_staged_gu(const UrtqMoeParams& p, int e, const int32_t (&slot)[kUrtqMoeRows], int g, UrtqMoeSmem& sm)
{
    urtq_moe_staged_role<true, ROWS>(p, p.table[e * p.r + 0], slot, g, sm, sm.y[0]);
    if (p.r == 3) urtq_moe_staged_role<true, ROWS>(p, p.table[e * p.r + 1], slot, g, sm, sm.y[1]);
    for (int i = threadIdx.x; i < ROWS * 64; i += kUrtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = 64 * g + cc;
        const int32_t sr = urtq_moe_slot(slot, r);
        if (sr >= 0 && n < p.ia) p.act[static_cast<int64_t>(sr) * p.ia + n] = urtq_moe_act(p, sr, n, sm.y[0][r][cc], p.r == 3 ? sm.y[1][r][cc] : 0.0f);
    }
}

template <int ROWS>
__device__ __forceinline__ void urtq_moe_staged_down(const UrtqMoeParams& p, int e, const int32_t (&slot)[kUrtqMoeRows], int g, UrtqMoeSmem& sm)
{
    urtq_moe_staged_role<false, ROWS>(p, p.table[e * p.r + p.r - 1], slot, g, sm, sm.y[0]);
    for (int i = threadIdx.x; i < ROWS * 64; i += kUrtqThreads)
    {
        const int r = i / 64, cc = i % 64, n = 64 * g + cc;
        const int32_t sr = urtq_moe_slot(slot, r);
        if (sr >= 0 && n < p.h) p.y[static_cast<int64_t>(sr) * p.h + n] = sm.y[0][r][cc];
    }
}

__global__ URTQ_MOE_F32_BOUNDS
void urtq_moe_gu(UrtqMoeParams p)
{
    __shared__ UrtqMoeSmem sm;
    int e;
    int32_t slot[kUrtqMoeRows];
    if (!urtq_moe_chunk(p, p.chunk_base + blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    if (p.staged)
    {
        if (slot[1] < 0) urtq_moe_staged_gu<1>(p, e, slot, g, sm);
        else if (slot[2] < 0) urtq_moe_staged_gu<2>(p, e, slot, g, sm);   // a chunk of 2 slots: half the FMAs and q of 4
        else urtq_moe_staged_gu<kUrtqMoeRows>(p, e, slot, g, sm);
        return;
    }
    if (slot[1] < 0)                                                // one slot (decode over many experts): one row
    {
        urtq_moe_role<true, 1>(p, p.table[e * p.r + 0], slot, g, p.h, sm, sm.y[0]);
        if (p.r == 3) urtq_moe_role<true, 1>(p, p.table[e * p.r + 1], slot, g, p.h, sm, sm.y[1]);
    }
    else
    {
        urtq_moe_role<true, kUrtqMoeRows>(p, p.table[e * p.r + 0], slot, g, p.h, sm, sm.y[0]);
        if (p.r == 3) urtq_moe_role<true, kUrtqMoeRows>(p, p.table[e * p.r + 1], slot, g, p.h, sm, sm.y[1]);
    }
    for (int i = threadIdx.x; i < kUrtqMoeRows * kUrtqMoeCols; i += kUrtqThreads)
    {
        const int r = i / kUrtqMoeCols, col = i % kUrtqMoeCols, n = kUrtqMoeCols * g + col;
        const int32_t sr = urtq_moe_slot(slot, r);
        if (sr < 0 || n >= p.ia) continue;
        p.act[static_cast<int64_t>(sr) * p.ia + n] = urtq_moe_act(p, sr, n, sm.y[0][r][col], p.r == 3 ? sm.y[1][r][col] : 0.0f);
    }
}

__global__ URTQ_MOE_F32_BOUNDS
void urtq_moe_down(UrtqMoeParams p)
{
    __shared__ UrtqMoeSmem sm;
    int e;
    int32_t slot[kUrtqMoeRows];
    if (!urtq_moe_chunk(p, p.chunk_base + blockIdx.y, e, slot)) return;
    const int g = blockIdx.x;
    if (p.staged)
    {
        if (slot[1] < 0) urtq_moe_staged_down<1>(p, e, slot, g, sm);
        else if (slot[2] < 0) urtq_moe_staged_down<2>(p, e, slot, g, sm);   // a chunk of 2 slots: half the FMAs and q of 4
        else urtq_moe_staged_down<kUrtqMoeRows>(p, e, slot, g, sm);
        return;
    }
    if (slot[1] < 0) urtq_moe_role<false, 1>(p, p.table[e * p.r + p.r - 1], slot, g, p.i, sm, sm.y[0]);
    else urtq_moe_role<false, kUrtqMoeRows>(p, p.table[e * p.r + p.r - 1], slot, g, p.i, sm, sm.y[0]);
    for (int i = threadIdx.x; i < kUrtqMoeRows * kUrtqMoeCols; i += kUrtqThreads)
    {
        const int r = i / kUrtqMoeCols, col = i % kUrtqMoeCols, n = kUrtqMoeCols * g + col;
        const int32_t sr = urtq_moe_slot(slot, r);
        if (sr >= 0 && n < p.h) p.y[static_cast<int64_t>(sr) * p.h + n] = sm.y[0][r][col];
    }
}

// Block (x, y): token y, 64 columns per block (grid-stride in x). Each token's topk slots are decided once in shared
// memory (s_on, s_w) so the per-column loop has zero 64-bit div/mod and skips inactive slots block-uniformly while
// keeping wide SM spread at M = 1 (e.g. 32 blocks for H = 2048).
constexpr int kUrtqMoeReduceThreads = 64;

__global__ __launch_bounds__(kUrtqMoeReduceThreads)
void urtq_moe_reduce(UrtqMoeParams p)
{
    __shared__ float s_w[32];                       // topk <= 32 <= kUrtqMoeReduceThreads
    __shared__ int32_t s_on[32];
    const int64_t t = blockIdx.y;
    if (threadIdx.x < p.topk)
    {
        const int64_t s = t * p.topk + threadIdx.x;
        const bool on = urtq_moe_local(p, s) >= 0;
        s_on[threadIdx.x] = on;
        s_w[threadIdx.x] = on ? urtq_moe_weight(p, s) : 0.0f;
    }
    __syncthreads();
    const float* yt = p.y + t * p.topk * p.h;
    for (int64_t n = static_cast<int64_t>(blockIdx.x) * kUrtqMoeReduceThreads + threadIdx.x;
         n < p.h; n += static_cast<int64_t>(gridDim.x) * kUrtqMoeReduceThreads)
    {
        float acc = 0.0f;
        #pragma unroll 4
        for (int k = 0; k < p.topk; ++k)
            if (s_on[k])
                acc = pqx_bf16_fadd(acc, pqx_moe_term(p.reference, s_w[k], yt[k * static_cast<int64_t>(p.h) + n]));
        urtq_store_f32(p.out, t * p.h + n, acc, nullptr, 0, p.out_fmt);
    }
}

// ---------------------------------------------------------------- mode H16 prefill (M > kUrtqMGemv)
// Row exponents: stage 0 (gu) writes ex[s][j] for role j (gate, up) from x; stage 1 (down) writes ex[s][0] from act.
// A = max |q'| over the inputs of the role, q' = RN32(in * su) after the input had128 of a legacy role; e = 0 if A == 0
// or A is not finite, else floor(log2 A) - 13. One block per slot; an inactive slot reads nothing.
constexpr int kUrtqMoeMmaRows = 32;

// Mode H16 row exponents of slot blockIdx.x and role blockIdx.y (stage 0: gate/up role j -> ex[2 s + j]; stage 1:
// down -> ex[2 s]): e = floor(log2 max |q|) - 13 over q = RN32(in * su) (after had128 for an input-rotated leaf),
// in = the token row of x (gate/up) or the slot row of act (down); 0 for a zero or nonfinite row
__global__ __launch_bounds__(kUrtqThreads, 2)
void urtq_moe_rowexp(UrtqMoeParams p)
{
    __shared__ uint32_t s_max[kUrtqWarps], s_bad[kUrtqWarps];
    __shared__ int s_e;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, j = blockIdx.y;
    const bool gu = p.stage == 0;
    const bool layer_su = gu && p.shared_su_mode == 2;
    const int64_t idx = blockIdx.x;
    int l = 0;
    if (layer_su)
    {
        bool any = false;
        for (int k = 0; k < p.topk; ++k) any |= (urtq_moe_local(p, idx * p.topk + k) >= 0);
        if (!any) return;
    }
    else
    {
        l = urtq_moe_local(p, idx);
        if (l < 0) return;
    }
    const UrtqMoeEntry& E = p.table[l * p.r + (gu ? j : p.r - 1)];
    const int64_t kp = E.kp, klog = gu ? p.h : p.i;
    const uint16_t* su = E.su;
    const int sdt = E.scale_bf16, rot = E.rot & 1;
    const uint16_t* xh = static_cast<const uint16_t*>(p.x)
                       + (layer_su ? idx : static_cast<int64_t>(static_cast<int32_t>(idx) / p.topk)) * p.h;
    const float* xa = p.act + idx * p.ia;
    uint32_t amax = 0u, bad = 0u;
    for (int64_t kb = warp; kb < (kp + 127) / 128; kb += kUrtqWarps)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int64_t k = 128 * kb + 4 * lane + i;
            const float in = k >= klog ? 0.0f : gu ? urtq_h2f(xh[k], p.x_bf16) : xa[k];
            v[i] = k < kp ? pqx_bf16_fmul_hw(in, urtq_h2f(su[k], sdt)) : 0.0f;
        }
        if (rot) urtq_had128(v, lane);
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
        for (int w = 1; w < kUrtqWarps; ++w) { amax = s_max[w] > amax ? s_max[w] : amax; bad |= s_bad[w]; }
        s_e = (bad || amax == 0u) ? 0 : urtq_floor_log2(amax) - 13;
        p.ex[2 * idx + j] = s_e;
    }
    __syncthreads();
    // The FP16 operands a = RN16(q' * 2^-e) of the role (the scale as two normal powers of two, exact), written once for
    // every column group of the MMA
    const int e = s_e, e1 = -e < 127 ? -e : 127;
    const float s1 = urtq_pow2(e1), s2 = urtq_pow2(-e - e1);
    uint16_t* ar = p.a16 + (!gu ? idx * p.ia
                          : p.shared_su_mode == 0 ? (idx * (p.r - 1) + j) * p.hp
                          : idx * p.hp);
    for (int64_t kb = warp; kb < (kp + 127) / 128; kb += kUrtqWarps)
    {
        float v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int64_t k = 128 * kb + 4 * lane + i;
            const float in = k >= klog ? 0.0f : gu ? urtq_h2f(xh[k], p.x_bf16) : xa[k];
            v[i] = k < kp ? pqx_bf16_fmul_hw(in, urtq_h2f(su[k], sdt)) : 0.0f;
        }
        if (rot) urtq_had128(v, lane);
        uint32_t h[2] = {0u, 0u};
        #pragma unroll
        for (int i = 0; i < 4; ++i)
            h[i >> 1] |= static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pqx_bf16_fmul_hw(pqx_bf16_fmul_hw(v[i], s1), s2)))) << (16 * (i & 1));
        if (128 * kb + 4 * lane < kp) *reinterpret_cast<uint2*>(ar + 128 * kb + 4 * lane) = make_uint2(h[0], h[1]);
    }
}

// MMA block: 32 slots of one expert x 128 columns of one role. Warp w owns n tile w and both m tiles over all K, so each
// output sums its 16-k MMA steps in ascending k from 0 (as the shared-B kernel before: act and y keep their bytes). Per
// k step of 64 the block stages the A rows of urtq_moe_rowexp and the words of its 32 tiles (4 k x 8 n) in shared memory;
// each lane decodes its B fragment from the words into registers. CUDA: a cp.async ring of 3 steps; HIP: registers one
// step ahead, two buffers. One barrier per k step.
constexpr int kUrtqMoeMmaStages = PQX_HIP ? 2 : 3;

struct UrtqMoeMmaStep
{
    __half a[kUrtqMoeMmaRows][kUrtqMmaLd];           // RN16(q' * 2^-e) of the step, [row][k]
    uint4 tw[32 * 16];                              // tile (k tile ks, n tile nt) at byte (8 ks + nt) * 8 * K4 (k4 <= 32)
};

union UrtqMoeMmaSmem
{
    UrtqMoeMmaStep st[kUrtqMoeMmaStages];
    float y[kUrtqMoeMmaRows][kUrtqMoeCols];          // a legacy output had128: the FP32 sums of the role (after the K loop)
};

// Lane constants of the B fragment: CUDA the m16n8k16 lane meta (and its class-B half); HIP the 4 window pairs of the
// gfx12 WMMA B operand (lane L: column L % 16, k rows 8 (L / 16) .. + 7)
template <int K4>
__device__ __forceinline__ void urtq_moe_frag_meta(int lane, uint32_t (&fm)[4])
{
#if PQX_HIP
    #pragma unroll
    for (int j = 0; j < 4; ++j)
        fm[j] = pqx_pair_meta_k4(K4, urtq_hip_wmma_b_stream_pos(lane, j));
#else
    fm[0] = pqx_lane_meta_k4<K4>(lane);
    fm[1] = K4 >= 28 ? pqx_lane_meta_k4<K4>(lane, 3) : 0u;
    fm[2] = fm[3] = 0u;
#endif
}

// The FP16 pair of windows w0 (low half) and w1: the urtq1_cubic codewords, or RN16 of the legacy mul1 weights
template <bool URTQ>
__device__ __forceinline__ uint32_t urtq_moe_h2(uint32_t w0, uint32_t w1)
{
    if constexpr (URTQ) return urtq_h2bits(urtq_cw2(w0, w1));
    else return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(urtq_mul1_w(w0)))) |
           (static_cast<uint32_t>(__half_as_ushort(__float2half_rn(urtq_mul1_w(w1)))) << 16);
}

// The B fragment of a lane from the words of one tile: CUDA b0, b1 of n8 half 0, then of half 1; HIP the WMMA B operand
template <int K4, bool URTQ>
__device__ __forceinline__ void urtq_moe_frag(const uint32_t* tile, const uint32_t (&fm)[4], uint32_t (&b)[4])
{
#if PQX_HIP
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        uint32_t wa, wb;
        pqx_pair_k4(tile, fm[j], wa, wb);
        b[j] = urtq_moe_h2<URTQ>(wa, wb);
    }
#else
    uint32_t w[8];
    PqxLaneWords<K4> words;
    pqx_load_k4<K4>(tile, fm[0], fm[1], words);
    pqx_words_k4<K4>(words, fm[0], w, fm[1]);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = urtq_moe_h2<URTQ>(w[2 * i], w[2 * i + 1]);
#endif
}

// acc[m] += A (rows 16 m .., k 16 ks ..) * B (the warp's n tile), for both m tiles
__device__ __forceinline__ void urtq_moe_mma2(const __half (&a)[kUrtqMoeMmaRows][kUrtqMmaLd], int ks, int lane, const uint32_t (&b)[4],
                                              float (&acc)[2][8])
{
#if PQX_HIP
#if defined(__GFX11__)
    // RDNA 3 / 3.5 (gfx11): lanes 0..15 hold k = 0..7 and lanes 16..31 hold k = 8..15 for column lane & 15.
    // Exchange across half-waves (warp-uniform active mask) to form the full half16 B operand.
    uint32_t peer[4], b16[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) peer[j] = pqx_shfl_xor(b[j], 16);
    urtq_gfx11_combine_b16(lane, b, peer, b16);
    pqx_v16h bv;
    __builtin_memcpy(&bv, b16, sizeof bv);
    #pragma unroll
    for (int m = 0; m < 2; ++m)
    {
        // kUrtqMmaLd = 72 halves (144 B): load two 16 B aligned uint4s to avoid misaligned 32 B vector load.
        const uint4* ap = reinterpret_cast<const uint4*>(&a[urtq_gfx11_a_row(m, lane)][urtq_gfx11_a_col(ks)]);
        const uint4 a2[2] = { ap[0], ap[1] };
        pqx_v16h av;
        __builtin_memcpy(&av, a2, sizeof av);
        pqx_v8f c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = acc[m][i];
        c = pqx_wmma_f16(av, bv, c);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = c[i];
    }
#else
    pqx_v8h bv;
    __builtin_memcpy(&bv, b, sizeof bv);
    #pragma unroll
    for (int m = 0; m < 2; ++m)
    {
        const pqx_v8h av = *reinterpret_cast<const pqx_v8h*>(&a[16 * m + (lane & 15)][16 * ks + 8 * (lane >> 4)]);
        pqx_v8f c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = acc[m][i];
        c = pqx_wmma_f16(av, bv, c);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = c[i];
    }
#endif
#else
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int m = 0; m < 2; ++m)
    {
        const uint32_t* a_lo = reinterpret_cast<const uint32_t*>(&a[16 * m + g][16 * ks + 2 * t]);
        const uint32_t* a_hi = reinterpret_cast<const uint32_t*>(&a[16 * m + g + 8][16 * ks + 2 * t]);
        const uint32_t a0 = a_lo[0], a1 = a_hi[0], a2 = a_lo[4], a3 = a_hi[4];
        pqx_mma_m16n8k16_f32(acc[m][0], acc[m][1], acc[m][2], acc[m][3], a0, a1, a2, a3, b[0], b[1]);
        pqx_mma_m16n8k16_f32(acc[m][4], acc[m][5], acc[m][6], acc[m][7], a0, a1, a2, a3, b[2], b[3]);
    }
#endif
}

// The operands of k step j: thread t stages A row t / 8, k 64 j + 8 (t % 8) .. + 7 (zero past the chunk or Kp) and the
// word chunks t, t + 256 of the step's 4 k rows of the group's tiles (zero past K or the group).
template<int K4>
struct UrtqMoeMmaSrc
{
    const uint16_t* arow;                           // the A row that the thread stages, or null
    const UrtqChunk<K4>* words;
    int64_t krow;
    int kp, wcols, tiles_k;
};

template <int K4>
__device__ __forceinline__ bool urtq_moe_mma_word_ok(const UrtqMoeMmaSrc<K4>& s, int j, int idx, int64_t& at)
{
    const int ks = idx / (8 * urtq_chunks<K4>), i = idx % (8 * urtq_chunks<K4>), kt = 4 * j + ks;
    at = kt * s.krow + i;
    return idx < 32 * urtq_chunks<K4> && kt < s.tiles_k && i < s.wcols;
}

#if !PQX_HIP
template <int K4>
__device__ __forceinline__ void urtq_moe_mma_issue(const UrtqMoeMmaSrc<K4>& s, int j, UrtqMoeMmaStep& st)
{
    const int ac = 8 * (threadIdx.x & 7), k = 64 * j + ac;
    #pragma unroll
    for (int it = 0; it < (32 * urtq_chunks<K4> + kUrtqThreads - 1) / kUrtqThreads; ++it)
    {
        const int idx = static_cast<int>(threadIdx.x) + kUrtqThreads * it;
        int64_t at;
        const bool ok = urtq_moe_mma_word_ok<K4>(s, j, idx, at);
        if (idx < 32 * urtq_chunks<K4>)
            urtq_copy_chunk<K4>(reinterpret_cast<UrtqChunk<K4>*>(st.tw) + idx, s.words + (ok ? at : 0), ok);
    }
    const bool aok = s.arow != nullptr && k < s.kp;
    pqx_cp16z(&st.a[threadIdx.x >> 3][ac], aok ? static_cast<const void*>(s.arow + k) : static_cast<const void*>(s.words), aok);
}
#else
template <int K4>
__device__ __forceinline__ void urtq_moe_mma_fetch(const UrtqMoeMmaSrc<K4>& s, int j, uint4& ra, UrtqChunk<K4>& rw0, UrtqChunk<K4>& rw1)
{
    const int k = 64 * j + 8 * (threadIdx.x & 7);
    ra = s.arow != nullptr && k < s.kp ? *reinterpret_cast<const uint4*>(s.arow + k) : make_uint4(0u, 0u, 0u, 0u);
    int64_t at;
    rw0 = urtq_moe_mma_word_ok<K4>(s, j, threadIdx.x, at) ? s.words[at] : UrtqChunk<K4>{};
    rw1 = UrtqChunk<K4>{};
    if constexpr (32 * urtq_chunks<K4> > kUrtqThreads)
        rw1 = urtq_moe_mma_word_ok<K4>(s, j, threadIdx.x + kUrtqThreads, at) ? s.words[at] : UrtqChunk<K4>{};
}

template <int K4>
__device__ __forceinline__ void urtq_moe_mma_put(UrtqMoeMmaStep& st, const uint4& ra, const UrtqChunk<K4>& rw0, const UrtqChunk<K4>& rw1)
{
    *reinterpret_cast<uint4*>(&st.a[threadIdx.x >> 3][8 * (threadIdx.x & 7)]) = ra;
    reinterpret_cast<UrtqChunk<K4>*>(st.tw)[threadIdx.x] = rw0;
    if constexpr (32 * urtq_chunks<K4> > kUrtqThreads) reinterpret_cast<UrtqChunk<K4>*>(st.tw)[threadIdx.x + kUrtqThreads] = rw1;
}
#endif

// The MMAs of k step j (k tiles 4 j .. 4 j + 3) of the warp's n tile from staged step st
template <int K4, bool URTQ>
__device__ __forceinline__ void urtq_moe_mma_step(const UrtqMoeMmaStep& st, const uint32_t (&fm)[4], int j, int tiles_k, int lane,
                                                  float (&acc)[2][8])
{
    const int warp = threadIdx.x >> 5;
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks)
    {
        if (4 * j + ks < tiles_k)
        {
            uint32_t b[4];
            urtq_moe_frag<K4, URTQ>(reinterpret_cast<const uint32_t*>(st.tw) + (8 * ks + warp) * 2 * K4, fm, b);
            urtq_moe_mma2(st.a, ks, lane, b, acc);
        }
    }
}

// acc += the role's FP32 MMA sums over all K for the block's rows and the warp's n tile
template <int K4, bool URTQ>
__device__ __forceinline__ void urtq_moe_mma_kloop(const UrtqMoeEntry& E, const uint16_t* arow, int g, UrtqMoeMmaSmem& sm, float (&acc)[2][8])
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int tiles_n = E.np / 16, tn0 = 8 * g, steps = (E.kp / 16 + 3) / 4;
    const bool live = tn0 + warp < tiles_n;         // the warp's n tile exists (block-uniform barriers below)
    UrtqMoeMmaSrc<K4> s;
    s.arow = arow;
    s.words = reinterpret_cast<const UrtqChunk<K4>*>(E.trellis) + static_cast<int64_t>(tn0) * urtq_chunks<K4>;
    s.krow = static_cast<int64_t>(tiles_n) * urtq_chunks<K4>;
    s.kp = E.kp;
    s.wcols = (tiles_n - tn0 < 8 ? tiles_n - tn0 : 8) * urtq_chunks<K4>;
    s.tiles_k = E.kp / 16;
    uint32_t fm[4];
    urtq_moe_frag_meta<K4>(lane, fm);
#if !PQX_HIP
    constexpr int S = kUrtqMoeMmaStages;
    #pragma unroll
    for (int j = 0; j < S - 1; ++j)
    {
        if (j < steps) urtq_moe_mma_issue<K4>(s, j, sm.st[j]);
        pqx_cp_commit();
    }
    for (int j = 0; j < steps; ++j)
    {
        pqx_cp_wait<S - 2>();                       // this thread's copies of step j have landed
        __syncthreads();                            // everyone's; the slot of step j - 1 is read
        if (j + S - 1 < steps) urtq_moe_mma_issue<K4>(s, j + S - 1, sm.st[(j + S - 1) % S]);
        pqx_cp_commit();                            // one group per step keeps the wait count
        if (live) urtq_moe_mma_step<K4, URTQ>(sm.st[j % S], fm, j, s.tiles_k, lane, acc);
    }
    pqx_cp_wait<0>();
    __syncthreads();                                // the ring is free for the next role or the epilogue
#else
    uint4 ra;
    UrtqChunk<K4> rw0, rw1;
    urtq_moe_mma_fetch<K4>(s, 0, ra, rw0, rw1);
    urtq_moe_mma_put<K4>(sm.st[0], ra, rw0, rw1);
    __syncthreads();
    for (int j = 0; j < steps; ++j)
    {
        const bool more = j + 1 < steps;
        if (more) urtq_moe_mma_fetch<K4>(s, j + 1, ra, rw0, rw1);
        if (live) urtq_moe_mma_step<K4, URTQ>(sm.st[j & 1], fm, j, s.tiles_k, lane, acc);
        if (more) urtq_moe_mma_put<K4>(sm.st[(j + 1) & 1], ra, rw0, rw1);
        __syncthreads();                            // the next buffer is staged; this one is read
    }
#endif
}

__device__ __forceinline__ void urtq_moe_mma_role(const UrtqMoeParams& p, const UrtqMoeEntry& E, const uint16_t* arow, int g, UrtqMoeMmaSmem& sm, float (&acc)[2][8])
{
    if (E.codec) { URTQ_K4_SWITCH(E.k4 * p.rate_factor, (urtq_moe_mma_kloop<K4, true>(E, arow, g, sm, acc))); }
    else { URTQ_K4_LEGACY(E.k4 * p.rate_factor, (urtq_moe_mma_kloop<K4, false>(E, arow, g, sm, acc))); }
}

// acc (the lane's FP32 sums) -> the role output RN32(ldexp(FP64(sum) * FP64(sv), e)) of each element, 0 past Np; a
// legacy output had128 first transposes the sums through shared memory (warp per row, 128 columns)
__device__ __forceinline__ void urtq_moe_mma_out(const UrtqMoeEntry& E, int g, const int32_t (&s_e)[kUrtqMoeMmaRows], UrtqMoeMmaSmem& sm,
                                                 float (&acc)[2][8])
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (E.rot & 2)                                  // block-uniform; legacy Np is 128-padded, so every n tile is live
    {
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int r, c;
                urtq_acc_pos(lane, i, r, c);
                sm.y[16 * m + r][16 * warp + c] = acc[m][i];
            }
        __syncthreads();
        for (int rr = warp; rr < kUrtqMoeMmaRows; rr += kUrtqWarps)
        {
            float v[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v[i] = sm.y[rr][4 * lane + i];
            urtq_had128(v, lane);
            #pragma unroll
            for (int i = 0; i < 4; ++i) sm.y[rr][4 * lane + i] = v[i];
        }
        __syncthreads();
        #pragma unroll
        for (int m = 0; m < 2; ++m)
            #pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int r, c;
                urtq_acc_pos(lane, i, r, c);
                acc[m][i] = sm.y[16 * m + r][16 * warp + c];
            }
        __syncthreads();                            // y is read before the ring is staged again
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int r, c;
            urtq_acc_pos(lane, i, r, c);
            const int64_t n = kUrtqMoeCols * static_cast<int64_t>(g) + 16 * warp + c;
            acc[m][i] = n < E.np ? pqx_d2f_rn(ldexp(static_cast<double>(acc[m][i]) * static_cast<double>(urtq_h2f(E.sv[n], E.scale_bf16)),
                                                    s_e[16 * m + r])) : 0.0f;
        }
}

// The chunk's slots and row exponents in shared memory (role j of the exponents: column j of ex); false past the work
template <int NE>
__device__ __forceinline__ bool urtq_moe_mma_rows(const UrtqMoeParams& p, int& e, int& cnt, int32_t (&s_slot)[kUrtqMoeMmaRows],
                                                  int32_t (&s_e)[NE][kUrtqMoeMmaRows])
{
    int64_t beg;
    if (!urtq_moe_find<kUrtqMoeMmaRows>(p, p.chunk_base + blockIdx.y, e, beg, cnt)) return false;
    if (threadIdx.x < kUrtqMoeMmaRows)
    {
        const int r = threadIdx.x;
        const int32_t s = r < cnt ? p.sorted[beg + r] : -1;
        s_slot[r] = s;
        if constexpr (NE == 2)
        {
            if (p.shared_su_mode == 2)
            {
                const int32_t ev = s >= 0 ? p.ex[2 * static_cast<int64_t>(s / p.topk)] : 0;
                s_e[0][r] = ev;
                s_e[1][r] = ev;
            }
            else if (p.shared_su_mode == 1)
            {
                const int32_t ev = s >= 0 ? p.ex[2 * static_cast<int64_t>(s)] : 0;
                s_e[0][r] = ev;
                s_e[1][r] = ev;
            }
            else
            {
                const int nroles = p.r - 1;
                #pragma unroll
                for (int j = 0; j < 2; ++j) s_e[j][r] = (s >= 0 && j < nroles) ? p.ex[2 * static_cast<int64_t>(s) + j] : 0;
            }
        }
        else
        {
            s_e[0][r] = s >= 0 ? p.ex[2 * static_cast<int64_t>(s)] : 0;
        }
    }
    __syncthreads();
    return true;
}

// Gate, then up, of 32 sorted slots of one expert; the gate result stays in registers and the activation writes act
// once (zeros from I to Ia)
__global__ __launch_bounds__(kUrtqThreads, 2)
void urtq_moe_gu_mma(UrtqMoeParams p)
{
    __shared__ UrtqMoeMmaSmem sm;
    __shared__ int32_t s_slot[kUrtqMoeMmaRows], s_e[2][kUrtqMoeMmaRows];
    int e, cnt;
    if (!urtq_moe_mma_rows<2>(p, e, cnt, s_slot, s_e)) return;
    const int g = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int32_t srow = s_slot[threadIdx.x >> 3];  // the slot of this thread's A row
    const int64_t ag = srow >= 0 ? (p.shared_su_mode == 2 ? static_cast<int64_t>(srow / p.topk) * p.hp
                                  : p.shared_su_mode == 1 ? static_cast<int64_t>(srow) * p.hp
                                  : static_cast<int64_t>(srow) * (p.r - 1) * p.hp) : 0;
    const int64_t au = srow >= 0 ? (p.shared_su_mode == 0 ? ag + p.hp : ag) : 0;
    float yg[2][8] = {}, yu[2][8] = {};
    const UrtqMoeEntry& Eg = p.table[e * p.r];
    urtq_moe_mma_role(p, Eg, srow >= 0 ? p.a16 + ag : nullptr, g, sm, yg);
    urtq_moe_mma_out(Eg, g, s_e[0], sm, yg);
    if (p.r == 3)
    {
        const UrtqMoeEntry& Eu = p.table[e * p.r + 1];
        urtq_moe_mma_role(p, Eu, srow >= 0 ? p.a16 + au : nullptr, g, sm, yu);
        urtq_moe_mma_out(Eu, g, s_e[1], sm, yu);
    }
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int r, c;
            urtq_acc_pos(lane, i, r, c);
            const int row = 16 * m + r;
            const int n = kUrtqMoeCols * g + 16 * warp + c;
            if (row < cnt && n < p.ia) p.act[static_cast<int64_t>(s_slot[row]) * p.ia + n] = urtq_moe_act(p, s_slot[row], n, yg[m][i], yu[m][i]);
        }
}

// Down for 32 sorted slots of one expert: y [S, H] FP32, unreduced
__global__ __launch_bounds__(kUrtqThreads, 2)
void urtq_moe_down_mma(UrtqMoeParams p)
{
    __shared__ UrtqMoeMmaSmem sm;
    __shared__ int32_t s_slot[kUrtqMoeMmaRows], s_e[1][kUrtqMoeMmaRows];
    int e, cnt;
    if (!urtq_moe_mma_rows<1>(p, e, cnt, s_slot, s_e)) return;
    const int g = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int32_t srow = s_slot[threadIdx.x >> 3];
    float y[2][8] = {};
    const UrtqMoeEntry& Ed = p.table[e * p.r + p.r - 1];
    urtq_moe_mma_role(p, Ed, srow >= 0 ? p.a16 + static_cast<int64_t>(srow) * p.ia : nullptr, g, sm, y);
    urtq_moe_mma_out(Ed, g, s_e[0], sm, y);
    #pragma unroll
    for (int m = 0; m < 2; ++m)
        #pragma unroll
        for (int i = 0; i < 8; ++i)
        {
            int r, c;
            urtq_acc_pos(lane, i, r, c);
            const int row = 16 * m + r;
            const int64_t n = kUrtqMoeCols * static_cast<int64_t>(g) + 16 * warp + c;
            if (row < cnt && n < p.h) p.y[static_cast<int64_t>(s_slot[row]) * p.h + n] = y[m][i];
        }
}
