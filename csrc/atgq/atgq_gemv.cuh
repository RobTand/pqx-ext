#pragma once

// SPDX-License-Identifier: MIT
// Kernels A/B of pqx_ext._atgq: mode F32 GEMV for M = 1..4 rows over 1..4 stacked leaves of one input, with the
// stateless two-pass split-K (partials + atgq_splitk_reduce) and the fused sv, cast and bias epilogue.
// A block serves one 64-column group (4 tiles) of one leaf, one k slice and ROWS rows; its 8 warps take every 8th
// k tile. Lane l: tile l >> 3 of the group, columns c = l & 7 and c + 8, all 16 k rows (mma lanes 4c .. 4c + 3).
// Per k tile a warp stages q = RN32(x * su) of its 16 k rows in shared memory and the 4 tiles' words (16 B loads,
// the next tile prefetched in registers). The block sums its warps in a fixed order: no atomics.

#include "atgq/atgq_columns.cuh"

template <int ROWS>
struct AtgqGemvSmem
{
    uint4 tiles[kAtgqWarps][64];                    // 4 tiles of at most 16 uint4 (k2 <= 16)
    float q[kAtgqWarps][ROWS][16];
    float red[kAtgqWarps][ROWS][kAtgqGroupCols];
};

// The k tiles [beg, end) of slice z of ksplit
__device__ __forceinline__ void atgq_slice(int tiles_k, int z, int ksplit, int& beg, int& end)
{
    beg = static_cast<int>(static_cast<int64_t>(tiles_k) * z / ksplit);
    end = static_cast<int>(static_cast<int64_t>(tiles_k) * (z + 1) / ksplit);
}

// q of k tile kt for the rows of the block, one value per lane and row block of 32
template <int ROWS>
__device__ __forceinline__ void atgq_stage_q(const AtgqLinearParams& p, const AtgqLeaf& L, int row0, int kt, int lane,
                                             float (&q)[ROWS][16])
{
    #pragma unroll
    for (int i = lane; i < ROWS * 16; i += 32)
    {
        const int r = i >> 4, k = 16 * kt + (i & 15);
        float v = 0.0f;
        if (row0 + r < p.m)
            v = pqx_bf16_fmul(atgq_h2f(p.x[static_cast<int64_t>(row0 + r) * p.k + k], p.x_bf16), atgq_h2f(L.su[k], p.scale_bf16));
        q[r][k & 15] = v;
    }
}

// One tile of one lane: acc[r][0] (column c) and acc[r][1] (column c + 8) over the 16 k rows
template <int K2, int ROWS>
__device__ __forceinline__ void atgq_gemv_tile(const uint32_t* tile, const uint32_t (&meta)[4], const uint32_t (&meta3)[4],
                                               const float (&q)[ROWS][16], float (&acc)[ROWS][2])
{
    #pragma unroll
    for (int i = 0; i < 4; ++i)                     // mma lane 4c + i: k rows 2i, 2i + 1, 2i + 8, 2i + 9
    {
        uint32_t w[8];
        pqx_ring_extract8<K2>(tile, meta[i], w, meta3[i]);
        float f[8];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const __half2 h = atgq_cw2(w[2 * j], w[2 * j + 1]);
            f[2 * j] = __low2float(h);
            f[2 * j + 1] = __high2float(h);
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            const float q0 = q[r][2 * i], q1 = q[r][2 * i + 1], q8 = q[r][2 * i + 8], q9 = q[r][2 * i + 9];
            float a = acc[r][0], b = acc[r][1];
            a = fmaf(f[0], q0, a); a = fmaf(f[1], q1, a); a = fmaf(f[2], q8, a); a = fmaf(f[3], q9, a);
            b = fmaf(f[4], q0, b); b = fmaf(f[5], q1, b); b = fmaf(f[6], q8, b); b = fmaf(f[7], q9, b);
            acc[r][0] = a; acc[r][1] = b;
        }
    }
}

template <int K2, int ROWS>
__device__ __forceinline__ void atgq_gemv_range(const AtgqLinearParams& p, const AtgqLeaf& L, int row0, int tn0, int ntiles,
                                                int kt0, int kt1, AtgqGemvSmem<ROWS>& sm, float (&acc)[ROWS][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 7, t = lane >> 3;
    uint32_t meta[4], meta3[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        meta[i] = pqx_ring_lane_meta(K2, 4 * c + i);
        meta3[i] = K2 >= 14 ? pqx_ring_lane_meta(K2, 4 * c + i, 3) : 0u;
    }
    const int chunks = ntiles * K2;                 // uint4 of the group's tiles in one k row (contiguous in memory)
    const int64_t kstride = static_cast<int64_t>(L.n / 16) * K2;   // uint4 per k row of tiles
    const uint4* src = reinterpret_cast<const uint4*>(L.trellis) + tn0 * K2;
    uint4* stage = sm.tiles[warp];
    int kt = kt0 + warp;
    uint4 pre0 = make_uint4(0, 0, 0, 0), pre1 = pre0;
    if (kt < kt1)
    {
        if (lane < chunks) pre0 = src[kt * kstride + lane];
        if (lane + 32 < chunks) pre1 = src[kt * kstride + lane + 32];
    }
    for (; kt < kt1; kt += kAtgqWarps)
    {
        stage[lane] = pre0;
        stage[lane + 32] = pre1;
        atgq_stage_q<ROWS>(p, L, row0, kt, lane, sm.q[warp]);
        const int nk = kt + kAtgqWarps;
        if (nk < kt1)
        {
            if (lane < chunks) pre0 = src[nk * kstride + lane];
            if (lane + 32 < chunks) pre1 = src[nk * kstride + lane + 32];
        }
        pqx_syncwarp();
        if (t < ntiles)
            atgq_gemv_tile<K2, ROWS>(reinterpret_cast<const uint32_t*>(stage + t * K2), meta, meta3, sm.q[warp], acc);
        pqx_syncwarp();
    }
}

// The fixed-order sum of the block's warps for (row r, column col of the group); every thread writes its two columns
template <int ROWS>
__device__ __forceinline__ void atgq_gemv_block_sum(AtgqGemvSmem<ROWS>& sm, const float (&acc)[ROWS][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = 16 * (lane >> 3) + (lane & 7);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        sm.red[warp][r][col] = acc[r][0];
        sm.red[warp][r][col + 8] = acc[r][1];
    }
    __syncthreads();
}

template <int ROWS>
__device__ __forceinline__ void atgq_gemv_body(const AtgqLinearParams& p)
{
    __shared__ AtgqGemvSmem<ROWS> sm;
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS, z = blockIdx.z;
    const AtgqLeaf L = atgq_pick_leaf(p, atgq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kAtgqGroupCols;          // first column of the group in the leaf
    const int ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    int kt0, kt1;
    atgq_slice(p.k / 16, z, p.ksplit, kt0, kt1);
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    ATGQ_K2_SWITCH(L.k2, atgq_gemv_range<K2, ROWS>(p, L, row0, col0 / 16, ntiles, kt0, kt1, sm, acc));
    atgq_gemv_block_sum<ROWS>(sm, acc);
    for (int i = threadIdx.x; i < ROWS * kAtgqGroupCols; i += kAtgqThreads)
    {
        const int r = i / kAtgqGroupCols, c = i % kAtgqGroupCols;
        if (row0 + r >= p.m || c >= ntiles * 16) continue;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kAtgqWarps; ++w) s = pqx_bf16_fadd(s, sm.red[w][r][c]);
        const int col = L.col_offset + col0 + c;                    // output column
        const int64_t o = static_cast<int64_t>(row0 + r) * p.n_total + col;
        if (p.ksplit > 1)
            p.partials[static_cast<int64_t>(z) * p.m * p.n_total + o] = s;
        else
            atgq_store_f32(p.out, o, pqx_bf16_fmul(s, atgq_h2f(L.sv[col0 + c], p.scale_bf16)), p.bias, col, p.out_fmt);
    }
}

__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_gemv_r1(AtgqLinearParams p) { atgq_gemv_body<1>(p); }
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_gemv_r2(AtgqLinearParams p) { atgq_gemv_body<2>(p); }
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_gemv_r4(AtgqLinearParams p) { atgq_gemv_body<4>(p); }

// Pass 2 of split-K: the slices of (row, column) summed in slice order, then the epilogue of mode F32
__global__ __launch_bounds__(kAtgqThreads)
void atgq_splitk_reduce(AtgqLinearParams p)
{
    const int64_t i = static_cast<int64_t>(blockIdx.x) * kAtgqThreads + threadIdx.x, mn = static_cast<int64_t>(p.m) * p.n_total;
    if (i >= mn) return;
    const int col = static_cast<int>(i % p.n_total);
    float s = 0.0f;
    for (int z = 0; z < p.ksplit; ++z) s = pqx_bf16_fadd(s, p.partials[z * mn + i]);
    const AtgqLeaf L = atgq_pick_leaf(p, atgq_leaf_of_col(p, col));
    atgq_store_f32(p.out, i, pqx_bf16_fmul(s, atgq_h2f(L.sv[col - L.col_offset], p.scale_bf16)), p.bias, col, p.out_fmt);
}
