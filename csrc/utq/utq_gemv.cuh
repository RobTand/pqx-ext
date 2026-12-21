#pragma once

// SPDX-License-Identifier: MIT
// Kernels A/B of pqx_ext._utq: mode F32 GEMV for M = 1..8 rows over 1..4 stacked leaves of one input, with the
// stateless two-pass split-K (partials + utq_splitk_reduce) and the fused sv, cast and bias epilogue.
// A block serves one 64-column group (4 tiles) of one leaf, one k slice and ROWS rows; its 8 warps take every 8th
// k tile. Lane l: tile l >> 3 of the group, columns c = l & 7 and c + 8, all 16 k rows (mma lanes 4c .. 4c + 3, ring
// positions 32c .. 32c + 31: the lane span of trellis_ring.cuh). Per k tile a warp stages q = RN32(x * su) of its 16 k
// rows in shared memory and the 4 tiles' words (16 B loads, the next tile prefetched in registers); each lane reads its
// span once (2 to 9 words). The block sums its warps in a fixed order: no atomics.

#include "utq/utq_columns.cuh"

template <int ROWS>
struct UtqGemvSmem
{
    uint4 tiles[kUtqWarps][64];                    // 4 tiles of at most 16 uint4 (k2 <= 16)
    float q[kUtqWarps][ROWS][16];                  // at utq_q_slot(k): one 16 B load per row and mma lane
    float red[kUtqWarps][ROWS][kUtqGroupCols];
};

// The k tiles [beg, end) of slice z of ksplit
__device__ __forceinline__ void utq_slice(int tiles_k, int z, int ksplit, int& beg, int& end)
{
    beg = static_cast<int>(static_cast<int64_t>(tiles_k) * z / ksplit);
    end = static_cast<int>(static_cast<int64_t>(tiles_k) * (z + 1) / ksplit);
}

// Slot of k row k in q: mma lane 4c + i reads k rows 2i, 2i + 1, 2i + 8, 2i + 9 from slots 4i .. 4i + 3
__device__ __forceinline__ int utq_q_slot(int k) { return 4 * ((k & 7) >> 1) + 2 * (k >> 3) + (k & 1); }

// The inputs of q of one k tile that a lane stages (x and su bits of entries lane, lane + 32, ..), read a tile ahead
template <int ROWS>
struct UtqQIn
{
    static constexpr int kN = (ROWS * 16 + 31) / 32;
    uint32_t x[kN], s[kN];
};

template <int ROWS>
__device__ __forceinline__ void utq_load_q(const UtqLinearParams& p, const UtqLeaf& L, int row0, int kt, int lane, UtqQIn<ROWS>& in)
{
    #pragma unroll
    for (int j = 0; j < UtqQIn<ROWS>::kN; ++j)
    {
        const int i = lane + 32 * j, r = i >> 4, k = 16 * kt + (i & 15);
        if (i < ROWS * 16 && row0 + r < p.m)
        {
            in.x[j] = p.x[static_cast<int64_t>(row0 + r) * p.k + k];
            in.s[j] = L.su[k];
        }
    }
}

// q = RN32(x * su) of k tile kt for the rows of the block from the loaded bits (rows past M: 0)
template <int ROWS>
__device__ __forceinline__ void utq_stage_q(const UtqLinearParams& p, const UtqLeaf& L, int row0, int lane, const UtqQIn<ROWS>& in,
                                             float (&q)[ROWS][16])
{
    #pragma unroll
    for (int j = 0; j < UtqQIn<ROWS>::kN; ++j)
    {
        const int i = lane + 32 * j, r = i >> 4;
        if (i < ROWS * 16)
            q[r][utq_q_slot(i & 15)] = row0 + r < p.m ? pqx_bf16_fmul_hw(utq_h2f(static_cast<uint16_t>(in.x[j]), p.x_bf16),
                                                             utq_h2f(static_cast<uint16_t>(in.s[j]), L.scale_bf16)) : 0.0f;
    }
}

// One tile of one lane: acc[r][0] (column c) and acc[r][1] (column c + 8) over the 16 k rows
template <int K2, int ROWS>
__device__ __forceinline__ void utq_gemv_tile(const uint32_t* tile, const uint32_t (&meta)[4], const uint32_t (&meta3)[4],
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
            const __half2 h = utq_cw2(w[2 * j], w[2 * j + 1]);
            f[2 * j] = __low2float(h);
            f[2 * j + 1] = __high2float(h);
        }
        #pragma unroll
        for (int r = 0; r < ROWS; ++r)
        {
            const float2 qa = *reinterpret_cast<const float2*>(&q[r][2 * i]);        // 8 B shared loads: k rows 2i, 2i + 1
            const float2 qb = *reinterpret_cast<const float2*>(&q[r][2 * i + 8]);    // and 2i + 8, 2i + 9
            const float q0 = qa.x, q1 = qa.y, q8 = qb.x, q9 = qb.y;
            float a = acc[r][0], b = acc[r][1];
            a = fmaf(f[0], q0, a); a = fmaf(f[1], q1, a); a = fmaf(f[2], q8, a); a = fmaf(f[3], q9, a);
            b = fmaf(f[4], q0, b); b = fmaf(f[5], q1, b); b = fmaf(f[6], q8, b); b = fmaf(f[7], q9, b);
            acc[r][0] = a; acc[r][1] = b;
        }
    }
}

// The span words of a lane from its staged tile: u[0] at wrap, u[1 ..] from body in 16 B (k2 8, 16) or 8 B (k2 4, 12)
// loads; body is (c k2 / 2) words into a 16 B aligned tile
template <int K2>
__device__ __forceinline__ void utq_span_load(const uint32_t* wrap, const uint32_t* body, uint32_t (&u)[pqx_span_words<K2>()])
{
    constexpr int N = pqx_span_words<K2>() - 1;
    u[0] = *wrap;
    if constexpr (K2 % 8 == 0)
    {
        #pragma unroll
        for (int h = 0; h < N / 4; ++h)
        {
            const uint4 x = reinterpret_cast<const uint4*>(body)[h];
            u[4 * h + 1] = x.x; u[4 * h + 2] = x.y; u[4 * h + 3] = x.z; u[4 * h + 4] = x.w;
        }
    }
    else if constexpr (K2 % 4 == 0)
    {
        #pragma unroll
        for (int h = 0; h < N / 2; ++h)
        {
            const uint2 x = reinterpret_cast<const uint2*>(body)[h];
            u[2 * h + 1] = x.x; u[2 * h + 2] = x.y;
        }
    }
    else
    {
        #pragma unroll
        for (int m = 0; m < N; ++m) u[m + 1] = body[m];
    }
}

// Mma lane 4c + I of the span: its 8 codewords against q (k rows 2I, 2I + 1, 2I + 8, 2I + 9) in the FFMA order of
// utq_gemv_tile
template <int K2, int ROWS, int I>
__device__ __forceinline__ void utq_gemv_span_lane(const uint32_t (&v)[pqx_span_len<K2>()], const float (&q)[ROWS][16],
                                                    float (&acc)[ROWS][2])
{
    uint32_t w[8];
    pqx_span_extract8<K2, I>(v, w);
    float f[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const __half2 h = utq_cw2(w[2 * j], w[2 * j + 1]);
        f[2 * j] = __low2float(h);
        f[2 * j + 1] = __high2float(h);
    }
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        const float4 qq = *reinterpret_cast<const float4*>(&q[r][4 * I]);    // k rows 2I, 2I + 1, 2I + 8, 2I + 9
        float a = acc[r][0], b = acc[r][1];
        a = fmaf(f[0], qq.x, a); a = fmaf(f[1], qq.y, a); a = fmaf(f[2], qq.z, a); a = fmaf(f[3], qq.w, a);
        b = fmaf(f[4], qq.x, b); b = fmaf(f[5], qq.y, b); b = fmaf(f[6], qq.z, b); b = fmaf(f[7], qq.w, b);
        acc[r][0] = a; acc[r][1] = b;
    }
}

template <int K2, int ROWS, int... I>
__device__ __forceinline__ void utq_gemv_span(const uint32_t (&v)[pqx_span_len<K2>()], const float (&q)[ROWS][16],
                                               float (&acc)[ROWS][2], std::integer_sequence<int, I...>)
{
    (utq_gemv_span_lane<K2, ROWS, I>(v, q, acc), ...);              // mma lanes 4c .. 4c + 3 in order
}

template <int K2, int ROWS>
__device__ __forceinline__ void utq_gemv_range(const UtqLinearParams& p, const UtqLeaf& L, int row0, int tn0, int ntiles,
                                                int kt0, int kt1, UtqGemvSmem<ROWS>& sm, float (&acc)[ROWS][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 7, t = lane >> 3;
    const int chunks = ntiles * K2;                 // uint4 of the group's tiles in one k row (contiguous in memory)
    const int64_t kstride = static_cast<int64_t>(L.n / 16) * K2;   // uint4 per k row of tiles
    const uint4* src = reinterpret_cast<const uint4*>(L.trellis) + tn0 * K2;
    uint4* stage = sm.tiles[warp];
    // The lane's span in its staged tile. A tile at or past ntiles is staged as zeros (lanes >= chunks keep pre = 0):
    // its lanes decode them, and utq_gemv_body never stores those columns.
    const uint32_t* tile = reinterpret_cast<const uint32_t*>(stage + t * K2);
    const uint32_t* wrap = tile + pqx_span_wrap(K2, c);
    const uint32_t* body = tile + pqx_span_first(K2, c);
    const uint32_t sh16 = 16u - 16u * static_cast<uint32_t>(c & 1);
    int kt = kt0 + warp;
    uint4 pre0 = make_uint4(0, 0, 0, 0), pre1 = pre0;
    UtqQIn<ROWS> qin{};
    if (kt < kt1)
    {
        if (lane < chunks) pre0 = src[kt * kstride + lane];
        if (lane + 32 < chunks) pre1 = src[kt * kstride + lane + 32];
        utq_load_q<ROWS>(p, L, row0, kt, lane, qin);
    }
    for (; kt < kt1; kt += kUtqWarps)
    {
        stage[lane] = pre0;
        stage[lane + 32] = pre1;
        utq_stage_q<ROWS>(p, L, row0, lane, qin, sm.q[warp]);
        const int nk = kt + kUtqWarps;
        if (nk < kt1)                                                 // the next k tile's words and q inputs in flight
        {
            if (lane < chunks) pre0 = src[nk * kstride + lane];
            if (lane + 32 < chunks) pre1 = src[nk * kstride + lane + 32];
            utq_load_q<ROWS>(p, L, row0, nk, lane, qin);
        }
        pqx_syncwarp();
        uint32_t u[pqx_span_words<K2>()], v[pqx_span_len<K2>()];
        utq_span_load<K2>(wrap, body, u);
        pqx_span_align<K2>(u, sh16, v);
        utq_gemv_span<K2, ROWS>(v, sm.q[warp], acc, std::make_integer_sequence<int, 4>{});
        pqx_syncwarp();
    }
}

// The fixed-order sum of the block's warps for (row r, column col of the group); every thread writes its two columns
template <int ROWS>
__device__ __forceinline__ void utq_gemv_block_sum(UtqGemvSmem<ROWS>& sm, const float (&acc)[ROWS][2])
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
__device__ __forceinline__ void utq_gemv_body(const UtqLinearParams& p)
{
    __shared__ UtqGemvSmem<ROWS> sm;
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS, z = blockIdx.z;
    const UtqLeaf L = utq_pick_leaf(p, utq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kUtqGroupCols;          // first column of the group in the leaf
    const int ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    int kt0, kt1;
    utq_slice(p.k / 16, z, p.ksplit, kt0, kt1);
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    UTQ_K2_SWITCH(L.k2, utq_gemv_range<K2, ROWS>(p, L, row0, col0 / 16, ntiles, kt0, kt1, sm, acc));
    utq_gemv_block_sum<ROWS>(sm, acc);
    for (int i = threadIdx.x; i < ROWS * kUtqGroupCols; i += kUtqThreads)
    {
        const int r = i / kUtqGroupCols, c = i % kUtqGroupCols;
        if (row0 + r >= p.m || c >= ntiles * 16) continue;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUtqWarps; ++w) s = pqx_bf16_fadd(s, sm.red[w][r][c]);
        const int col = L.col_offset + col0 + c;                    // output column
        const int64_t o = static_cast<int64_t>(row0 + r) * p.n_total + col;
        if (p.ksplit > 1)
            p.partials[static_cast<int64_t>(z) * p.m * p.n_total + o] = s;
        else
            utq_store_f32(p.out, o, pqx_bf16_fmul(s, utq_h2f(L.sv[col0 + c], L.scale_bf16)), p.bias, col, p.out_fmt);
    }
}

// Two blocks of 256 per SM / CU and no spills (ptxas and HIP gates). Eight rows too: r8 ran at 126 registers on
// sm_121a uncapped (ncu f9f9bjiuBmq), and the cap keeps a larger span from dropping it to one block per SM unseen.
#define UTQ_GEMV_BOUNDS __launch_bounds__(kUtqThreads, 2)
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r1(UtqLinearParams p) { utq_gemv_body<1>(p); }
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r2(UtqLinearParams p) { utq_gemv_body<2>(p); }
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r4(UtqLinearParams p) { utq_gemv_body<4>(p); }
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r8(UtqLinearParams p) { utq_gemv_body<8>(p); }

// Pass 2 of split-K (GEMV and MMA): the slices of (row, col) summed in slice order, then the epilogue of mode F32
// (y = RN32(sum * sv)) or of mode H16 (y = ldexp(FP64(sum) * FP64(sv), e) with the row exponent of the leaf's su).
// 1 column per thread in 64-thread blocks over a 2D (col, row) grid: zero 64-bit div/mod, wide SM spread at M = 1,
// sv and row_exp issued ahead of the 8-slice scalar batch, low register count.
constexpr int kUtqReduceThreads = 64;

__device__ __forceinline__ void utq_splitk_one(const UtqLinearParams& p, int64_t row, int col, int64_t mn)
{
    const int64_t o = row * p.n_total + col;
    const UtqLeaf L = utq_pick_leaf(p, utq_leaf_of_col(p, col));
    const float sv = utq_h2f(L.sv[col - L.col_offset], L.scale_bf16);
    const int e = p.h16 ? p.row_exp[static_cast<int64_t>(L.su_idx) * p.m + row] : 0;
    float s = 0.0f;
    for (int z0 = 0; z0 < p.ksplit; z0 += 8)                          // 8 loads in flight, then the slices in order
    {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = z0 + j < p.ksplit ? p.partials[(z0 + j) * mn + o] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (z0 + j < p.ksplit) s = pqx_bf16_fadd(s, v[j]);
    }
    if (p.h16)
        utq_store_f64(p.out, o, ldexp(static_cast<double>(s) * static_cast<double>(sv), e), p.bias, col, p.out_fmt);
    else
        utq_store_f32(p.out, o, pqx_bf16_fmul(s, sv), p.bias, col, p.out_fmt);
}

// Grid: x over columns, y over rows; both grid-stride
__global__ __launch_bounds__(kUtqReduceThreads)
void utq_splitk_reduce(UtqLinearParams p)
{
    const int64_t mn = static_cast<int64_t>(p.m) * p.n_total;
    for (int64_t row = blockIdx.y; row < p.m; row += gridDim.y)
        for (int64_t col = static_cast<int64_t>(blockIdx.x) * kUtqReduceThreads + threadIdx.x;
             col < p.n_total; col += static_cast<int64_t>(gridDim.x) * kUtqReduceThreads)
            utq_splitk_one(p, row, static_cast<int>(col), mn);
}
