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

// Shared staging for the unified staged decode core (GEMV and MoE):
//   - MAX_CHUNKS == 32 (k2 <= 8): 2-stage warp-local cp.async.cg on CUDA (64 uint4/warp), 1-stage direct on HIP (32 uint4/warp).
//   - MAX_CHUNKS == 64 (k2 <= 16): 1-stage register-prefetched direct loads on both CUDA and HIP (64 uint4/warp).
template <int ROWS, int MAX_CHUNKS>
struct UtqStagedSmem
{
    static constexpr int kBufs = (!PQX_HIP && MAX_CHUNKS == 32) ? 2 : 1;
    uint4 tiles[kUtqWarps][kBufs * MAX_CHUNKS];
    float q[kUtqWarps][ROWS][16];                  // at utq_q_slot(k): one 16 B load per row and mma lane
};

template <int ROWS, int MAX_CHUNKS>
union UtqGemvSmem
{
    UtqStagedSmem<ROWS, MAX_CHUNKS> st;
    float red[kUtqWarps][ROWS][kUtqGroupCols];     // overlays st after __syncthreads() at the end of the K loop
};

// The k tiles [beg, end) of slice z of ksplit
__device__ __forceinline__ void utq_slice(int tiles_k, int z, int ksplit, int& beg, int& end)
{
    beg = static_cast<int>(static_cast<int64_t>(tiles_k) * z / ksplit);
    end = static_cast<int>(static_cast<int64_t>(tiles_k) * (z + 1) / ksplit);
}

// Slot of k row k in q: mma lane 4c + i reads k rows 2i, 2i + 1, 2i + 8, 2i + 9 from slots 4i .. 4i + 3
__device__ __forceinline__ int utq_q_slot(int k) { return 4 * ((k & 7) >> 1) + 2 * (k >> 3) + (k & 1); }

// Running-pointer q source for GEMV: one su pointer per lane (shared across all ROWS) and one base x pointer,
// incremented by 16 * kUtqWarps per k-tile to avoid per-iteration 64-bit multiplies in the hot loop.
template <int ROWS>
struct UtqGemvQSrc
{
    static constexpr int kN = (ROWS * 16 + 31) / 32;
    const uint16_t* xp0 = nullptr;
    const uint16_t* sp = nullptr;
    int64_t row_step2 = 0;
    int m_rem = 0;
    int x_bf16 = 0;
    int scale_bf16 = 0;
    bool lane_on = false;
    uint32_t x[kN] = {};
    uint32_t s = 0u;

    __device__ __forceinline__ void init(const UtqLinearParams& p, const UtqLeaf& L, int row0, int kt, int lane)
    {
        x_bf16 = p.x_bf16;
        scale_bf16 = L.scale_bf16;
        const int r0 = lane >> 4;
        m_rem = p.m - (row0 + r0);
        lane_on = lane < ROWS * 16 && m_rem > 0;
        row_step2 = static_cast<int64_t>(2) * p.k;
        const int64_t k = 16 * static_cast<int64_t>(kt) + (lane & 15);
        if (lane_on)
        {
            xp0 = p.x + static_cast<int64_t>(row0 + r0) * p.k + k;
            sp = L.su + k;
        }
    }

    __device__ __forceinline__ void load()
    {
        if (!lane_on) return;
        s = *sp;
        sp += 16 * kUtqWarps;
        #pragma unroll
        for (int j = 0; j < kN; ++j)
            if (2 * j < m_rem) x[j] = xp0[j * row_step2];
        xp0 += 16 * kUtqWarps;
    }

    __device__ __forceinline__ void stage(int lane, float (&q)[ROWS][16]) const
    {
        const int slot = utq_q_slot(lane & 15);
        const int r0 = lane >> 4;
        const float sv = lane_on ? utq_h2f(static_cast<uint16_t>(s), scale_bf16) : 0.0f;
        #pragma unroll
        for (int j = 0; j < kN; ++j)
        {
            const int i = lane + 32 * j;
            if (i < ROWS * 16)
                q[r0 + 2 * j][slot] = (lane_on && 2 * j < m_rem)
                    ? pqx_bf16_fmul_hw(utq_h2f(static_cast<uint16_t>(x[j]), x_bf16), sv) : 0.0f;
        }
    }
};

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

// Mma lane 4c + I of the span: its 8 codewords against q (k rows 2I, 2I + 1, 2I + 8, 2I + 9) in fixed FFMA order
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

// Unified staged decode core shared by GEMV and staged MoE decode (zero lambdas, running pointers, warp-local
// 2-stage cp.async.cg on CUDA when MAX_CHUNKS == 32).
template <int K2, int ROWS, int MAX_CHUNKS, typename QSrc>
__device__ __forceinline__ void utq_staged_range(const uint32_t* trellis, int tiles_n, int tn0, int ntiles,
                                                  int kt0, int kt1, QSrc& qsrc, uint4* stage, float (&q_warp)[ROWS][16],
                                                  float (&acc)[ROWS][2])
{
    if (ntiles <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 7, t = lane >> 3;
    const int chunks = ntiles * K2;                 // uint4 of the group's tiles in one k row (contiguous in memory)
    const int64_t kstride = static_cast<int64_t>(tiles_n) * K2;     // uint4 per k row of tiles
    const int64_t step_src = static_cast<int64_t>(kUtqWarps) * kstride;
    const uint4* src = reinterpret_cast<const uint4*>(trellis) + static_cast<int64_t>(tn0) * K2;
    const uint32_t* tile0 = reinterpret_cast<const uint32_t*>(stage + t * K2);
    const uint32_t* wrap0 = tile0 + pqx_span_wrap(K2, c);
    const uint32_t* body0 = tile0 + pqx_span_first(K2, c);
    const uint32_t sh16 = 16u - 16u * static_cast<uint32_t>(c & 1);
    int kt = kt0 + warp;
    const uint4* cur_src = src + static_cast<int64_t>(kt) * kstride + lane;
    const bool lane_ok = lane < chunks;
#if !PQX_HIP
    if constexpr (MAX_CHUNKS == 32)
    {
        if (kt < kt1)
        {
            pqx_cp16z(&stage[lane], lane_ok ? cur_src : src, lane_ok);
            pqx_cp_commit();
            qsrc.load();
            cur_src += step_src;
        }
        int buf = 0;
        for (; kt < kt1; kt += kUtqWarps)
        {
            qsrc.stage(lane, q_warp);
            const int nk = kt + kUtqWarps;
            const int nbuf = buf ^ 1;
            if (nk < kt1)
            {
                pqx_cp16z(&stage[nbuf * 32 + lane], lane_ok ? cur_src : src, lane_ok);
                pqx_cp_commit();
                qsrc.load();
                cur_src += step_src;
                pqx_cp_wait<1>();
            }
            else
            {
                pqx_cp_wait<0>();
            }
            pqx_syncwarp();
            const int off = buf << 7;                               // 32 uint4 = 128 uint32 per buffer
            uint32_t u[pqx_span_words<K2>()], v[pqx_span_len<K2>()];
            utq_span_load<K2>(wrap0 + off, body0 + off, u);
            pqx_span_align<K2>(u, sh16, v);
            utq_gemv_span<K2, ROWS>(v, q_warp, acc, std::make_integer_sequence<int, 4>{});
            pqx_syncwarp();
            buf = nbuf;
        }
        return;
    }
#endif
    uint4 pre0 = make_uint4(0, 0, 0, 0);
    [[maybe_unused]] uint4 pre1 = pre0;
    const bool lane1_ok = MAX_CHUNKS > 32 && (lane + 32 < chunks);
    if (kt < kt1)
    {
        if (lane_ok) pre0 = cur_src[0];
        if constexpr (MAX_CHUNKS > 32)
            if (lane1_ok) pre1 = cur_src[32];
        qsrc.load();
        cur_src += step_src;
    }
    for (; kt < kt1; kt += kUtqWarps)
    {
        stage[lane] = pre0;
        if constexpr (MAX_CHUNKS > 32) stage[lane + 32] = pre1;
        qsrc.stage(lane, q_warp);
        const int nk = kt + kUtqWarps;
        if (nk < kt1)
        {
            if (lane_ok) pre0 = cur_src[0];
            if constexpr (MAX_CHUNKS > 32)
                if (lane1_ok) pre1 = cur_src[32];
            qsrc.load();
            cur_src += step_src;
        }
        pqx_syncwarp();
        uint32_t u[pqx_span_words<K2>()], v[pqx_span_len<K2>()];
        utq_span_load<K2>(wrap0, body0, u);
        pqx_span_align<K2>(u, sh16, v);
        utq_gemv_span<K2, ROWS>(v, q_warp, acc, std::make_integer_sequence<int, 4>{});
        pqx_syncwarp();
    }
}

template <int K2, int ROWS, int MAX_CHUNKS>
__device__ __forceinline__ void utq_gemv_range(const UtqLinearParams& p, const UtqLeaf& L, int row0, int tn0, int ntiles,
                                                int kt0, int kt1, UtqGemvSmem<ROWS, MAX_CHUNKS>& sm, float (&acc)[ROWS][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    UtqGemvQSrc<ROWS> qsrc;
    qsrc.init(p, L, row0, kt0 + warp, lane);
    utq_staged_range<K2, ROWS, MAX_CHUNKS>(L.trellis, L.n / 16, tn0, ntiles, kt0, kt1, qsrc,
                                           sm.st.tiles[warp], sm.st.q[warp], acc);
}

// The fixed-order sum of the block's warps for (row r, column col of the group); every thread writes its two columns.
// __syncthreads() first because sm.red overlays sm.st in UtqGemvSmem.
template <int ROWS, int MAX_CHUNKS>
__device__ __forceinline__ void utq_gemv_block_sum(UtqGemvSmem<ROWS, MAX_CHUNKS>& sm, const float (&acc)[ROWS][2])
{
    __syncthreads();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, col = 16 * (lane >> 3) + (lane & 7);
    #pragma unroll
    for (int r = 0; r < ROWS; ++r)
    {
        sm.red[warp][r][col] = acc[r][0];
        sm.red[warp][r][col + 8] = acc[r][1];
    }
    __syncthreads();
}

template <int ROWS, bool LO>
__device__ __forceinline__ void utq_gemv_body(const UtqLinearParams& p)
{
    constexpr int MAX_CHUNKS = LO ? 32 : 64;
    __shared__ UtqGemvSmem<ROWS, MAX_CHUNKS> sm;
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS, z = blockIdx.z;
    const UtqLeaf L = utq_pick_leaf(p, utq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kUtqGroupCols;          // first column of the group in the leaf
    const int ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    int kt0, kt1;
    utq_slice(p.k / 16, z, p.ksplit, kt0, kt1);
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    if constexpr (LO)
    {
        UTQ_K2_SWITCH_LO(L.k2, (utq_gemv_range<K2, ROWS, MAX_CHUNKS>(p, L, row0, col0 / 16, ntiles, kt0, kt1, sm, acc)));
    }
    else
    {
        UTQ_K2_SWITCH(L.k2, (utq_gemv_range<K2, ROWS, MAX_CHUNKS>(p, L, row0, col0 / 16, ntiles, kt0, kt1, sm, acc)));
    }
    utq_gemv_block_sum<ROWS, MAX_CHUNKS>(sm, acc);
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
// The k2 <= 8 entry points (_lo_) drop K2=9..16 (smaller u/v spans) and use warp-local cp.async.cg on CUDA to reach
// higher occupancy (4/4/3/2 blocks/SM on CUDA, 2 on HIP) with zero spills.
#define UTQ_GEMV_BOUNDS __launch_bounds__(kUtqThreads, 2)
#define UTQ_GEMV_LO_BOUNDS(b) __launch_bounds__(kUtqThreads, PQX_HIP ? 2 : (b))
#if PQX_HIP
__attribute__((aligned(4096)))   // gfx1201 ran the same r1 code 2 to 4 % slower when it did not start on a page
#endif
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r1(UtqLinearParams p) { utq_gemv_body<1, false>(p); }
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r2(UtqLinearParams p) { utq_gemv_body<2, false>(p); }
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r4(UtqLinearParams p) { utq_gemv_body<4, false>(p); }
__global__ UTQ_GEMV_BOUNDS void utq_gemv_r8(UtqLinearParams p) { utq_gemv_body<8, false>(p); }
#if PQX_HIP
__attribute__((aligned(4096)))
#endif
__global__ UTQ_GEMV_LO_BOUNDS(4) void utq_gemv_lo_r1(UtqLinearParams p) { utq_gemv_body<1, true>(p); }
__global__ UTQ_GEMV_LO_BOUNDS(4) void utq_gemv_lo_r2(UtqLinearParams p) { utq_gemv_body<2, true>(p); }
__global__ UTQ_GEMV_LO_BOUNDS(3) void utq_gemv_lo_r4(UtqLinearParams p) { utq_gemv_body<4, true>(p); }
__global__ UTQ_GEMV_LO_BOUNDS(2) void utq_gemv_lo_r8(UtqLinearParams p) { utq_gemv_body<8, true>(p); }

// Pass 2 of split-K (GEMV and MMA): the slices of (row, col) summed in slice order, then the epilogue of mode F32
// (y = RN32(sum * sv)) or of mode H16 (y = ldexp(FP64(sum) * FP64(sv), e) with the row exponent of the leaf's su).
// 1 column per thread in 64-thread blocks over a 2D (col, row) grid: zero 64-bit div/mod, wide SM spread at M = 1,
// sv and row_exp issued ahead of the 8-slice scalar batch, low register count.
constexpr int kUtqReduceThreads = 64;

__device__ __forceinline__ void utq_splitk_one(const UtqLinearParams& p, int64_t row, int col, int p_col0, int p_cols, int64_t mn)
{
    const int64_t o = row * p.n_total + col;
    const int64_t po = row * p_cols + (col - p_col0);
    const UtqLeaf L = utq_pick_leaf(p, utq_leaf_of_col(p, col));
    const float sv = utq_h2f(L.sv[col - L.col_offset], L.scale_bf16);
    const int e = p.h16 ? p.row_exp[static_cast<int64_t>(L.su_idx) * p.m + row] : 0;
    float s = 0.0f;
    for (int z0 = 0; z0 < p.ksplit; z0 += 8)                          // 8 loads in flight, then the slices in order
    {
        float v[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) v[j] = z0 + j < p.ksplit ? p.partials[(z0 + j) * mn + po] : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            if (z0 + j < p.ksplit) s = pqx_bf16_fadd(s, v[j]);
    }
    if (p.h16)
        utq_store_h16(p.out, o, s, sv, e, p.bias, col, p.out_fmt);
    else
        utq_store_f32(p.out, o, pqx_bf16_fmul(s, sv), p.bias, col, p.out_fmt);
}

// Grid: x over columns of the active leaves, y over rows; both grid-stride
__global__ __launch_bounds__(kUtqReduceThreads)
void utq_splitk_reduce(UtqLinearParams p)
{
    const int p_col0 = p.leaf[0].col_offset;
    const int p_cols = (p.leaf[p.num_leaves - 1].col_offset + p.leaf[p.num_leaves - 1].n) - p_col0;
    const int64_t mn = static_cast<int64_t>(p.m) * p_cols;
    for (int64_t row = blockIdx.y; row < p.m; row += gridDim.y)
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * kUtqReduceThreads + threadIdx.x;
             c < p_cols; c += static_cast<int64_t>(gridDim.x) * kUtqReduceThreads)
            utq_splitk_one(p, row, p_col0 + static_cast<int>(c), p_col0, p_cols, mn);
}
