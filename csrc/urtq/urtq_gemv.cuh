#pragma once

// SPDX-License-Identifier: MIT
// Kernels A/B of pqx_ext._urtq: mode F32 GEMV for M = 1..8 rows over 1..4 stacked leaves of one input, with the
// stateless two-pass split-K (partials + urtq_splitk_reduce) and the fused sv, cast and bias epilogue.
// A block serves one 64-column group (4 tiles) of one leaf, one k slice and ROWS rows; its 8 warps take every 8th
// k tile. Lane l: tile l >> 3 of the group, columns c = l & 7 and c + 8, all 16 k rows (mma lanes 4c .. 4c + 3, ring
// positions 32c .. 32c + 31: the lane span of trellis_ring.cuh). Per k tile a warp stages q = RN32(x * su) of its 16 k
// rows in shared memory and the 4 tiles' words (8 or 16 B loads, the next tile prefetched in registers); each lane reads its
// span once (1 to 9 words). The block sums its warps in a fixed order: no atomics.

#include "urtq/urtq_columns.cuh"

// Shared staging for the unified staged decode core (GEMV and MoE):
//   - 1-stage L1-cached register-prefetched direct 8 or 16 B loads on both CUDA and HIP (avoids cp.async.cg L1 bypass,
//     doubles L1 capacity, and eliminates sm_121a 2x K-loop unroll bloat).
//   - MAX_CHUNKS == 32 (k4 <= 16): 4 KB tiles/block; MAX_CHUNKS == 64 (k4 <= 32): 8 KB tiles/block.
template <int ROWS, int MAX_CHUNKS>
struct UrtqStagedSmem
{
    uint4 tiles[kUrtqWarps][MAX_CHUNKS];
    float q[kUrtqWarps][ROWS][16];                  // at urtq_q_slot(k): one 16 B load per row and mma lane
};

template <int ROWS, int MAX_CHUNKS>
union UrtqGemvSmem
{
    UrtqStagedSmem<ROWS, MAX_CHUNKS> st;
    float red[kUrtqWarps][ROWS][kUrtqGroupCols];     // overlays st after __syncthreads() at the end of the K loop
};

// The k tiles [beg, end) of slice z of ksplit
__device__ __forceinline__ void urtq_slice(int tiles_k, int z, int ksplit, int& beg, int& end)
{
    beg = static_cast<int>(static_cast<int64_t>(tiles_k) * z / ksplit);
    end = static_cast<int>(static_cast<int64_t>(tiles_k) * (z + 1) / ksplit);
}

// Slot of k row k in q: mma lane 4c + i reads k rows 2i, 2i + 1, 2i + 8, 2i + 9 from slots 4i .. 4i + 3
__device__ __forceinline__ int urtq_q_slot(int k) { return 4 * ((k & 7) >> 1) + 2 * (k >> 3) + (k & 1); }

// Running-pointer q source for GEMV: pointers are formed only on active lanes and active tiles, and advanced only when
// another valid tile follows (zero OOB pointer formation UB and minimal live registers across the K loop).
template <int ROWS>
struct UrtqGemvQSrc
{
    static constexpr int kN = (ROWS * 16 + 31) / 32;
    const uint16_t* xp = nullptr;
    const uint16_t* sp = nullptr;
    int64_t row_step2 = 0;
    int m_rem = 0;
    int x_bf16 = 0;
    int scale_bf16 = 0;
    bool lane_on = false;
    uint32_t x[kN] = {};
    uint32_t s = 0u;

    __device__ __forceinline__ void init(const UrtqLinearParams& p, const UrtqLeaf& L, int row0, int kt, int kt1, int lane)
    {
        x_bf16 = p.x_bf16;
        scale_bf16 = L.scale_bf16;
        const int r0 = lane >> 4;
        m_rem = p.m - (row0 + r0);
        lane_on = lane < ROWS * 16 && (ROWS == 1 || m_rem > 0) && kt < kt1;
        if constexpr (kN > 1) row_step2 = static_cast<int64_t>(2) * p.ldx;
        if (lane_on)
        {
            const int64_t k0 = 16 * static_cast<int64_t>(kt) + (lane & 15);
            xp = p.x + static_cast<int64_t>(row0 + r0) * p.ldx + static_cast<int64_t>(L.su_idx) * p.x_group + k0;
            sp = L.su + k0;
        }
    }

    __device__ __forceinline__ void load()
    {
        if (!lane_on) return;
        s = *sp;
        if constexpr (kN == 1)
        {
            x[0] = *xp;
            if constexpr (ROWS == 1) s |= x[0] << 16;  // one register for the prefetched input and scale
        }
        else
        {
            #pragma unroll
            for (int j = 0; j < kN; ++j)
                if (2 * j < m_rem) x[j] = xp[j * row_step2];
        }
    }

    __device__ __forceinline__ void step_and_load()
    {
        if (!lane_on) return;
        sp += 16 * kUrtqWarps;
        xp += 16 * kUrtqWarps;
        load();
    }

    __device__ __forceinline__ void stage(int lane, float (&q)[ROWS][16]) const
    {
        const int slot = urtq_q_slot(lane & 15);
        const int r0 = lane >> 4;
        const float sv = lane_on ? urtq_h2f(static_cast<uint16_t>(s), scale_bf16) : 0.0f;
        #pragma unroll
        for (int j = 0; j < kN; ++j)
        {
            const int i = lane + 32 * j;
            if (i < ROWS * 16)
                q[r0 + 2 * j][slot] = (lane_on && (ROWS == 1 || 2 * j < m_rem))
                    ? pqx_bf16_fmul_hw(urtq_h2f(static_cast<uint16_t>(ROWS == 1 ? s >> 16 : x[j]), x_bf16), sv) : 0.0f;
        }
    }
};

// The span words of a lane from its staged tile: u[0] at wrap, u[1 ..] from body in 16 B (k2 8, 16) or 8 B (k2 4, 12)
// loads; body is (c k2 / 2) words into a 16 B aligned tile
template <int K2>
__device__ __forceinline__ void urtq_span_load(const uint32_t* wrap, const uint32_t* body, uint32_t (&u)[pqx_span_words<K2>()])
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

template<int K4>
__device__ __forceinline__ void urtq_read_span(const uint32_t* tile, int c, uint32_t (&v)[pqx_span_size<K4>])
{
    if constexpr (pqx_new_rate<K4>) pqx_short_span<K4>(tile, c, v);
    else
    {
        constexpr int K2 = K4 / 2;
        uint32_t u[pqx_span_words<K2>()];
        urtq_span_load<K2>(tile + pqx_span_wrap(K2, c), tile + pqx_span_first(K2, c), u);
        pqx_span_align<K2>(u, 16u - 16u * (c & 1), v);
    }
}

// Mma lane 4c + I of the span: its 8 codewords against q (k rows 2I, 2I + 1, 2I + 8, 2I + 9) in fixed FFMA order
template <int K4, int ROWS, int I>
__device__ __forceinline__ void urtq_gemv_span_lane(const uint32_t (&v)[pqx_span_size<K4>], const float (&q)[ROWS][16],
                                                    float (&acc)[ROWS][2])
{
    uint32_t w[8];
    pqx_span_k4<K4, I>(v, w, std::make_integer_sequence<int, 8>{});
    float f[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const __half2 h = urtq_cw2(w[2 * j], w[2 * j + 1]);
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

template <int K4, int ROWS, int... I>
__device__ __forceinline__ void urtq_gemv_span(const uint32_t (&v)[pqx_span_size<K4>], const float (&q)[ROWS][16],
                                               float (&acc)[ROWS][2], std::integer_sequence<int, I...>)
{
    (urtq_gemv_span_lane<K4, ROWS, I>(v, q, acc), ...);              // mma lanes 4c .. 4c + 3 in order
}

// Unified staged decode core shared by GEMV and staged MoE decode (zero lambdas, valid-load pointer formation and
// advance only when another valid tile follows, 1-stage L1-cached register-prefetched 8 or 16 B loads on CUDA and HIP).
template <int K4, int ROWS, int MAX_CHUNKS, typename QSrc>
__device__ __forceinline__ void urtq_staged_range(const uint32_t* trellis, int tiles_n, int tn0, int ntiles,
                                                  int kt0, int kt1, QSrc& qsrc, uint4* stage, float (&q_warp)[ROWS][16],
                                                  float (&acc)[ROWS][2])
{
    if (ntiles <= 0) return;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, c = lane & 7, t = lane >> 3;
    using Chunk = UrtqChunk<K4>;
    constexpr int C = urtq_chunks<K4>;
    const int chunks = ntiles * C;
    // A step taken inside the leaf fits its checked int32 word count.
    const unsigned step_src = kUrtqWarps * unsigned(tiles_n) * C;
    const Chunk* const base = reinterpret_cast<const Chunk*>(trellis);
    auto* buf = reinterpret_cast<Chunk*>(stage);
    const uint32_t* tile0 = reinterpret_cast<const uint32_t*>(buf + t * C);
    int kt = kt0 + warp;
    const bool lane_ok = lane < chunks;
    const Chunk* tp = (kt < kt1 && lane_ok)
        ? base + (static_cast<int64_t>(kt) * tiles_n + tn0) * C + lane
        : base;
    Chunk pre0{};
    [[maybe_unused]] Chunk pre1 = pre0;
    const bool lane1_ok = MAX_CHUNKS > 32 && (lane + 32 < chunks);
    if (kt < kt1)
    {
        if (lane_ok) pre0 = *tp;
        if constexpr (MAX_CHUNKS > 32)
            if (lane1_ok) pre1 = tp[32];
        qsrc.load();
    }
    for (; kt < kt1; kt += kUrtqWarps)
    {
        buf[lane] = pre0;
        if constexpr (MAX_CHUNKS > 32) buf[lane + 32] = pre1;
        qsrc.stage(lane, q_warp);
        const int nk = kt + kUrtqWarps;
        if (nk < kt1)
        {
            if (lane_ok)
            {
                tp += step_src;
                pre0 = *tp;
            }
            if constexpr (MAX_CHUNKS > 32)
                if (lane1_ok) pre1 = tp[32];
            qsrc.step_and_load();
        }
        pqx_syncwarp();
        uint32_t v[pqx_span_size<K4>];
        urtq_read_span<K4>(tile0, c, v);
        urtq_gemv_span<K4, ROWS>(v, q_warp, acc, std::make_integer_sequence<int, 4>{});
        pqx_syncwarp();
    }
}

template <int K4, int ROWS, int MAX_CHUNKS>
__device__ __forceinline__ void urtq_gemv_range(const UrtqLinearParams& p, const UrtqLeaf& L, int row0, int tn0, int ntiles,
                                                int kt0, int kt1, UrtqGemvSmem<ROWS, MAX_CHUNKS>& sm, float (&acc)[ROWS][2])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    UrtqGemvQSrc<ROWS> qsrc;
    qsrc.init(p, L, row0, kt0 + warp, kt1, lane);
    urtq_staged_range<K4, ROWS, MAX_CHUNKS>(L.trellis, L.n / 16, tn0, ntiles, kt0, kt1, qsrc,
                                           sm.st.tiles[warp], sm.st.q[warp], acc);
}

// The fixed-order sum of the block's warps for (row r, column col of the group); every thread writes its two columns.
// __syncthreads() first because sm.red overlays sm.st in UrtqGemvSmem.
template <int ROWS, int MAX_CHUNKS>
__device__ __forceinline__ void urtq_gemv_block_sum(UrtqGemvSmem<ROWS, MAX_CHUNKS>& sm, const float (&acc)[ROWS][2])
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
__device__ __forceinline__ void urtq_gemv_body(const UrtqLinearParams& p)
{
    constexpr int MAX_CHUNKS = LO ? 32 : 64;
    __shared__ UrtqGemvSmem<ROWS, MAX_CHUNKS> sm;
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS, z = blockIdx.z;
    const UrtqLeaf L = urtq_pick_leaf(p, urtq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kUrtqGroupCols;          // first column of the group in the leaf
    const int ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    int kt0, kt1;
    urtq_slice(p.k / 16, z, p.ksplit, kt0, kt1);
    float acc[ROWS][2];
    #pragma unroll
    for (int r = 0; r < ROWS; ++r) acc[r][0] = acc[r][1] = 0.0f;
    if constexpr (LO)
    {
        URTQ_K4_SWITCH_LO(L.k4, (urtq_gemv_range<K4, ROWS, MAX_CHUNKS>(p, L, row0, col0 / 16, ntiles, kt0, kt1, sm, acc)));
    }
    else
    {
        URTQ_K4_SWITCH(L.k4, (urtq_gemv_range<K4, ROWS, MAX_CHUNKS>(p, L, row0, col0 / 16, ntiles, kt0, kt1, sm, acc)));
    }
    urtq_gemv_block_sum<ROWS, MAX_CHUNKS>(sm, acc);
    for (int i = threadIdx.x; i < ROWS * kUrtqGroupCols; i += kUrtqThreads)
    {
        const int r = i / kUrtqGroupCols, c = i % kUrtqGroupCols;
        if (row0 + r >= p.m || c >= ntiles * 16) continue;
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < kUrtqWarps; ++w) s = pqx_bf16_fadd(s, sm.red[w][r][c]);
        const int col = L.col_offset + col0 + c;                    // output column
        const int64_t o = static_cast<int64_t>(row0 + r) * p.n_total + col;
        if (p.ksplit > 1)
            p.partials[static_cast<int64_t>(z) * p.m * p.n_total + o] = s;
        else
            urtq_store_f32(p.out, o, pqx_bf16_fmul(s, urtq_h2f(L.sv[col0 + c], L.scale_bf16)), p.bias, col, p.out_fmt);
    }
}

// Two blocks of 256 per SM / CU and no spills (ptxas and HIP gates). Eight rows too: r8 ran at 126 registers on
// sm_121a uncapped (ncu f9f9bjiuBmq), and the cap keeps a larger span from dropping it to one block per SM unseen.
// The k4 <= 16 entry points (_lo_) drop K4=18..32 (smaller u/v spans and 4 KB tile smem) to reach higher occupancy
// (4/3/2/2 blocks/SM on CUDA, 2 on HIP) with zero spills across all supported arches.
#define URTQ_GEMV_BOUNDS __launch_bounds__(kUrtqThreads, 2)
#define URTQ_GEMV_LO_BOUNDS(b) __launch_bounds__(kUrtqThreads, PQX_HIP ? 2 : (b))
#if PQX_HIP
__attribute__((aligned(4096)))   // gfx1201 ran the same r1 code 2 to 4 % slower when it did not start on a page
#endif
__global__ URTQ_GEMV_BOUNDS void urtq_gemv_r1(UrtqLinearParams p) { urtq_gemv_body<1, false>(p); }
__global__ URTQ_GEMV_BOUNDS void urtq_gemv_r2(UrtqLinearParams p) { urtq_gemv_body<2, false>(p); }
__global__ URTQ_GEMV_BOUNDS void urtq_gemv_r4(UrtqLinearParams p) { urtq_gemv_body<4, false>(p); }
__global__ URTQ_GEMV_BOUNDS void urtq_gemv_r8(UrtqLinearParams p) { urtq_gemv_body<8, false>(p); }
#if PQX_HIP
__attribute__((aligned(4096)))
#endif
__global__ URTQ_GEMV_LO_BOUNDS(4) void urtq_gemv_lo_r1(UrtqLinearParams p) { urtq_gemv_body<1, true>(p); }
__global__ URTQ_GEMV_LO_BOUNDS(3) void urtq_gemv_lo_r2(UrtqLinearParams p) { urtq_gemv_body<2, true>(p); }
__global__ URTQ_GEMV_LO_BOUNDS(2) void urtq_gemv_lo_r4(UrtqLinearParams p) { urtq_gemv_body<4, true>(p); }
__global__ URTQ_GEMV_LO_BOUNDS(2) void urtq_gemv_lo_r8(UrtqLinearParams p) { urtq_gemv_body<8, true>(p); }

// Pass 2 of split-K (GEMV and MMA): the slices of (row, col) summed in slice order, then the epilogue of mode F32
// (y = RN32(sum * sv)) or of mode H16 (y = ldexp(FP64(sum) * FP64(sv), e) with the row exponent of the leaf's su).
// 1 column per thread in 64-thread blocks over a 2D (col, row) grid: zero 64-bit div/mod, wide SM spread at M = 1,
// sv and row_exp issued ahead of the 8-slice scalar batch, low register count.
constexpr int kUrtqReduceThreads = 64;

__device__ __forceinline__ void urtq_splitk_one(const UrtqLinearParams& p, int64_t row, int col, int p_col0, int p_cols, int64_t mn)
{
    const int64_t o = row * p.n_total + col;
    const int64_t po = row * p_cols + (col - p_col0);
    const UrtqLeaf L = urtq_pick_leaf(p, urtq_leaf_of_col(p, col));
    const float sv = urtq_h2f(L.sv[col - L.col_offset], L.scale_bf16);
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
        urtq_store_h16(p.out, o, s, sv, e, p.bias, col, p.out_fmt);
    else
        urtq_store_f32(p.out, o, pqx_bf16_fmul(s, sv), p.bias, col, p.out_fmt);
}

// Grid: x over columns of the active leaves, y over rows; both grid-stride
__global__ __launch_bounds__(kUrtqReduceThreads)
void urtq_splitk_reduce(UrtqLinearParams p)
{
    const int p_col0 = p.leaf[0].col_offset;
    const int p_cols = (p.leaf[p.num_leaves - 1].col_offset + p.leaf[p.num_leaves - 1].n) - p_col0;
    const int64_t mn = static_cast<int64_t>(p.m) * p_cols;
    for (int64_t row = blockIdx.y; row < p.m; row += gridDim.y)
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * kUrtqReduceThreads + threadIdx.x;
             c < p_cols; c += static_cast<int64_t>(gridDim.x) * kUrtqReduceThreads)
            urtq_splitk_one(p, row, p_col0 + static_cast<int>(c), p_col0, p_cols, mn);
}
