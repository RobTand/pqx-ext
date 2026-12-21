#pragma once

// SPDX-License-Identifier: MIT
// Kernel C of pqx_ext._atgq: mode H16 for M > kAtgqMGemv rows. atgq_row_exp writes the power-of-two exponent of each
// (distinct su, row): e = 0 if A == 0 or A is not finite, else floor(log2 A) - 13, A = max_k |RN32(x * su)|. The MMA
// kernels contract a = RN16(q * 2^-e) with the decoded FP16 codewords in FP32 (m16n8k16 on CUDA, the gfx12 WMMA on
// HIP) and store ldexp(FP64(acc) * FP64(sv), e) with one rounding, then the bias; with split-K they write FP32 partials
// that atgq_splitk_reduce sums in slice order before the same epilogue.
// Block: BM rows (16, 64, 128) x 64 columns (4 tiles of one leaf), 8 warps, k steps of 64 (4 k tiles). Warp w takes
// column tile w % 4 and k half w / 4 (two k tiles of every step) over all BM rows (BM / 16 m16 tiles); its lanes decode
// the warp's B fragments from the trellis words into registers (no decoded B in shared memory). A = RN16(q * 2^-e) of
// atgq_row_exp comes from shared memory, one barrier per step. CUDA at 16 and 64 rows: A and the tiles' words of three
// k steps in a cp.async ring (two steps in flight); otherwise A double-buffered through registers, with the words in
// registers, one step ahead (CUDA 128 rows: two). The two k halves meet in shared memory.

#include "atgq/atgq_gemv.cuh"

constexpr int kAtgqMmaBK = 64;
constexpr int kAtgqMmaLd = kAtgqMmaBK + 8;          // padded row stride (halves): 144 B, rows stay 16 B aligned

__device__ __forceinline__ int atgq_floor_log2(uint32_t bits)       // |A| bits, finite and nonzero
{
    const int ex = static_cast<int>(bits >> 23);
    if (ex) return ex - 127;
    int lz = 0;
    for (uint32_t m = bits & 0x7FFFFFu; !(m & 0x400000u); m <<= 1) ++lz;
    return -127 - lz;                               // m * 2^-149 with the top set bit of m at 22 - lz
}

__device__ __forceinline__ float atgq_pow2(int e) { return pqx_bf16_ffrom(static_cast<uint32_t>(e + 127) << 23); }   // normal e

// One (su row s, row m): the row exponent e, then the FP16 operands a = RN16(RN32(x * su) * 2^-e) of the whole row (the
// scale as two normal powers of two, exact; one RN16 rounding), so the MMA loads A instead of converting it per strip
__device__ __forceinline__ void atgq_row_exp_one(const AtgqLinearParams& p, int64_t pair, int lane, int warp,
                                                 uint32_t (&s_max)[kAtgqWarps], uint32_t (&s_bad)[kAtgqWarps], int& s_e)
{
    const int s = static_cast<int>(pair / p.m);
    const int64_t row = pair % p.m;
    int li = 0;
    #pragma unroll
    for (int i = kAtgqMaxLeaves - 1; i >= 0; --i) li = (i < p.num_leaves && p.leaf[i].su_idx == s) ? i : li;
    const AtgqLeaf L = atgq_pick_leaf(p, li);
    const uint4* xr = reinterpret_cast<const uint4*>(p.x + row * p.k);
    const uint4* sr = reinterpret_cast<const uint4*>(L.su);
    uint32_t amax = 0u, bad = 0u;
    for (int64_t v = threadIdx.x; v < p.k / 8; v += kAtgqThreads)
    {
        const uint4 xa = xr[v], sa = sr[v];
        const uint32_t xw[4] = { xa.x, xa.y, xa.z, xa.w }, sw[4] = { sa.x, sa.y, sa.z, sa.w };
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            const uint16_t xh = static_cast<uint16_t>(xw[j >> 1] >> (16 * (j & 1))), sh = static_cast<uint16_t>(sw[j >> 1] >> (16 * (j & 1)));
            const uint32_t b = pqx_bf16_fbits(pqx_bf16_fmul(atgq_h2f(xh, p.x_bf16), atgq_h2f(sh, L.scale_bf16))) & 0x7FFFFFFFu;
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
        for (int w = 1; w < kAtgqWarps; ++w) { amax = s_max[w] > amax ? s_max[w] : amax; bad |= s_bad[w]; }
        s_e = (bad || amax == 0u) ? 0 : atgq_floor_log2(amax) - 13;
        p.row_exp[static_cast<int64_t>(s) * p.m + row] = s_e;
    }
    __syncthreads();
    const int e = s_e, e1 = -e < 127 ? -e : 127;                        // -e >= -114: e1 normal, -e - e1 in 0..35
    const float s1 = atgq_pow2(e1), s2 = atgq_pow2(-e - e1);
    uint4* ar = reinterpret_cast<uint4*>(p.a16 + (static_cast<int64_t>(s) * p.m + row) * p.k);
    for (int64_t v = threadIdx.x; v < p.k / 8; v += kAtgqThreads)
    {
        const uint4 xa = xr[v], sa = sr[v];
        const uint32_t xw[4] = { xa.x, xa.y, xa.z, xa.w }, sw[4] = { sa.x, sa.y, sa.z, sa.w };
        uint32_t o[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            uint32_t pr = 0u;
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const float q = pqx_bf16_fmul_hw(atgq_h2f(static_cast<uint16_t>(xw[j] >> (16 * h)), p.x_bf16),
                                                 atgq_h2f(static_cast<uint16_t>(sw[j] >> (16 * h)), L.scale_bf16));
                pr |= static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pqx_bf16_fmul_hw(pqx_bf16_fmul_hw(q, s1), s2)))) << (16 * h);
            }
            o[j] = pr;
        }
        ar[v] = make_uint4(o[0], o[1], o[2], o[3]);
    }
    __syncthreads();                                                  // s_max, s_bad and s_e are reused by the next pair
}

// Blocks over the (su row s, row m) pairs (grid-stride, one pair at a time): 16 B loads of x and su, the maximum |x * su| bits and a nonfinite flag over the block
__global__ __launch_bounds__(kAtgqThreads)
void atgq_row_exp(AtgqLinearParams p)
{
    __shared__ uint32_t s_max[kAtgqWarps], s_bad[kAtgqWarps];
    __shared__ int s_e;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int64_t pair = blockIdx.x; pair < static_cast<int64_t>(p.num_su) * p.m; pair += gridDim.x)   // grid-stride
        atgq_row_exp_one(p, pair, lane, warp, s_max, s_bad, s_e);
}

// CUDA at 16 and 64 rows: A and the trellis tiles of 3 k steps in a cp.async ring (atgq_mma_kloop_ring); otherwise A
// double-buffered from registers (atgq_mma_kloop)
template <int BM>
constexpr bool atgq_mma_ring() { return !PQX_HIP && BM <= 64; }

template <int BM>
union AtgqMmaSmem
{
    struct
    {
        __half a[atgq_mma_ring<BM>() ? 3 : 2][BM][kAtgqMmaLd];     // RN16(q * 2^-e), [row][k] of a k step
        uint4 tw[atgq_mma_ring<BM>() ? 3 : 1][16][16];              // ring: tile wn + 4 kk of a k step, 16 B chunks (k2 <= 16)
    } s;
    float red[BM][kAtgqGroupCols];                  // the k-half 1 sums, after the K loop
};

// Fragment element j of warp tile accumulator -> (row, column) within the 16 x 16 warp tile
__device__ __forceinline__ void atgq_acc_pos(int lane, int j, int& r, int& c)
{
#if PQX_HIP
    r = 8 * (lane >> 4) + j;                        // gfx12 D: column lane % 16, rows 8 (lane / 16) .. + 7
    c = lane & 15;
#else
    r = (lane >> 2) + ((j & 2) ? 8 : 0);            // m16n8k16 C of n8 half j >> 2: rows g, g + 8; columns 2 tig, + 1
    c = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
#endif
}

// The trellis words of one tile that a lane decodes into its B fragment, read one k step ahead
#if PQX_HIP
// gfx12 WMMA B: lane L holds column n = L % 16, k rows 8 (L / 16) .. + 7: the window pairs (2 pi, 2 pi + 1), pi = 4 (L / 16)
// .. + 3, at stream positions 32 (n % 8) + 4 (n / 8) + 8 (pi % 4) + 2 (pi / 4) (two words and a funnel shift each)
template <int K2>
struct AtgqMmaWords
{
    uint32_t u[8];
};

template <int K2>
struct AtgqMmaMeta
{
    uint32_t m[4];
    __device__ __forceinline__ explicit AtgqMmaMeta(int lane)
    {
        const int n = lane & 15;
        #pragma unroll
        for (int j = 0; j < 4; ++j)
        {
            const int pi = 4 * (lane >> 4) + j;
            m[j] = pqx_ring_pair_meta(K2, 32 * (n & 7) + 4 * (n >> 3) + 8 * (pi & 3) + 2 * (pi >> 2));
        }
    }
};

template <int K2>
__device__ __forceinline__ void atgq_mma_load_b(const uint32_t* tile, const AtgqMmaMeta<K2>& mt, AtgqMmaWords<K2>& w)
{
    #pragma unroll
    for (int j = 0; j < 4; ++j) { w.u[2 * j] = tile[mt.m[j] & 63u]; w.u[2 * j + 1] = tile[(mt.m[j] >> 6) & 63u]; }
}

template <int K2>
__device__ __forceinline__ pqx_v8h atgq_mma_decode_b(const AtgqMmaWords<K2>& w, const AtgqMmaMeta<K2>& mt)
{
    uint32_t h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        uint32_t wa, wb;
        pqx_ring_pair_words<K2>(w.u[2 * j], w.u[2 * j + 1], mt.m[j], wa, wb);
        h[j] = atgq_h2bits(atgq_cw2(wa, wb));
    }
    pqx_v8h b;
    __builtin_memcpy(&b, h, sizeof b);
    return b;
}
#else
// m16n8k16 B: lane L = 4 g + t decodes its own 8 windows (atgq_lane_cw order): b0, b1 of n8 half 0, then of half 1
template <int K2>
struct AtgqMmaWords
{
    PqxRingWords<K2> r;
};

template <int K2>
struct AtgqMmaMeta
{
    uint32_t m, m3;
    __device__ __forceinline__ explicit AtgqMmaMeta(int lane)
        : m(pqx_ring_lane_meta(K2, lane)), m3(K2 >= 14 ? pqx_ring_lane_meta(K2, lane, 3) : 0u) {}
};

template <int K2>
__device__ __forceinline__ void atgq_mma_load_b(const uint32_t* tile, const AtgqMmaMeta<K2>& mt, AtgqMmaWords<K2>& w)
{
    pqx_ring_load<K2>(tile, mt.m, mt.m3, w.r);
}

template <int K2>
__device__ __forceinline__ void atgq_mma_decode_b(const AtgqMmaWords<K2>& w, const AtgqMmaMeta<K2>& mt, uint32_t (&b)[4])
{
    uint32_t win[8];
    pqx_ring_extract8_words<K2>(w.r, mt.m, win, mt.m3);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = atgq_h2bits(atgq_cw2(win[2 * i], win[2 * i + 1]));
}
#endif

// What a thread stages into shared memory per k step: A rows (16 B of 8 inputs each), and its warp's 2 tiles' words
template <int BM, int K2>
struct AtgqMmaStage
{
    static constexpr int kRowsPerThread = (BM * 8 + kAtgqThreads - 1) / kAtgqThreads;   // 16 B loads of the BM x 64 step
    uint4 a[kRowsPerThread];
    AtgqMmaWords<K2> w[2];
};

// Issue the global loads of k step kt0: A rows of atgq_row_exp, and the words of tiles (kt0 + 2 wk + h, wn)
template <int BM, int K2>
__device__ __forceinline__ void atgq_mma_fetch(const AtgqLinearParams& p, const AtgqLeaf& L, int64_t row0, int col0, int ntiles,
                                               int tiles_n, int kt0, int kt_end, int wn, int wk, const AtgqMmaMeta<K2>& mt,
                                               AtgqMmaStage<BM, K2>& st)
{
    const int64_t kbase = 16 * static_cast<int64_t>(kt0) + 8 * (threadIdx.x & 7);
    const uint16_t* arow = p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.k + kbase;
    #pragma unroll
    for (int i = 0; i < AtgqMmaStage<BM, K2>::kRowsPerThread; ++i)
    {
        const int r = (threadIdx.x >> 3) + (kAtgqThreads / 8) * i;
        st.a[i] = make_uint4(0, 0, 0, 0);
        if (r < BM && row0 + r < p.m && kbase < 16 * static_cast<int64_t>(kt_end))
            st.a[i] = *reinterpret_cast<const uint4*>(arow + atgq_a16_row_offset(r, p.k));
    }
    if (wn < ntiles)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const int kt = kt0 + 2 * wk + h;
            if (kt < kt_end)
                atgq_mma_load_b<K2>(L.trellis + (static_cast<int64_t>(kt) * tiles_n + col0 / 16 + wn) * 4 * K2, mt, st.w[h]);
        }
}

template <int BM, int K2>
__device__ __forceinline__ void atgq_mma_stage_a(AtgqMmaSmem<BM>& sm, int buf, const AtgqMmaStage<BM, K2>& st)
{
    #pragma unroll
    for (int i = 0; i < AtgqMmaStage<BM, K2>::kRowsPerThread; ++i)
    {
        const int r = (threadIdx.x >> 3) + (kAtgqThreads / 8) * i;
        if (r < BM) *reinterpret_cast<uint4*>(&sm.s.a[buf][r][8 * (threadIdx.x & 7)]) = st.a[i];
    }
}

// The K loop of one block for one rate. Warp w: column tile wn = w % 4 of the group, k half wk = w / 4 (k tiles
// 2 wk, 2 wk + 1 of every 4-tile step), all BM rows (BM / 16 m16 tiles). Its lanes decode the warp's B fragments from
// the trellis words in registers (no shared-memory B); A comes from shared memory, double-buffered: one barrier per
// step. atgq_mma_stages register stages: the loads of step k + stages - 1 are in flight while step k's MMAs run. CUDA
// (128 rows): 3 (with 2, GB10 stalled on the A loads of the next step at 28 % issue, ncu f9f9bjiuBmq); gfx1201: 2 (VGPRs).
template <int BM>
constexpr int atgq_mma_stages() { return PQX_HIP ? 2 : 3; }

// The MMAs of k tile kt0 + ks (ks = 2 wk + h) of one warp: B decoded from the tile words w, A from shared buffer abuf
template <int BM, int K2>
__device__ __forceinline__ void atgq_mma_ktile(const AtgqMmaWords<K2>& w, const AtgqMmaMeta<K2>& mt, const __half (&abuf)[BM][kAtgqMmaLd],
                                               int ks, int lane, float (&acc)[BM / 16][8])
{
    constexpr int MT = BM / 16;
#if PQX_HIP
    const pqx_v8h b = atgq_mma_decode_b<K2>(w, mt);
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const pqx_v8h a = *reinterpret_cast<const pqx_v8h*>(&abuf[16 * m + (lane & 15)][16 * ks + 8 * (lane >> 4)]);
        pqx_v8f c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = acc[m][i];
        c = pqx_wmma_f16(a, b, c);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = c[i];
    }
#else
    uint32_t b[4];
    atgq_mma_decode_b<K2>(w, mt, b);
    const int g = lane >> 2, t = lane & 3;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        const uint32_t* a_lo = reinterpret_cast<const uint32_t*>(&abuf[16 * m + g][16 * ks + 2 * t]);
        const uint32_t* a_hi = reinterpret_cast<const uint32_t*>(&abuf[16 * m + g + 8][16 * ks + 2 * t]);
        const uint32_t a0 = a_lo[0], a1 = a_hi[0], a2 = a_lo[4], a3 = a_hi[4];
        ext_rates::xr_mma16816(a0, a1, a2, a3, b[0], b[1], acc[m][0], acc[m][1], acc[m][2], acc[m][3]);
        ext_rates::xr_mma16816(a0, a1, a2, a3, b[2], b[3], acc[m][4], acc[m][5], acc[m][6], acc[m][7]);
    }
#endif
}

#if !PQX_HIP
// The K loop at 16 and 64 rows on CUDA: k step j's A rows (BM x 8 chunks of 16 B) and the 16 tiles (wn, kk) are copied
// by cp.async into ring slot j % 3, two steps ahead; zero chunks past M and past the slice. One barrier per step: the
// copies of step j have landed and slot (j - 1) % 3 is free for step j + 2. The MMA order is that of atgq_mma_kloop.
template <int BM, int K2>
__device__ __forceinline__ void atgq_mma_kloop_ring(const AtgqLinearParams& p, const AtgqLeaf& L, AtgqMmaSmem<BM>& sm, int64_t row0,
                                                    int col0, int ntiles, int tiles_n, int kt_beg, int kt_end, int wn, int wk,
                                                    float (&acc)[BM / 16][8])
{
    constexpr int S = 3;
    const int lane = threadIdx.x & 31;
    const AtgqMmaMeta<K2> mt(lane);
    const int steps = (kt_end - kt_beg + 3) / 4;
    const uint16_t* arows = p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.k;
    const auto issue = [&](int j)
    {
        const int slot = j % S, kt0 = kt_beg + 4 * j;
        #pragma unroll
        for (int c = threadIdx.x; c < BM * 8; c += kAtgqThreads)
        {
            const int r = c >> 3;
            const int64_t k = 16 * static_cast<int64_t>(kt0) + 8 * (c & 7);
            const bool ok = row0 + r < p.m && k < 16 * static_cast<int64_t>(kt_end);
            pqx_cp16z(&sm.s.a[slot][r][8 * (c & 7)], ok ? arows + atgq_a16_row_offset(r, p.k) + k : p.a16, ok);
        }
        if (threadIdx.x < 16 * K2)
        {
            const int t = threadIdx.x / K2, ch = threadIdx.x % K2, kt = kt0 + (t >> 2);
            const bool ok = (t & 3) < ntiles && kt < kt_end;
            const uint32_t* src = L.trellis + (static_cast<int64_t>(kt) * tiles_n + col0 / 16 + (t & 3)) * 4 * K2 + 4 * ch;
            pqx_cp16z(&sm.s.tw[slot][t][ch], ok ? src : L.trellis, ok);
        }
        pqx_cp_commit();
    };
    for (int j = 0; j < S - 1; ++j)
        if (j < steps) issue(j); else pqx_cp_commit();
    for (int j = 0; j < steps; ++j)
    {
        pqx_cp_wait<S - 2>();                                         // this thread's copies of step j have landed
        __syncthreads();                                              // everyone's; slot (j - 1) % S is read
        if (j + S - 1 < steps) issue(j + S - 1); else pqx_cp_commit();   // one group per step keeps the wait count
        const int slot = j % S, kt0 = kt_beg + 4 * j;
        if (wn < ntiles)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int ks = 2 * wk + h;
                if (kt0 + ks >= kt_end) continue;
                AtgqMmaWords<K2> w;
                atgq_mma_load_b<K2>(reinterpret_cast<const uint32_t*>(sm.s.tw[slot][wn + 4 * ks]), mt, w);
                atgq_mma_ktile<BM, K2>(w, mt, sm.s.a[slot], ks, lane, acc);
            }
    }
    pqx_cp_wait<0>();                                                 // no copy in flight when red reuses the ring
}
#endif

template <int BM, int K2>
__device__ __forceinline__ void atgq_mma_kloop(const AtgqLinearParams& p, const AtgqLeaf& L, AtgqMmaSmem<BM>& sm, int64_t row0,
                                               int col0, int ntiles, int tiles_n, int kt_beg, int kt_end, int wn, int wk,
                                               float (&acc)[BM / 16][8])
{
    constexpr int AHEAD = 4 * (atgq_mma_stages<BM>() - 1);         // k tiles between a step and its loads
    const int lane = threadIdx.x & 31;
    const AtgqMmaMeta<K2> mt(lane);
    if (kt_beg >= kt_end) return;
    // one k step from stage cur (A already in shared buffer buf): the loads of step kt0 + AHEAD into stage far, then
    // the MMAs, then the next step's A (stage nxt) into buffer buf ^ 1. Stages rotate by name (no stage is copied: a
    // copied 128 B stage went to scratch at 128 rows on gfx1201)
    const auto step = [&](int kt0, int buf, AtgqMmaStage<BM, K2>& cur, AtgqMmaStage<BM, K2>& nxt, AtgqMmaStage<BM, K2>& far) -> bool
    {
        const bool more = kt0 + 4 < kt_end;
        if (kt0 + AHEAD < kt_end) atgq_mma_fetch<BM, K2>(p, L, row0, col0, ntiles, tiles_n, kt0 + AHEAD, kt_end, wn, wk, mt, far);
        if (wn < ntiles)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int ks = 2 * wk + h;
                if (kt0 + ks < kt_end) atgq_mma_ktile<BM, K2>(cur.w[h], mt, sm.s.a[buf], ks, lane, acc);
            }
        if (more) atgq_mma_stage_a<BM, K2>(sm, buf ^ 1, nxt);
        __syncthreads();                                              // the next buffer is staged; this one is read
        return more;
    };
    AtgqMmaStage<BM, K2> s0{}, s1{};
    atgq_mma_fetch<BM, K2>(p, L, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wk, mt, s0);
    if constexpr (atgq_mma_stages<BM>() == 3)
    {
        AtgqMmaStage<BM, K2> s2{};
        if (kt_beg + 4 < kt_end) atgq_mma_fetch<BM, K2>(p, L, row0, col0, ntiles, tiles_n, kt_beg + 4, kt_end, wn, wk, mt, s1);
        atgq_mma_stage_a<BM, K2>(sm, 0, s0);
        __syncthreads();
        for (int kt0 = kt_beg; ; kt0 += 24)                            // 6 steps: 3 stages by name, 2 buffers
        {
            if (!step(kt0, 0, s0, s1, s2)) break;
            if (!step(kt0 + 4, 1, s1, s2, s0)) break;
            if (!step(kt0 + 8, 0, s2, s0, s1)) break;
            if (!step(kt0 + 12, 1, s0, s1, s2)) break;
            if (!step(kt0 + 16, 0, s1, s2, s0)) break;
            if (!step(kt0 + 20, 1, s2, s0, s1)) break;
        }
    }
    else
    {
        atgq_mma_stage_a<BM, K2>(sm, 0, s0);
        __syncthreads();
        for (int kt0 = kt_beg; ; kt0 += 8)
        {
            if (!step(kt0, 0, s0, s1, s1)) break;
            if (!step(kt0 + 4, 1, s1, s0, s0)) break;
        }
    }
}

// BM rows from row0 of the call
template <int BM>
__device__ __forceinline__ void atgq_mma_body(const AtgqLinearParams& p, int64_t row0)
{
    constexpr int MT = BM / 16;
    __shared__ AtgqMmaSmem<BM> sm;
    __shared__ int s_e[BM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x, z = blockIdx.z;
    const AtgqLeaf L = atgq_pick_leaf(p, atgq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kAtgqGroupCols, ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    const int wn = warp & 3, wk = warp >> 2;
    const int tiles_k = p.k / 16, tiles_n = L.n / 16;
    int kt_beg, kt_end;
    atgq_slice(tiles_k, z, p.ksplit, kt_beg, kt_end);
    for (int r = threadIdx.x; r < BM; r += kAtgqThreads)
        s_e[r] = row0 + r < p.m ? p.row_exp[static_cast<int64_t>(L.su_idx) * p.m + row0 + r] : 0;
    float acc[MT][8];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
#if !PQX_HIP
    if constexpr (atgq_mma_ring<BM>())
    {
        ATGQ_K2_SWITCH(L.k2, (atgq_mma_kloop_ring<BM, K2>(p, L, sm, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wk, acc)));
    }
    else
#endif
    {
        ATGQ_K2_SWITCH(L.k2, (atgq_mma_kloop<BM, K2>(p, L, sm, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wk, acc)));
    }
    __syncthreads();                                                  // the K loop's A reads are done: red reuses a
    if (wk == 1)
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int r, c;
                atgq_acc_pos(lane, j, r, c);
                sm.red[16 * m + r][16 * wn + c] = acc[m][j];
            }
    __syncthreads();
    if (wk == 1) return;
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int r, c;
            atgq_acc_pos(lane, j, r, c);
            const int rr = 16 * m + r;
            const float s = acc[m][j] + sm.red[rr][16 * wn + c];      // k half 0, then k half 1
            const int64_t row = row0 + rr;
            const int lc = col0 + 16 * wn + c;
            if (row >= p.m || lc >= L.n) continue;
            const int64_t o = row * p.n_total + L.col_offset + lc;
            if (p.ksplit > 1)
                p.partials[static_cast<int64_t>(z) * p.m * p.n_total + o] = s;
            else
            {
                const double y = ldexp(static_cast<double>(s) * static_cast<double>(atgq_h2f(L.sv[lc], L.scale_bf16)), s_e[rr]);
                atgq_store_f64(p.out, o, y, p.bias, L.col_offset + lc, p.out_fmt);
            }
        }
}

#define ATGQ_MMA_ROW0(BM) (p.row_base + static_cast<int64_t>(blockIdx.y) * (BM))
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_small(AtgqLinearParams p) { atgq_mma_body<16>(p, ATGQ_MMA_ROW0(16)); }
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_tiled_c2(AtgqLinearParams p) { atgq_mma_body<64>(p, ATGQ_MMA_ROW0(64)); }
// 128 rows. CUDA: 64 accumulators per lane and two k steps of A in flight need the register file of one block per SM
// (at 2 per SM, 128 registers, it spilled). gfx1201: the 128-row body kept 272 B of scratch at any bound, so the block
// runs its rows as two 64-row passes.
#if PQX_HIP
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_tiled_c1(AtgqLinearParams p)
{
    atgq_mma_body<64>(p, ATGQ_MMA_ROW0(128));
    __syncthreads();                                                  // the second pass reuses the shared memory
    atgq_mma_body<64>(p, ATGQ_MMA_ROW0(128) + 64);
}
#else
__global__ __launch_bounds__(kAtgqThreads, 1) void atgq_mma_tiled_c1(AtgqLinearParams p) { atgq_mma_body<128>(p, ATGQ_MMA_ROW0(128)); }
#endif
#undef ATGQ_MMA_ROW0
