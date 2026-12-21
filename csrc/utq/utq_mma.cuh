#pragma once

// SPDX-License-Identifier: MIT
// Kernel C of pqx_ext._utq: mode H16 for M > kUtqMGemv rows. utq_row_exp writes the power-of-two exponent of each
// (distinct su, row): e = 0 if A == 0 or A is not finite, else floor(log2 A) - 13, A = max_k |RN32(x * su)|. The MMA
// kernels contract a = RN16(q * 2^-e) with the decoded FP16 codewords in FP32 (m16n8k16 on CUDA, RDNA wave32 WMMA on
// HIP: gfx11 half16 / interleaved D and gfx12 half8 / contiguous D) and store ldexp(FP64(acc) * FP64(sv), e) with one rounding, then the bias; with split-K they write FP32 partials
// that utq_splitk_reduce sums in slice order before the same epilogue.
// Block: BM rows (16, 64, 128) x 64 columns (4 tiles of one leaf), 8 warps, k steps of 64 (4 k tiles). Warp w takes
// column tile w % 4 and k half w / 4 (two k tiles of every step) over all BM rows (BM / 16 m16 tiles); its lanes decode
// the warp's B fragments from the trellis words into registers (no decoded B in shared memory). A = RN16(q * 2^-e) of
// utq_row_exp comes from shared memory, one barrier per step. CUDA at 16 and 64 rows: A and the tiles' words of three
// k steps in a cp.async ring (two steps in flight); otherwise A double-buffered through registers, with the words in
// registers, one step ahead (CUDA 128 rows: two). The two k halves meet in shared memory.

#include "utq/utq_gemv.cuh"

#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && __CUDA_ARCH__ < 800
    #error "pqx_ext._utq requires CUDA sm_80 or newer (cp.async.cg and m16n8k16 MMA)"
#endif

constexpr int kUtqMmaBK = 64;
constexpr int kUtqMmaLd = kUtqMmaBK + 8;          // padded row stride (halves): 144 B, rows stay 16 B aligned

__device__ __forceinline__ int utq_floor_log2(uint32_t bits)       // |A| bits, finite and nonzero
{
    const int ex = static_cast<int>(bits >> 23);
    if (ex) return ex - 127;
    int lz = 0;
    for (uint32_t m = bits & 0x7FFFFFu; !(m & 0x400000u); m <<= 1) ++lz;
    return -127 - lz;                               // m * 2^-149 with the top set bit of m at 22 - lz
}

__device__ __forceinline__ float utq_pow2(int e) { return pqx_bf16_ffrom(static_cast<uint32_t>(e + 127) << 23); }   // normal e

// One row m across all distinct su rows s = 0 .. num_su - 1: the row exponent e, then the FP16 operands
// a = RN16(RN32(x * su) * 2^-e) of the whole row (the scale as two normal powers of two, exact; one RN16 rounding),
// so the MMA/BLAS loads A instead of converting it per strip.
// Single-load-x staging: x[row] is read once from global memory and reused across all distinct su rows (saves 3x on QKV,
// 2x on gate_up). K <= 4096 holds x in registers (0 smem), 4096 < K <= 16384 holds raw uint4 x in bank-conflict-free
// dynamic smem (<= 32 KB: 20 KB for K=9728 -> 3-4 blocks/SM/CU), and K > 16384 falls back to the 2-pass global read.
__device__ __forceinline__ uint4 utq_pack_q8(const float (&q)[8], float s1, float s2)
{
    uint32_t o[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const uint32_t lo = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pqx_bf16_fmul_hw(pqx_bf16_fmul_hw(q[2 * j], s1), s2))));
        const uint32_t hi = static_cast<uint32_t>(__half_as_ushort(__float2half_rn(pqx_bf16_fmul_hw(pqx_bf16_fmul_hw(q[2 * j + 1], s1), s2))));
        o[j] = lo | (hi << 16);
    }
    return make_uint4(o[0], o[1], o[2], o[3]);
}

__device__ __forceinline__ void utq_eval_q8(uint4 xa, uint4 sa, int x_bf16, int s_bf16,
                                             float (&q)[8], uint32_t& amax, uint32_t& bad)
{
    const uint32_t xw[4] = { xa.x, xa.y, xa.z, xa.w }, sw[4] = { sa.x, sa.y, sa.z, sa.w };
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const uint16_t xh = static_cast<uint16_t>(xw[j >> 1] >> (16 * (j & 1)));
        const uint16_t sh = static_cast<uint16_t>(sw[j >> 1] >> (16 * (j & 1)));
        const float qv = pqx_bf16_fmul_hw(utq_h2f(xh, x_bf16), utq_h2f(sh, s_bf16));
        q[j] = qv;
        const uint32_t b = pqx_bf16_fbits(qv) & 0x7FFFFFFFu;
        bad |= b >= 0x7F800000u;
        amax = b > amax ? b : amax;
    }
}

__device__ __forceinline__ uint4 utq_pack_xs8(uint4 xa, uint4 sa, int x_bf16, int s_bf16, float s1, float s2)
{
    const uint32_t xw[4] = { xa.x, xa.y, xa.z, xa.w }, sw[4] = { sa.x, sa.y, sa.z, sa.w };
    float qtmp[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        const uint16_t xh = static_cast<uint16_t>(xw[j >> 1] >> (16 * (j & 1)));
        const uint16_t sh = static_cast<uint16_t>(sw[j >> 1] >> (16 * (j & 1)));
        qtmp[j] = pqx_bf16_fmul_hw(utq_h2f(xh, x_bf16), utq_h2f(sh, s_bf16));
    }
    return utq_pack_q8(qtmp, s1, s2);
}

__device__ __forceinline__ void utq_row_exp_row(const UtqLinearParams& p, int64_t row, int s_beg, int s_end,
                                                 bool use_q_smem, bool use_x_smem,
                                                 int lane, int warp,
                                                 uint32_t (&s_max)[kUtqWarps], uint32_t (&s_bad)[kUtqWarps], int& s_e,
                                                 uint4* s_x)
{
    const uint4* xr = reinterpret_cast<const uint4*>(p.x + row * p.k);
    const int64_t nvec = p.k / 8;
    const int64_t v0 = threadIdx.x;
    const int64_t v1 = threadIdx.x + kUtqThreads;
    uint4 x0 = make_uint4(0u, 0u, 0u, 0u), x1 = make_uint4(0u, 0u, 0u, 0u);
    if (p.k <= 4096)
    {
        if (v0 < nvec) x0 = xr[v0];
        if (v1 < nvec) x1 = xr[v1];
    }
    else if (use_x_smem)
    {
        int iter = 0;
        for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads, ++iter)
            s_x[iter * kUtqThreads + threadIdx.x] = xr[v];
    }
    float4* s_q = reinterpret_cast<float4*>(s_x);
    for (int s = s_beg; s < s_end; ++s)
    {
        int li = 0;
        #pragma unroll
        for (int i = kUtqMaxLeaves - 1; i >= 0; --i) li = (i < p.num_leaves && p.leaf[i].su_idx == s) ? i : li;
        const UtqLeaf L = utq_pick_leaf(p, li);
        const uint4* sr = reinterpret_cast<const uint4*>(L.su);
        uint32_t amax = 0u, bad = 0u;
        float q0[8], q1[8];
        if (p.k <= 4096)
        {
            if (v0 < nvec) utq_eval_q8(x0, sr[v0], p.x_bf16, L.scale_bf16, q0, amax, bad);
            if (v1 < nvec) utq_eval_q8(x1, sr[v1], p.x_bf16, L.scale_bf16, q1, amax, bad);
        }
        else if (use_q_smem)
        {
            for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads)
            {
                float qtmp[8];
                utq_eval_q8(xr[v], sr[v], p.x_bf16, L.scale_bf16, qtmp, amax, bad);
                s_q[2 * v]     = make_float4(qtmp[0], qtmp[1], qtmp[2], qtmp[3]);
                s_q[2 * v + 1] = make_float4(qtmp[4], qtmp[5], qtmp[6], qtmp[7]);
            }
        }
        else if (use_x_smem)
        {
            int iter = 0;
            for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads, ++iter)
            {
                float qtmp[8];
                utq_eval_q8(s_x[iter * kUtqThreads + threadIdx.x], sr[v], p.x_bf16, L.scale_bf16, qtmp, amax, bad);
            }
        }
        else
        {
            for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads)
            {
                float qtmp[8];
                utq_eval_q8(xr[v], sr[v], p.x_bf16, L.scale_bf16, qtmp, amax, bad);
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
            p.row_exp[static_cast<int64_t>(s) * p.m + row] = s_e;
        }
        __syncthreads();
        if (p.a16 != nullptr)
        {
            const int e = s_e, e1 = -e < 127 ? -e : 127;                    // -e >= -114: e1 normal, -e - e1 in 0..35
            const float s1 = utq_pow2(e1), s2 = utq_pow2(-e - e1);
            uint4* ar = reinterpret_cast<uint4*>(p.a16 + (static_cast<int64_t>(s) * p.m + row) * p.k);
            if (p.k <= 4096)
            {
                if (v0 < nvec) ar[v0] = utq_pack_q8(q0, s1, s2);
                if (v1 < nvec) ar[v1] = utq_pack_q8(q1, s1, s2);
            }
            else if (use_q_smem)
            {
                for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads)
                {
                    const float4 f0 = s_q[2 * v], f1 = s_q[2 * v + 1];
                    const float qtmp[8] = { f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w };
                    ar[v] = utq_pack_q8(qtmp, s1, s2);
                }
            }
            else if (use_x_smem)
            {
                int iter = 0;
                for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads, ++iter)
                    ar[v] = utq_pack_xs8(s_x[iter * kUtqThreads + threadIdx.x], sr[v], p.x_bf16, L.scale_bf16, s1, s2);
            }
            else
            {
                for (int64_t v = threadIdx.x; v < nvec; v += kUtqThreads)
                    ar[v] = utq_pack_xs8(xr[v], sr[v], p.x_bf16, L.scale_bf16, s1, s2);
            }
        }
        __syncthreads();                                              // s_max, s_bad, s_e are reused by the next su/row
    }
}

// Blocks over rows m (grid.x) and optionally distinct su (grid.y > 1 for small M < 128 so small batches keep full SM
// parallelism; grid.y == 1 for large M >= 128 so x is read once across all distinct su)
__global__ __launch_bounds__(kUtqThreads)
void utq_row_exp(UtqLinearParams p)
{
    extern __shared__ uint4 s_x[];
    __shared__ uint32_t s_max[kUtqWarps], s_bad[kUtqWarps];
    __shared__ int s_e;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int s_beg = gridDim.y > 1 ? static_cast<int>(blockIdx.y) : 0;
    const int s_end = gridDim.y > 1 ? s_beg + 1 : p.num_su;
    const bool use_q_smem = (p.a16 != nullptr) && (p.num_su == 1) && p.k > 4096 && p.k <= 12288;
    const bool use_x_smem = !use_q_smem && p.k > 4096 && p.k <= 16384 &&
                            ((gridDim.y == 1 && p.num_su > 1) || (p.a16 != nullptr && p.m >= 512));
    for (int64_t row = blockIdx.x; row < p.m; row += gridDim.x)      // grid-stride
        utq_row_exp_row(p, row, s_beg, s_end, use_q_smem, use_x_smem, lane, warp, s_max, s_bad, s_e, s_x);
}

// CUDA at 16 and 64 rows: A and the trellis tiles of 3 k steps in a cp.async ring (utq_mma_kloop_ring); otherwise A
// double-buffered from registers (utq_mma_kloop)
template <int BM>
constexpr bool utq_mma_ring() { return !PQX_HIP && BM <= 64; }

template <int BM>
union UtqMmaSmem
{
    struct
    {
        __half a[utq_mma_ring<BM>() ? 3 : 2][BM][kUtqMmaLd];     // RN16(q * 2^-e), [row][k] of a k step
        uint4 tw[utq_mma_ring<BM>() ? 3 : 1][16][16];              // ring: tile wn + 4 kk of a k step, 16 B chunks (k2 <= 16)
    } s;
    float red[BM][kUtqGroupCols];                  // the k-half 1 sums, after the K loop
};

// Fragment element j of warp tile accumulator -> (row, column) within the 16 x 16 warp tile
__device__ __forceinline__ void utq_acc_pos(int lane, int j, int& r, int& c)
{
#if PQX_HIP
#if defined(__GFX11__)
    r = 2 * j + (lane >> 4);                        // gfx11 D: column lane % 16, interleaved rows 2 j + (lane / 16)
#else
    r = 8 * (lane >> 4) + j;                        // gfx12 D: column lane % 16, rows 8 (lane / 16) .. + 7
#endif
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
struct UtqMmaWords
{
    uint32_t u[8];
};

template <int K2>
struct UtqMmaMeta
{
    uint32_t m[4];
    __device__ __forceinline__ explicit UtqMmaMeta(int lane)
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
__device__ __forceinline__ void utq_mma_load_b(const uint32_t* tile, const UtqMmaMeta<K2>& mt, UtqMmaWords<K2>& w)
{
    #pragma unroll
    for (int j = 0; j < 4; ++j) { w.u[2 * j] = tile[mt.m[j] & 63u]; w.u[2 * j + 1] = tile[(mt.m[j] >> 6) & 63u]; }
}

template <int K2>
__device__ __forceinline__ pqx_v8h utq_mma_decode_b(const UtqMmaWords<K2>& w, const UtqMmaMeta<K2>& mt)
{
    uint32_t h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        uint32_t wa, wb;
        pqx_ring_pair_words<K2>(w.u[2 * j], w.u[2 * j + 1], mt.m[j], wa, wb);
        h[j] = utq_h2bits(utq_cw2(wa, wb));
    }
    pqx_v8h b;
    __builtin_memcpy(&b, h, sizeof b);
    return b;
}
#else
// m16n8k16 B: lane L = 4 g + t decodes its own 8 windows (utq_lane_cw order): b0, b1 of n8 half 0, then of half 1
template <int K2>
struct UtqMmaWords
{
    PqxRingWords<K2> r;
};

template <int K2>
struct UtqMmaMeta
{
    uint32_t m, m3;
    __device__ __forceinline__ explicit UtqMmaMeta(int lane)
        : m(pqx_ring_lane_meta(K2, lane)), m3(K2 >= 14 ? pqx_ring_lane_meta(K2, lane, 3) : 0u) {}
};

template <int K2>
__device__ __forceinline__ void utq_mma_load_b(const uint32_t* tile, const UtqMmaMeta<K2>& mt, UtqMmaWords<K2>& w)
{
    pqx_ring_load<K2>(tile, mt.m, mt.m3, w.r);
}

template <int K2>
__device__ __forceinline__ void utq_mma_decode_b(const UtqMmaWords<K2>& w, const UtqMmaMeta<K2>& mt, uint32_t (&b)[4])
{
    uint32_t win[8];
    pqx_ring_extract8_words<K2>(w.r, mt.m, win, mt.m3);
    #pragma unroll
    for (int i = 0; i < 4; ++i) b[i] = utq_h2bits(utq_cw2(win[2 * i], win[2 * i + 1]));
}
#endif

// What a thread stages into shared memory per k step: A rows (16 B of 8 inputs each), and its warp's 2 tiles' words
template <int BM, int K2>
struct UtqMmaStage
{
    static constexpr int kRowsPerThread = (BM * 8 + kUtqThreads - 1) / kUtqThreads;   // 16 B loads of the BM x 64 step
    uint4 a[kRowsPerThread];
    UtqMmaWords<K2> w[2];
};

// Issue the global loads of k step kt0: A rows of utq_row_exp, and the words of tiles (kt0 + 2 wk + h, wn)
template <int BM, int K2>
__device__ __forceinline__ void utq_mma_fetch(const UtqLinearParams& p, const UtqLeaf& L, int64_t row0, int col0, int ntiles,
                                               int tiles_n, int kt0, int kt_end, int wn, int wk, const UtqMmaMeta<K2>& mt,
                                               UtqMmaStage<BM, K2>& st)
{
    const int64_t kbase = 16 * static_cast<int64_t>(kt0) + 8 * (threadIdx.x & 7);
    const uint16_t* arow = p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.k + kbase;
    #pragma unroll
    for (int i = 0; i < UtqMmaStage<BM, K2>::kRowsPerThread; ++i)
    {
        const int r = (threadIdx.x >> 3) + (kUtqThreads / 8) * i;
        st.a[i] = make_uint4(0, 0, 0, 0);
        if (r < BM && row0 + r < p.m && kbase < 16 * static_cast<int64_t>(kt_end))
            st.a[i] = *reinterpret_cast<const uint4*>(arow + utq_a16_row_offset(r, p.k));
    }
    if (wn < ntiles)
        #pragma unroll
        for (int h = 0; h < 2; ++h)
        {
            const int kt = kt0 + 2 * wk + h;
            if (kt < kt_end)
                utq_mma_load_b<K2>(L.trellis + (static_cast<int64_t>(kt) * tiles_n + col0 / 16 + wn) * 4 * K2, mt, st.w[h]);
        }
}

template <int BM, int K2>
__device__ __forceinline__ void utq_mma_stage_a(UtqMmaSmem<BM>& sm, int buf, const UtqMmaStage<BM, K2>& st)
{
    #pragma unroll
    for (int i = 0; i < UtqMmaStage<BM, K2>::kRowsPerThread; ++i)
    {
        const int r = (threadIdx.x >> 3) + (kUtqThreads / 8) * i;
        if (r < BM) *reinterpret_cast<uint4*>(&sm.s.a[buf][r][8 * (threadIdx.x & 7)]) = st.a[i];
    }
}

// The K loop of one block for one rate. Warp w: column tile wn = w % 4 of the group, k half wk = w / 4 (k tiles
// 2 wk, 2 wk + 1 of every 4-tile step), all BM rows (BM / 16 m16 tiles). Its lanes decode the warp's B fragments from
// the trellis words in registers (no shared-memory B); A comes from shared memory, double-buffered: one barrier per
// step. utq_mma_stages register stages: the loads of step k + stages - 1 are in flight while step k's MMAs run. CUDA
// (128 rows): 3 (with 2, GB10 stalled on the A loads of the next step at 28 % issue, ncu f9f9bjiuBmq); gfx1201: 2 (VGPRs).
template <int BM>
constexpr int utq_mma_stages() { return PQX_HIP ? 2 : 3; }

// The MMAs of k tile kt0 + ks (ks = 2 wk + h) of one warp: B decoded from the tile words w, A from shared buffer abuf
template <int BM, int K2>
__device__ __forceinline__ void utq_mma_ktile(const UtqMmaWords<K2>& w, const UtqMmaMeta<K2>& mt, const __half (&abuf)[BM][kUtqMmaLd],
                                               int ks, int lane, float (&acc)[BM / 16][8])
{
    constexpr int MT = BM / 16;
#if PQX_HIP
#if defined(__GFX11__)
    // RDNA 3 / 3.5 (gfx11): each lane decodes half of K (k = 0..7 on lanes 0..15, k = 8..15 on lanes 16..31), then
    // exchanges with lane ^ 16 (same column lane & 15, warp-uniform active mask) to form the full half16 B operand.
    const pqx_v8h b8 = utq_mma_decode_b<K2>(w, mt);
    uint32_t bh[4], b16[8];
    __builtin_memcpy(bh, &b8, sizeof bh);
    const bool hi = (lane & 16) != 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        const uint32_t o = pqx_shfl_xor(bh[j], 16);
        b16[j] = hi ? o : bh[j];                    // k = 0..7
        b16[j + 4] = hi ? bh[j] : o;                // k = 8..15
    }
    pqx_v16h b;
    __builtin_memcpy(&b, b16, sizeof b);
    #pragma unroll
    for (int m = 0; m < MT; ++m)
    {
        // kUtqMmaLd = 72 halves (144 B): rows are 16 B aligned, not 32 B aligned. Load two 16 B aligned uint4s.
        const uint4* ap = reinterpret_cast<const uint4*>(&abuf[16 * m + (lane & 15)][16 * ks]);
        const uint4 a2[2] = { ap[0], ap[1] };
        pqx_v16h a;
        __builtin_memcpy(&a, a2, sizeof a);
        pqx_v8f c;
        #pragma unroll
        for (int i = 0; i < 8; ++i) c[i] = acc[m][i];
        c = pqx_wmma_f16(a, b, c);
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i] = c[i];
    }
#else
    const pqx_v8h b = utq_mma_decode_b<K2>(w, mt);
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
#endif
#else
    uint32_t b[4];
    utq_mma_decode_b<K2>(w, mt, b);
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
// copies of step j have landed and slot (j - 1) % 3 is free for step j + 2. The MMA order is that of utq_mma_kloop.
template <int BM, int K2>
__device__ __forceinline__ void utq_mma_kloop_ring(const UtqLinearParams& p, const UtqLeaf& L, UtqMmaSmem<BM>& sm, int64_t row0,
                                                    int col0, int ntiles, int tiles_n, int kt_beg, int kt_end, int wn, int wk,
                                                    float (&acc)[BM / 16][8])
{
    constexpr int S = 3;
    const int lane = threadIdx.x & 31;
    const UtqMmaMeta<K2> mt(lane);
    const int steps = (kt_end - kt_beg + 3) / 4;
    const uint16_t* arows = p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.k;
    const auto issue = [&](int j)
    {
        const int slot = j % S, kt0 = kt_beg + 4 * j;
        #pragma unroll
        for (int c = threadIdx.x; c < BM * 8; c += kUtqThreads)
        {
            const int r = c >> 3;
            const int64_t k = 16 * static_cast<int64_t>(kt0) + 8 * (c & 7);
            const bool ok = row0 + r < p.m && k < 16 * static_cast<int64_t>(kt_end);
            pqx_cp16z(&sm.s.a[slot][r][8 * (c & 7)], ok ? arows + utq_a16_row_offset(r, p.k) + k : p.a16, ok);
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
                UtqMmaWords<K2> w;
                utq_mma_load_b<K2>(reinterpret_cast<const uint32_t*>(sm.s.tw[slot][wn + 4 * ks]), mt, w);
                utq_mma_ktile<BM, K2>(w, mt, sm.s.a[slot], ks, lane, acc);
            }
    }
    pqx_cp_wait<0>();                                                 // no copy in flight when red reuses the ring
}
#endif

template <int BM, int K2>
__device__ __forceinline__ void utq_mma_kloop(const UtqLinearParams& p, const UtqLeaf& L, UtqMmaSmem<BM>& sm, int64_t row0,
                                               int col0, int ntiles, int tiles_n, int kt_beg, int kt_end, int wn, int wk,
                                               float (&acc)[BM / 16][8])
{
    constexpr int AHEAD = 4 * (utq_mma_stages<BM>() - 1);         // k tiles between a step and its loads
    const int lane = threadIdx.x & 31;
    const UtqMmaMeta<K2> mt(lane);
    if (kt_beg >= kt_end) return;
    // one k step from stage cur (A already in shared buffer buf): the loads of step kt0 + AHEAD into stage far, then
    // the MMAs, then the next step's A (stage nxt) into buffer buf ^ 1. Stages rotate by name (no stage is copied: a
    // copied 128 B stage went to scratch at 128 rows on gfx1201)
    const auto step = [&](int kt0, int buf, UtqMmaStage<BM, K2>& cur, UtqMmaStage<BM, K2>& nxt, UtqMmaStage<BM, K2>& far) -> bool
    {
        const bool more = kt0 + 4 < kt_end;
        if (kt0 + AHEAD < kt_end) utq_mma_fetch<BM, K2>(p, L, row0, col0, ntiles, tiles_n, kt0 + AHEAD, kt_end, wn, wk, mt, far);
        if (wn < ntiles)
            #pragma unroll
            for (int h = 0; h < 2; ++h)
            {
                const int ks = 2 * wk + h;
                if (kt0 + ks < kt_end) utq_mma_ktile<BM, K2>(cur.w[h], mt, sm.s.a[buf], ks, lane, acc);
            }
        if (more) utq_mma_stage_a<BM, K2>(sm, buf ^ 1, nxt);
        __syncthreads();                                              // the next buffer is staged; this one is read
        return more;
    };
    UtqMmaStage<BM, K2> s0{}, s1{};
    utq_mma_fetch<BM, K2>(p, L, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wk, mt, s0);
    if constexpr (utq_mma_stages<BM>() == 3)
    {
        UtqMmaStage<BM, K2> s2{};
        if (kt_beg + 4 < kt_end) utq_mma_fetch<BM, K2>(p, L, row0, col0, ntiles, tiles_n, kt_beg + 4, kt_end, wn, wk, mt, s1);
        utq_mma_stage_a<BM, K2>(sm, 0, s0);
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
        utq_mma_stage_a<BM, K2>(sm, 0, s0);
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
__device__ __forceinline__ void utq_mma_body(const UtqLinearParams& p, int64_t row0)
{
    constexpr int MT = BM / 16;
    __shared__ UtqMmaSmem<BM> sm;
    __shared__ int s_e[BM];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x, z = blockIdx.z;
    const UtqLeaf L = utq_pick_leaf(p, utq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kUtqGroupCols, ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    const int wn = warp & 3, wk = warp >> 2;
    const int tiles_k = p.k / 16, tiles_n = L.n / 16;
    int kt_beg, kt_end;
    utq_slice(tiles_k, z, p.ksplit, kt_beg, kt_end);
    for (int r = threadIdx.x; r < BM; r += kUtqThreads)
        s_e[r] = row0 + r < p.m ? p.row_exp[static_cast<int64_t>(L.su_idx) * p.m + row0 + r] : 0;
    float acc[MT][8];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
#if !PQX_HIP
    if constexpr (utq_mma_ring<BM>())
    {
        UTQ_K2_SWITCH(L.k2, (utq_mma_kloop_ring<BM, K2>(p, L, sm, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wk, acc)));
    }
    else
#endif
    {
        UTQ_K2_SWITCH(L.k2, (utq_mma_kloop<BM, K2>(p, L, sm, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wk, acc)));
    }
    __syncthreads();                                                  // the K loop's A reads are done: red reuses a
    if (wk == 1)
        #pragma unroll
        for (int m = 0; m < MT; ++m)
            #pragma unroll
            for (int j = 0; j < 8; ++j)
            {
                int r, c;
                utq_acc_pos(lane, j, r, c);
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
            utq_acc_pos(lane, j, r, c);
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
                const double y = ldexp(static_cast<double>(s) * static_cast<double>(utq_h2f(L.sv[lc], L.scale_bf16)), s_e[rr]);
                utq_store_f64(p.out, o, y, p.bias, L.col_offset + lc, p.out_fmt);
            }
        }
}

#define UTQ_MMA_ROW0(BM) (p.row_base + static_cast<int64_t>(blockIdx.y) * (BM))
__global__ __launch_bounds__(kUtqThreads, 2) void utq_mma_small(UtqLinearParams p) { utq_mma_body<16>(p, UTQ_MMA_ROW0(16)); }
__global__ __launch_bounds__(kUtqThreads, 2) void utq_mma_tiled_c2(UtqLinearParams p) { utq_mma_body<64>(p, UTQ_MMA_ROW0(64)); }
// 128 rows. CUDA: 64 accumulators per lane and two k steps of A in flight need the register file of one block per SM
// (at 2 per SM, 128 registers, it spilled). gfx1201: the 128-row body kept 272 B of scratch at any bound, so the block
// runs its rows as two 64-row passes.
#if PQX_HIP
__global__ __launch_bounds__(kUtqThreads, 2) void utq_mma_tiled_c1(UtqLinearParams p)
{
    utq_mma_body<64>(p, UTQ_MMA_ROW0(128));
    __syncthreads();                                                  // the second pass reuses the shared memory
    utq_mma_body<64>(p, UTQ_MMA_ROW0(128) + 64);
}
#else
__global__ __launch_bounds__(kUtqThreads, 1) void utq_mma_tiled_c1(UtqLinearParams p) { utq_mma_body<128>(p, UTQ_MMA_ROW0(128)); }
#endif
#undef UTQ_MMA_ROW0
