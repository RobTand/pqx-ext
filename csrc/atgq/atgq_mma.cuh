#pragma once

// SPDX-License-Identifier: MIT
// Kernel C of pqx_ext._atgq: mode H16 for M > kAtgqMGemv rows. atgq_row_exp writes the power-of-two exponent of each
// (distinct su, row): e = 0 if A == 0 or A is not finite, else floor(log2 A) - 13, A = max_k |RN32(x * su)|. The MMA
// kernels contract a = RN16(q * 2^-e) with the decoded FP16 codewords in FP32 (m16n8k16 on CUDA, the gfx12 WMMA on
// HIP) and store ldexp(FP64(acc) * FP64(sv), e) with one rounding, then the bias.
// Block: BM rows x 64 columns (4 tiles of one leaf), 8 warps, k steps of 32 (2 k tiles). Per step the 8 warps decode
// the 8 tiles into shared memory as FP16 in [n][k] order and stage the scaled rows; warp tiles are 16 columns wide.
//   BM 16 (small M): 4 column warps x 2 k warps (one k tile each), summed in shared memory before the epilogue.
//   BM 64, 128 (tiled, configs c2 and c1): 2 row warps x 4 column warps, BM / 32 m16 tiles per warp.

#include "atgq/atgq_gemv.cuh"

constexpr int kAtgqMmaBK = 32;
constexpr int kAtgqMmaLdA = kAtgqMmaBK + 8;         // padded row strides (halves)
constexpr int kAtgqMmaLdB = kAtgqMmaBK + 8;

__device__ __forceinline__ int atgq_floor_log2(uint32_t bits)       // |A| bits, finite and nonzero
{
    const int ex = static_cast<int>(bits >> 23);
    if (ex) return ex - 127;
    int lz = 0;
    for (uint32_t m = bits & 0x7FFFFFu; !(m & 0x400000u); m <<= 1) ++lz;
    return -127 - lz;                               // m * 2^-149 with the top set bit of m at 22 - lz
}

// One warp per (su row s, row m)
__global__ __launch_bounds__(kAtgqThreads)
void atgq_row_exp(AtgqLinearParams p)
{
    const int lane = threadIdx.x & 31;
    const int pair = blockIdx.x * kAtgqWarps + (threadIdx.x >> 5);
    if (pair >= p.m * p.num_su) return;
    const int s = pair / p.m, row = pair % p.m;
    int li = 0;
    #pragma unroll
    for (int i = kAtgqMaxLeaves - 1; i >= 0; --i) li = (i < p.num_leaves && p.leaf[i].su_idx == s) ? i : li;
    const AtgqLeaf L = atgq_pick_leaf(p, li);
    uint32_t amax = 0u, bad = 0u;
    for (int k = lane; k < p.k; k += 32)
    {
        const float q = pqx_bf16_fmul(atgq_h2f(p.x[static_cast<int64_t>(row) * p.k + k], p.x_bf16), atgq_h2f(L.su[k], p.scale_bf16));
        const uint32_t b = pqx_bf16_fbits(q) & 0x7FFFFFFFu;
        bad |= b >= 0x7F800000u;
        amax = b > amax ? b : amax;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1)
    {
        const uint32_t ob = pqx_shfl_xor(amax, o), obad = pqx_shfl_xor(bad, o);
        amax = ob > amax ? ob : amax;
        bad |= obad;
    }
    if (lane == 0) p.row_exp[s * p.m + row] = (bad || amax == 0u) ? 0 : atgq_floor_log2(amax) - 13;
}

template <int BM>
struct AtgqMmaSmem
{
    __half a[BM][kAtgqMmaLdA];                      // RN16(q * 2^-e), [row][k]
    __half b[kAtgqGroupCols][kAtgqMmaLdB];          // codewords, [n][k]
    float red[BM == 16 ? 4 : 1][32][8];             // the k-warp partial sums of BM 16
    int e[BM];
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

// The 16 x 16 x 16 product of rows a0.. (As, [row][k] at k offset ko) and columns of Bs (n offset no)
template <int BM>
__device__ __forceinline__ void atgq_mma_16(const AtgqMmaSmem<BM>& sm, int ra, int no, int ko, int lane, float (&acc)[8])
{
#if PQX_HIP
    pqx_v8h a, b;
    const __half* pa = &sm.a[ra + (lane & 15)][ko + 8 * (lane >> 4)];
    const __half* pb = &sm.b[no + (lane & 15)][ko + 8 * (lane >> 4)];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        a[i] = static_cast<_Float16>(__half2float(pa[i]));       // exact: FP16 to FP16 through FP32
        b[i] = static_cast<_Float16>(__half2float(pb[i]));
    }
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
        const uint32_t* pb = reinterpret_cast<const uint32_t*>(&sm.b[no + 8 * h + g][ko + 2 * t]);
        ext_rates::xr_mma16816(a0, a1, a2, a3, pb[0], pb[4], acc[4 * h], acc[4 * h + 1], acc[4 * h + 2], acc[4 * h + 3]);
    }
#endif
}

template <int BM>
__device__ __forceinline__ void atgq_mma_body(const AtgqLinearParams& p)
{
    constexpr int WK = BM == 16 ? 2 : 1, MT = BM == 16 ? 1 : BM / 32;
    __shared__ AtgqMmaSmem<BM> sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x, row0 = blockIdx.y * BM;
    const AtgqLeaf L = atgq_pick_leaf(p, atgq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kAtgqGroupCols, ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    const int wn = warp & 3, wm = WK == 2 ? 0 : warp >> 2, wk = WK == 2 ? warp >> 2 : 0;
    const int tiles_k = p.k / 16, tiles_n = L.n / 16;
    for (int r = threadIdx.x; r < BM; r += kAtgqThreads)
        sm.e[r] = row0 + r < p.m ? p.row_exp[L.su_idx * p.m + row0 + r] : 0;
    float acc[MT][8];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
    __syncthreads();
    for (int kt0 = 0; kt0 < tiles_k; kt0 += 2)
    {
        {   // decode: warp w -> k tile kt0 + (w >> 2), column tile w & 3
            const int kt = kt0 + (warp >> 2), tn = warp & 3, c = lane >> 2, r = 2 * (lane & 3), kb = 16 * (warp >> 2);
            uint32_t v[4] = { 0u, 0u, 0u, 0u };
            if (kt < tiles_k && tn < ntiles)
            {
                const uint32_t* tile = L.trellis + (static_cast<int64_t>(kt) * tiles_n + col0 / 16 + tn) * 4 * L.k2;
                __half2 cw[4];
                ATGQ_K2_SWITCH(L.k2, atgq_lane_cw<K2>(tile, lane, cw));
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = atgq_h2bits(cw[i]);
            }
            __half* bn0 = sm.b[16 * tn + c];
            __half* bn8 = sm.b[16 * tn + c + 8];
            bn0[kb + r] = __ushort_as_half((unsigned short) v[0]);     bn0[kb + r + 1] = __ushort_as_half((unsigned short) (v[0] >> 16));
            bn0[kb + r + 8] = __ushort_as_half((unsigned short) v[1]); bn0[kb + r + 9] = __ushort_as_half((unsigned short) (v[1] >> 16));
            bn8[kb + r] = __ushort_as_half((unsigned short) v[2]);     bn8[kb + r + 1] = __ushort_as_half((unsigned short) (v[2] >> 16));
            bn8[kb + r + 8] = __ushort_as_half((unsigned short) v[3]); bn8[kb + r + 9] = __ushort_as_half((unsigned short) (v[3] >> 16));
        }
        for (int i = threadIdx.x; i < BM * kAtgqMmaBK; i += kAtgqThreads)   // a = RN16(q * 2^-e)
        {
            const int r = i / kAtgqMmaBK, kk = i % kAtgqMmaBK, k = 16 * kt0 + kk;
            uint16_t h = 0;
            if (row0 + r < p.m && k < p.k)
            {
                const float q = pqx_bf16_fmul(atgq_h2f(p.x[static_cast<int64_t>(row0 + r) * p.k + k], p.x_bf16),
                                              atgq_h2f(L.su[k], p.scale_bf16));
                h = pqx_f32_to_f16(ldexpf(q, -sm.e[r]));
            }
            sm.a[r][kk] = __ushort_as_half(h);
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks)
        {
            if (WK == 2 && ks != wk) continue;
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                atgq_mma_16<BM>(sm, wm * (MT * 16) + 16 * m, 16 * wn, 16 * ks, lane, acc[m]);
        }
        __syncthreads();
    }
    if (WK == 2)
    {
        if (wk == 1)
            #pragma unroll
            for (int j = 0; j < 8; ++j) sm.red[wn][lane][j] = acc[0][j];
        __syncthreads();
        if (wk == 1) return;
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[0][j] = acc[0][j] + sm.red[wn][lane][j];
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j)
        {
            int r, c;
            atgq_acc_pos(lane, j, r, c);
            const int row = row0 + wm * (MT * 16) + 16 * m + r, lc = col0 + 16 * wn + c;
            if (row >= p.m || lc >= L.n) continue;
            const double y = ldexp(static_cast<double>(acc[m][j]) * static_cast<double>(atgq_h2f(L.sv[lc], p.scale_bf16)),
                                   sm.e[row - row0]);
            atgq_store_f64(p.out, static_cast<int64_t>(row) * p.n_total + L.col_offset + lc, y, p.bias, L.col_offset + lc, p.out_fmt);
        }
}

__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_small(AtgqLinearParams p) { atgq_mma_body<16>(p); }
__global__ __launch_bounds__(kAtgqThreads, 1) void atgq_mma_tiled_c1(AtgqLinearParams p) { atgq_mma_body<128>(p); }
__global__ __launch_bounds__(kAtgqThreads, 1) void atgq_mma_tiled_c2(AtgqLinearParams p) { atgq_mma_body<64>(p); }
