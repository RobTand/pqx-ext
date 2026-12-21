#pragma once

// SPDX-License-Identifier: MIT
// Kernel C of pqx_ext._atgq: mode H16 for M > kAtgqMGemv rows. atgq_row_exp writes the power-of-two exponent of each
// (distinct su, row): e = 0 if A == 0 or A is not finite, else floor(log2 A) - 13, A = max_k |RN32(x * su)|. The MMA
// kernels contract a = RN16(q * 2^-e) with the decoded FP16 codewords in FP32 (m16n8k16 on CUDA, the gfx12 WMMA on
// HIP) and store ldexp(FP64(acc) * FP64(sv), e) with one rounding, then the bias; with split-K they write FP32 partials
// that atgq_splitk_reduce sums in slice order before the same epilogue.
// Block: BM rows x 64 columns (4 tiles of one leaf), 8 warps, k steps of 64 (4 k tiles). Per step the 8 warps decode the
// 16 tiles into shared memory as FP16 in [n][k] order and every thread stages 8 consecutive inputs of its rows (one
// 16 B load of x and of su); 2^-e is the product of two normal powers of two per row (exact, as ldexpf).
//   BM 16 (small M): 4 column warps x 2 k warps (two k tiles each), summed in shared memory before the epilogue.
//   BM 64, 128 (tiled, configs c2 and c1): 2 row warps x 4 column warps, BM / 32 m16 tiles per warp.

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

template <int BM>
struct AtgqMmaSmem
{
    __half a[BM][kAtgqMmaLd];                       // RN16(q * 2^-e), [row][k]
    __half b[kAtgqGroupCols][kAtgqMmaLd];           // codewords, [n][k]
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

// The 16 x 16 x 16 product of rows ra.. of As (k offset ko) and columns no.. of Bs
template <int BM>
__device__ __forceinline__ void atgq_mma_16(const AtgqMmaSmem<BM>& sm, int ra, int no, int ko, int lane, float (&acc)[8])
{
#if PQX_HIP
    const pqx_v8h a = *reinterpret_cast<const pqx_v8h*>(&sm.a[ra + (lane & 15)][ko + 8 * (lane >> 4)]);
    const pqx_v8h b = *reinterpret_cast<const pqx_v8h*>(&sm.b[no + (lane & 15)][ko + 8 * (lane >> 4)]);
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

// The K loop of one block for one rate: K2 is a template argument of the whole loop (one switch per block)
template <int BM, int K2>
__device__ __forceinline__ void atgq_mma_kloop(const AtgqLinearParams& p, const AtgqLeaf& L, AtgqMmaSmem<BM>& sm, int64_t row0,
                                               int col0, int ntiles, int tiles_n, int kt_beg, int kt_end, int wn, int wm, int wk,
                                               float (&acc)[BM == 16 ? 1 : BM / 32][8])
{
    constexpr int WK = BM == 16 ? 2 : 1, MT = BM == 16 ? 1 : BM / 32;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int kk8 = threadIdx.x & 7;                                  // this thread's 8 inputs of every staged row
    for (int kt0 = kt_beg; kt0 < kt_end; kt0 += 4)
    {
        __syncthreads();                                              // the previous step's reads are done
        #pragma unroll
        for (int hf = 0; hf < 2; ++hf)                                // decode: warp w -> tiles w and w + 8 of 16
        {
            const int ti = warp + 8 * hf, kk = ti >> 2, tn = ti & 3, kt = kt0 + kk, c = lane >> 2, r = 2 * (lane & 3);
            uint32_t v[4] = { 0u, 0u, 0u, 0u };
            if (kt < kt_end && tn < ntiles)
            {
                const uint32_t* tile = L.trellis + (static_cast<int64_t>(kt) * tiles_n + col0 / 16 + tn) * 4 * L.k2;
                __half2 cw[4];
                atgq_lane_cw<K2>(tile, lane, cw);
                #pragma unroll
                for (int i = 0; i < 4; ++i) v[i] = atgq_h2bits(cw[i]);
            }
            uint32_t* bn0 = reinterpret_cast<uint32_t*>(&sm.b[16 * tn + c][16 * kk + r]);   // (k, k + 1) pairs: 4 B stores
            uint32_t* bn8 = reinterpret_cast<uint32_t*>(&sm.b[16 * tn + c + 8][16 * kk + r]);
            bn0[0] = v[0]; bn0[4] = v[1]; bn8[0] = v[2]; bn8[4] = v[3];
        }
        const int64_t kbase = 16 * static_cast<int64_t>(kt0) + 8 * kk8;
        const uint16_t* arow = p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.k + kbase;
        for (int r = threadIdx.x >> 3; r < BM; r += kAtgqThreads / 8)  // the FP16 operands of atgq_row_exp, 16 B per load
        {
            uint4 a = make_uint4(0, 0, 0, 0);
            if (row0 + r < p.m && kbase < 16 * static_cast<int64_t>(kt_end)) a = *reinterpret_cast<const uint4*>(arow + atgq_a16_row_offset(r, p.k));
            *reinterpret_cast<uint4*>(&sm.a[r][8 * kk8]) = a;
        }
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks)
        {
            if (WK == 2 && (ks >> 1) != wk) continue;
            #pragma unroll
            for (int m = 0; m < MT; ++m)
                atgq_mma_16<BM>(sm, wm * (MT * 16) + 16 * m, 16 * wn, 16 * ks, lane, acc[m]);
        }
    }
}

template <int BM>
__device__ __forceinline__ void atgq_mma_body(const AtgqLinearParams& p)
{
    constexpr int WK = BM == 16 ? 2 : 1, MT = BM == 16 ? 1 : BM / 32;
    __shared__ AtgqMmaSmem<BM> sm;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = blockIdx.x, z = blockIdx.z;
    const int64_t row0 = p.row_base + static_cast<int64_t>(blockIdx.y) * BM;
    const AtgqLeaf L = atgq_pick_leaf(p, atgq_leaf_of_group(p, g));
    const int col0 = (g - L.group_begin) * kAtgqGroupCols, ntiles = (L.n - col0) / 16 < 4 ? (L.n - col0) / 16 : 4;
    const int wn = warp & 3, wm = WK == 2 ? 0 : warp >> 2, wk = WK == 2 ? warp >> 2 : 0;
    const int tiles_k = p.k / 16, tiles_n = L.n / 16;
    int kt_beg, kt_end;
    atgq_slice(tiles_k, z, p.ksplit, kt_beg, kt_end);
    for (int r = threadIdx.x; r < BM; r += kAtgqThreads)
    {
        sm.e[r] = row0 + r < p.m ? p.row_exp[static_cast<int64_t>(L.su_idx) * p.m + row0 + r] : 0;
    }
    float acc[MT][8];
    #pragma unroll
    for (int m = 0; m < MT; ++m)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[m][j] = 0.0f;
    ATGQ_K2_SWITCH(L.k2, (atgq_mma_kloop<BM, K2>(p, L, sm, row0, col0, ntiles, tiles_n, kt_beg, kt_end, wn, wm, wk, acc)));
    if (WK == 2)
    {
        __syncthreads();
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
            const int rr = wm * (MT * 16) + 16 * m + r;
            const int64_t row = row0 + rr;
            const int lc = col0 + 16 * wn + c;
            if (row >= p.m || lc >= L.n) continue;
            const int64_t o = row * p.n_total + L.col_offset + lc;
            if (p.ksplit > 1)
                p.partials[static_cast<int64_t>(z) * p.m * p.n_total + o] = acc[m][j];
            else
            {
                const double y = ldexp(static_cast<double>(acc[m][j]) * static_cast<double>(atgq_h2f(L.sv[lc], L.scale_bf16)), sm.e[rr]);
                atgq_store_f64(p.out, o, y, p.bias, L.col_offset + lc, p.out_fmt);
            }
        }
}

__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_small(AtgqLinearParams p) { atgq_mma_body<16>(p); }
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_tiled_c1(AtgqLinearParams p) { atgq_mma_body<128>(p); }   // 2 per SM
__global__ __launch_bounds__(kAtgqThreads, 2) void atgq_mma_tiled_c2(AtgqLinearParams p) { atgq_mma_body<64>(p); }
