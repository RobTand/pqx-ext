#pragma once

// SPDX-License-Identifier: MIT
// The fused mode H16 tiles of pqx_ext._urtq: one launch decodes the trellis, contracts it with the FP16 operands and stores
// the exact epilogue. A block computes BM rows x 128 columns (8 trellis tiles of one leaf) in k steps of 32, k ascending;
// up to 1,024 rows sweep all leaves together, so their A rows stay in L2. urtq_tile_x scales x * su to A itself; urtq_tile_s,
// _m and _l read the a16 rows of urtq_row_exp. Which tile serves M rows: urtq_tile_of (urtq_guards.h).

#include <type_traits>
#include "urtq/urtq_mma.cuh"

constexpr int kUrtqTileLd = kUrtqTileBN + 8;          // padded row of the staged FP32 sums: no bank conflicts
constexpr const UrtqTileSpec (&kUrtqTile)[kUrtqTiles] = PQX_HIP ? kUrtqTilesGfx1201 : kUrtqTilesSm121a;

// Exact mode H16 epilogue of HR rows of FP32 sums in shared rows s[r][kUrtqTileLd]. A thread serves 4 columns of one leaf and
// reads their scales and bias once: one FP32 product by sv 2^e and one RNE; ties and range edges take urtq_h16_elem_* (one
// cold copy; IEEE FP64 fallback only on zero/nonfinite edges in urtq_params.cuh). ksplit > 1 stores the sums as partials.
template <int HR>
struct UrtqTileEpi
{
    int cc = 4 * (threadIdx.x & 31), gc, su = 0, emin = 255, emax = 0;
    uint32_t sv[4] = {}, bw[4] = {};

    // gc_: the output column of the thread's first column (cc in the tile), or -1 past the leaf. The leaf is picked again
    // from it, so one register crosses the K loop
    __device__ __forceinline__ UrtqTileEpi(const UrtqLinearParams& p, int gc_) : gc(gc_)
    {
        if (gc < 0) return;
        const UrtqLeaf L = urtq_pick_leaf(p, urtq_leaf_of_col(p, gc));
        su = L.su_idx;
        const uint2 v = *reinterpret_cast<const uint2*>(L.sv + (gc - L.col_offset));
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            sv[i] = pqx_bf16_fbits(urtq_h2f(static_cast<uint16_t>((i < 2 ? v.x : v.y) >> (16 * (i & 1))), L.scale_bf16));
            const int e = (sv[i] >> 23) & 0xFF;
            emin = e < emin ? e : emin;
            emax = e > emax ? e : emax;
        }
        if (!p.bias) return;
        if (p.out_fmt == kUrtqOutF32)
        {
            const uint4 b = *reinterpret_cast<const uint4*>(static_cast<const float*>(p.bias) + gc);
            bw[0] = b.x; bw[1] = b.y; bw[2] = b.z; bw[3] = b.w;
        }
        else
        {
            const uint2 b = *reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(p.bias) + gc);
            bw[0] = b.x & 0xFFFFu; bw[1] = b.x >> 16; bw[2] = b.y & 0xFFFFu; bw[3] = b.y >> 16;
        }
    }

    __device__ __forceinline__ void rows(const UrtqLinearParams& p, const int32_t* row_exp, const float* s, int row0) const
    {
        const bool f32 = p.out_fmt == kUrtqOutF32, bf = p.out_fmt == kUrtqOutBF16;
        #pragma unroll 1
        for (int r = threadIdx.x >> 5; gc >= 0 && r < HR; r += kUrtqWarps)
        {
            const int row = row0 + r;
            const int64_t o = static_cast<int64_t>(row) * p.n_total + gc;
            if (row >= p.m) break;
            const float4 v4 = *reinterpret_cast<const float4*>(s + r * kUrtqTileLd + cc);
            if (p.ksplit > 1)
            {
                const int p_col0 = p.leaf[0].col_offset;
                const int p_cols = (p.leaf[p.num_leaves - 1].col_offset + p.leaf[p.num_leaves - 1].n) - p_col0;
                const int64_t po = static_cast<int64_t>(row) * p_cols + (gc - p_col0);
                *reinterpret_cast<float4*>(p.partials + static_cast<int64_t>(blockIdx.z) * p.m * p_cols + po) = v4;
                continue;
            }
            const float v[4] = {v4.x, v4.y, v4.z, v4.w};
            const int e = row_exp[row];
            bool ok = emin >= 1 && emax <= 254 && emin + e >= 1 && emax + e <= 254;
            uint32_t w[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) w[i] = pqx_bf16_fbits(pqx_bf16_fmul_hw(v[i], pqx_bf16_ffrom(sv[i] + (static_cast<uint32_t>(e) << 23))));
            if (bf)                                                      // the common format first; each branch rounds all four
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const uint32_t a = w[i] & 0x7FFFFFFFu;
                    ok = ok && a >= 0x00800000u && a < 0x7F800000u && (w[i] & 0xFFFFu) != 0x8000u;
                    w[i] = (w[i] + 0x7FFFu + ((w[i] >> 16) & 1u)) >> 16;
                }
            else
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const uint32_t a = w[i] & 0x7FFFFFFFu, h = a - 0x38000000u;
                    ok = ok && (f32 ? a >= 0x00800000u && a < 0x7F800000u : a >= 0x38800000u && a < 0x477FE000u && (w[i] & 0x1FFFu) != 0x1000u);
                    w[i] = f32 ? w[i] : ((w[i] >> 16) & 0x8000u) | ((h + 0x0FFFu + ((h >> 13) & 1u)) >> 13);
                }
            if (__builtin_expect(!ok, 0))
                #pragma unroll 1
                for (int i = 0; i < 4; ++i)                              // selects of values keep w and sv out of local memory
                {
                    uint32_t b = 0u;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) b |= i == j ? sv[j] : 0u;
                    const float si = s[r * kUrtqTileLd + cc + i], svi = pqx_bf16_ffrom(b);
                    const uint32_t x = f32 ? pqx_bf16_fbits(urtq_h16_elem_f32(si, svi, e)) : urtq_h16_elem_16(si, svi, e, bf);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) w[j] = i == j ? x : w[j];
                }
            if (p.bias)
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                {
                    const float y = pqx_bf16_fadd(f32 ? pqx_bf16_ffrom(w[i]) : urtq_h2f(static_cast<uint16_t>(w[i]), bf),
                                                  f32 ? pqx_bf16_ffrom(bw[i]) : urtq_h2f(static_cast<uint16_t>(bw[i]), bf));
                    w[i] = f32 ? pqx_bf16_fbits(y) : bf ? pqx_f32_to_bf16(y) : pqx_f32_to_f16(y);
                }
            if (f32) pqx_stream_store_u4(static_cast<float*>(p.out) + o, make_uint4(w[0], w[1], w[2], w[3]));
            else pqx_stream_store_u2(static_cast<uint16_t*>(p.out) + o, make_uint2(w[0] | (w[1] << 16), w[2] | (w[3] << 16)));
        }
    }
};

// The first row and the 128-column tile of block bid of a grid of cols tile columns: groups of up to 1,024 rows sweep the
// columns together
template <int BM>
__device__ __forceinline__ void urtq_tile_pos(int bid, int blocks, int cols, int& row0, int& col)
{
    constexpr int GM = BM < 128 ? 8 : 1024 / BM;
    const int group = bid / (GM * cols), in = bid % (GM * cols), rest = blocks / cols - group * GM, gm = rest < GM ? rest : GM;
    row0 = (group * GM + in % gm) * BM;
    col = in / gm;
}

#if !PQX_HIP
// The m16n8 fragments of a block (lane 4 g + t: rows g and g + 8, columns 2 t and 2 t + 1; warps as rows of WNs) into the
// padded shared rows, HR rows per pass, and their epilogue
template <int BM, int WNs, int HR, int MI, int NI>
__device__ __forceinline__ void urtq_tile_epilogue(const UrtqLinearParams& p, const UrtqTileEpi<HR>& epi, const int32_t* row_exp,
                                                   uint8_t* smem, int row0, const float (&acc)[MI][NI][4])
{
    float* s = reinterpret_cast<float*>(smem);
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, wrow = warp / WNs * 16 * MI;
    #pragma unroll 1
    for (int pass = 0; pass < BM / HR; ++pass)
    {
        __syncthreads();
        if (wrow / HR == pass)
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
                #pragma unroll
                for (int ni = 0; ni < NI; ++ni)
                {
                    float* row = s + (wrow % HR + mi * 16 + (lane >> 2)) * kUrtqTileLd + 8 * (warp % WNs * NI + ni) + 2 * (lane & 3);
                    *reinterpret_cast<float2*>(row) = make_float2(acc[mi][ni][0], acc[mi][ni][1]);
                    *reinterpret_cast<float2*>(row + 8 * kUrtqTileLd) = make_float2(acc[mi][ni][2], acc[mi][ni][3]);
                }
        __syncthreads();
        epi.rows(p, row_exp, s, row0 + pass * HR);
    }
}

// sm_121a. 8 warps as WMs x WNs; operand rows of 64 B (32 FP16) in shared memory, a cp.async ring, one barrier per k step.
// 128 and 256 rows: the warps decode the B tile together, once per block, into shared memory. Between two barriers a warp
// runs the MMAs of half a step on each side of the loop edge, and between those MMAs, piece by piece: the copies of the
// A rows of step j + 2 and the words of step j + 3, and its share of the B tile of the step after the next barrier. The
// tensor core takes an MMA of a sub-core every 16 cycles, so the integer work fits in its shadow only when it is spread.
// One K loop serves every rate (pair constants, no switch): of 12 copies ptxas scheduled 5 well and 7 at 0.85x (f9m3mfcCkdd).
template <int BM>
struct UrtqTileShared
{
    static constexpr int WMs = BM / 64, WNs = kUrtqWarps / WMs, WM = 64, WN = kUrtqTileBN / WNs, MI = 4, NI = WN / 8, NMMA = MI * NI;
    static constexpr int NT = kUrtqTileBN / 16, ROW = 64, NR = BM / 64, HR = 64;
    static constexpr int OFF_B = 3 * BM * ROW, OFF_W = OFF_B + 2 * kUrtqTileBN * ROW;

    __host__ static constexpr int smem_bytes(int k2)
    {
        const int pipe = OFF_W + 3 * 2 * NT * 16 * k2, epi = HR * kUrtqTileLd * 4;
        return pipe > epi ? pipe : epi;
    }

    __device__ __forceinline__ static void contract(const UrtqLinearParams& p, const UrtqLeaf& L, int row0, int n0, uint8_t* smem,
                                                    float (&acc)[MI][NI][4])
    {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / WNs, wn = warp % WNs, ch = tid & 3, r_t = tid >> 2;
        const int k2 = L.k2, tiles_n = L.n / 16;
        int s0, s1;
        urtq_slice((p.k - 1) / 32 + 1, blockIdx.z, p.ksplit, s0, s1);
        const int steps = s1 - s0;
        const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const uint16_t* abase = p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.lda;

        const auto issue_a = [&](int j, int i)                           // 16 B of row r_t + 64 i into ring slot j % 3
        {
            const int64_t k = static_cast<int64_t>(s0 + j) * 32;
            const int r = r_t + 64 * i;
            const bool ok = j < steps && row0 + r < p.m && k + 8 * ch < p.k;
            pqx_cp16z_u32(sb + j % 3 * BM * ROW + r * ROW + ((ch ^ ((r_t >> 1) & 3)) << 4), ok ? abase + static_cast<int64_t>(r) * p.lda + k + 8 * ch : p.a16, ok);
        };
        // the thread's 16 B of the 16 trellis tiles of step 0: tile tt, words t0 .. t0 + 3 of the leaf (its words fit int32)
        const int tt = tid / k2, tn = n0 / 16 + tt % NT, tk = 2 * s0 + tt / NT;
        const uint32_t t0 = ((static_cast<uint32_t>(tk) * tiles_n + tn) * k2 + tid % k2) * 4u;
        const bool t_on = tid < 2 * NT * k2, t_col = t_on && tn < tiles_n;
        const auto issue_t = [&](int j)
        {
            const bool ok = t_col && j < steps && static_cast<int64_t>(tk) + 2 * static_cast<int64_t>(j) < p.k / 16;
            pqx_cp16z_if(sb + OFF_W + j % 3 * 2 * NT * 16 * k2 + 16 * tid,
                         L.trellis + (ok ? t0 + static_cast<uint32_t>(j) * tiles_n * 8u * k2 : 0u), ok, t_on);
        };

        // Piece q = 4 kk + i of the B tile of step j: warp w has n tile w of k tile kk; pair i: column half i >> 1, k half i & 1.
        // Past the last step it writes a slot that nobody reads
        uint32_t pm[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) pm[i] = pqx_ring_pair_meta(k2, 8 * lane + 2 * i);
        const uint32_t gap = static_cast<uint32_t>(k2 + 1) >> 1;
        const auto decode = [&](int j, int q)
        {
            const int kk = q >> 2, i = q & 3, c = lane >> 2;
            const uint32_t* t = reinterpret_cast<const uint32_t*>(smem + OFF_W + (j % 3 * 2 * NT + kk * NT + warp) * 16 * k2);
            const uint32_t v = pqx_ring_fshr(t[(pm[i] >> 6) & 63u], t[pm[i] & 63u], pm[i] >> 12);
            uint8_t* row = smem + OFF_B + ((j & 1) * kUrtqTileBN + warp * 16 + (i >> 1) * 8 + c) * ROW + 4 * (lane & 3);
            *reinterpret_cast<uint32_t*>(row + (((2 * kk + (i & 1)) ^ ((c >> 1) & 3)) << 4)) = urtq_h2bits(urtq_cw2((v >> gap) & 0xFFFFu, v & 0xFFFFu));
        };

        const int sw = (lane >> 1) & 3, ya = (lane >> 4) ^ sw, yb = ((lane >> 3) & 1) ^ sw;
        const uint32_t a_off = sb + (wm * WM + (lane & 15)) * ROW, b_off = sb + OFF_B + (wn * WN + ((lane >> 4) << 3) + (lane & 7)) * ROW;
        constexpr int BUF = BM == 128 ? 1 : 2;                           // B fragment sets in registers
        uint32_t af[MI][4], bf[BUF][NI][2];
        const auto load_a = [&](int j, int kh, int mi)
        {
            pqx_ldmatrix_x4_u32(af[mi][0], af[mi][1], af[mi][2], af[mi][3], a_off + (j % 3 * BM + 16 * mi) * ROW + (((kh << 1) ^ ya) << 4));
        };
        const auto load_b = [&](int j, int kh)
        {
            #pragma unroll
            for (int q = 0; q < NI / 2; ++q)
                pqx_ldmatrix_x4_u32(bf[kh % BUF][2 * q][0], bf[kh % BUF][2 * q][1], bf[kh % BUF][2 * q + 1][0], bf[kh % BUF][2 * q + 1][1],
                                    b_off + ((j & 1) * kUrtqTileBN + 16 * q) * ROW + (((kh << 1) ^ yb) << 4));
        };
        // The MMAs of k half kh; the A rows of the next half replace each row tile when its MMAs are issued
        const auto half = [&](int kh, int j_next, int kh_next, auto&& piece)
        {
            #pragma unroll
            for (int x = 0; x < NMMA; ++x)
            {
                const int mi = x / NI, ni = x % NI;
                pqx_mma_m16n8k16_f32(acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3], af[mi][0], af[mi][1], af[mi][2],
                                     af[mi][3], bf[kh % BUF][ni][0], bf[kh % BUF][ni][1]);
                if (ni == NI - 1) load_a(j_next, kh_next, mi);
                piece(x);
            }
        };

        #pragma unroll
        for (int i = 0; i < NR; ++i) issue_a(0, i);
        issue_t(0); pqx_cp_commit();
        pqx_cp_wait<0>();
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 8; ++q) decode(0, q);
        issue_t(1); pqx_cp_commit();
        #pragma unroll
        for (int i = 0; i < NR; ++i) issue_a(1, i);
        issue_t(2); pqx_cp_commit();
        pqx_cp_wait<1>();
        __syncthreads();
        #pragma unroll
        for (int q = 0; q < 4; ++q) decode(1, q);
        load_b(0, 0);
        #pragma unroll
        for (int mi = 0; mi < MI; ++mi) load_a(0, 0, mi);
        #pragma unroll 1
        for (int j = 0; j < steps; ++j)
        {
            if (BUF == 2) load_b(j, 1);
            half(0, j, 1, [&](int x)
            {
                constexpr int S = NMMA / (NR + 5);                       // copies first, then the second half of the next B tile
                if (x % S) return;
                const int q = x / S;
                if (q == 0) issue_t(j + 3);
                else if (q <= NR) issue_a(j + 2, q - 1);
                else if (q < NR + 5) decode(j + 1, q - NR + 3);
                if (q == NR) pqx_cp_commit();
            });
            if (BUF == 1) load_b(j, 1);
            pqx_cp_wait<1>();
            __syncthreads();
            if (BUF == 2) load_b(j + 1, 0);                              // after the last step: unused, inside the ring
            half(1, j + 1, 0, [&](int x) { if (x % (NMMA / 4) == 0) decode(j + 2, x / (NMMA / 4)); });
            if (BUF == 1) load_b(j + 1, 0);
        }
        pqx_cp_wait<0>();                                                // no copy in flight when the sums reuse the ring
    }
};

// 32 rows: each warp decodes its own B fragments into registers, in a K loop per rate. XSU scales A in place in the ring one
// step ahead (8 scales of x in, 8 FP16 out, the same 16 B by the same thread).
template <bool XSU>
struct UrtqTileRegs
{
    static constexpr int BM = 32, WNs = kUrtqWarps, MI = 2, NI = 2, NT = kUrtqTileBN / 16, ROW = 64, SA = XSU ? 4 : 3, HR = BM;
    static constexpr int OFF_W = SA * BM * ROW;

    __host__ static constexpr int smem_bytes(int k2)
    {
        const int pipe = OFF_W + 3 * 2 * NT * 16 * k2, epi = HR * kUrtqTileLd * 4;
        return pipe > epi ? pipe : epi;
    }

    template <int K2>
    __device__ __forceinline__ static void contract_k(const UrtqLinearParams& p, const UrtqLeaf& L, int row0, int n0, uint8_t* smem,
                                                      float (&acc)[MI][NI][4])
    {
        const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, ch = tid & 3, r_t = tid >> 2, tiles_n = L.n / 16;
        int s0, s1;
        urtq_slice((p.k - 1) / 32 + 1, blockIdx.z, p.ksplit, s0, s1);
        const int steps = s1 - s0;
        const uint32_t sb = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
        const UrtqMmaMeta<K2> mt(lane);
        const int lda = XSU ? p.ldx : p.lda, m = p.m - row0 < BM ? p.m - row0 : BM, a_chunk = r_t * ROW + ((ch ^ ((r_t >> 1) & 3)) << 4);
        const int r_safe = r_t < m ? r_t : 0;
        const uint16_t* arow = (XSU ? p.x + static_cast<int64_t>(L.su_idx) * p.x_group : p.a16 + static_cast<int64_t>(L.su_idx) * p.m * lda)
                             + static_cast<int64_t>(row0 + r_safe) * lda + 8 * ch;

        const auto issue_a = [&](int j)                                  // 16 B of row r_t into ring slot j % SA
        {
            if (j >= steps || r_t >= BM) return;
            const int64_t k = static_cast<int64_t>(s0 + j) * 32;
            const bool ok = r_t < m && k + 8 * ch < p.k;
            pqx_cp16z_u32(sb + j % SA * BM * ROW + a_chunk, ok ? arow + k : p.x, ok);
        };
        const auto issue_t = [&](int j)                                  // 16 B of the 16 trellis tiles of the step
        {
            if (j >= steps || tid >= 2 * NT * K2) return;
            const int t = tid / K2, tn = n0 / 16 + t % NT;
            const int64_t kt = 2 * static_cast<int64_t>(s0 + j) + t / NT;
            const bool ok = tn < tiles_n && kt < p.k / 16;
            pqx_cp16z_u32(sb + OFF_W + j % 3 * 2 * NT * 16 * K2 + 16 * tid,
                          ok ? L.trellis + (kt * tiles_n + tn) * 4 * K2 + 4 * (tid % K2) : L.trellis, ok);
        };

        uint4 su = make_uint4(0u, 0u, 0u, 0u);
        const int e = XSU && r_t < m ? p.row_exp[static_cast<int64_t>(L.su_idx) * p.m + row0 + r_t] : 0, e1 = -e < 127 ? -e : 127;
        const float f1 = urtq_pow2(e1), f2 = urtq_pow2(-e - e1);           // 2^-e of the thread's row as two normal factors
        const auto load_su = [&](int j)                                  // su of step j, one step early
        {
            su = make_uint4(0u, 0u, 0u, 0u);
            if (!XSU || j >= steps) return;
            const int64_t k = static_cast<int64_t>(s0 + j) * 32 + 8 * ch;
            if (k < p.k) su = *reinterpret_cast<const uint4*>(L.su + k);
        };
        const auto scale_a = [&](int j)
        {
            if (!XSU || j >= steps) return;
            uint4* a = reinterpret_cast<uint4*>(smem + j % SA * BM * ROW + a_chunk);
            if (r_t < BM) *a = urtq_pack_xs8(*a, su, p.x_bf16, L.scale_bf16, f1, f2);
            load_su(j + 1);
        };

        const int ya = (lane >> 4) ^ ((lane >> 1) & 3);
        const auto step_half = [&](int j, int kh)                        // warp w: n tile w, all rows
        {
            UrtqMmaWords<K2> w;
            uint32_t b[4], af[MI][4];
            urtq_mma_load_b<K2>(reinterpret_cast<const uint32_t*>(smem + OFF_W + (j % 3 * 2 * NT + kh * NT + warp) * 16 * K2), mt, w);
            urtq_mma_decode_b<K2>(w, mt, b);
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
                pqx_ldmatrix_x4_u32(af[mi][0], af[mi][1], af[mi][2], af[mi][3],
                                    sb + (j % SA * BM + 16 * mi + (lane & 15)) * ROW + (((kh << 1) ^ ya) << 4));
            #pragma unroll
            for (int x = 0; x < MI * NI; ++x)
                pqx_mma_m16n8k16_f32(acc[x / NI][x % NI][0], acc[x / NI][x % NI][1], acc[x / NI][x % NI][2], acc[x / NI][x % NI][3],
                                     af[x / NI][0], af[x / NI][1], af[x / NI][2], af[x / NI][3], b[2 * (x % NI)], b[2 * (x % NI) + 1]);
        };

        load_su(0);
        issue_a(0); issue_t(0); pqx_cp_commit();
        pqx_cp_wait<0>();
        __syncthreads();
        scale_a(0);
        issue_a(1); issue_t(1); pqx_cp_commit();
        if (XSU) issue_a(2);
        pqx_cp_commit();
        pqx_cp_wait<1>();
        __syncthreads();
        #pragma unroll 1
        for (int j = 0; j < steps; ++j)
        {
            issue_a(j + (XSU ? 3 : 2)); issue_t(j + 2); pqx_cp_commit();
            step_half(j, 0);
            step_half(j, 1);
            scale_a(j + 1);
            pqx_cp_wait<1>();
            __syncthreads();
        }
        pqx_cp_wait<0>();
    }

    __device__ __forceinline__ static void contract(const UrtqLinearParams& p, const UrtqLeaf& L, int row0, int n0, uint8_t* smem,
                                                    float (&acc)[MI][NI][4])
    {
        URTQ_K2_SWITCH(L.k2, (contract_k<K2>(p, L, row0, n0, smem, acc)));
    }
};

template <int BM, bool XSU>
using UrtqTile = std::conditional_t<BM == 32, UrtqTileRegs<XSU>, UrtqTileShared<BM>>;

template <int BM, bool XSU>
__device__ __forceinline__ void urtq_tile_body(const UrtqLinearParams& p)
{
    using T = UrtqTile<BM, XSU>;
    extern __shared__ __align__(128) uint8_t smem[];
    int row0, col;
    urtq_tile_pos<BM>(blockIdx.x, gridDim.x, p.total_groups, row0, col);
    row0 += p.row_base;
    const UrtqLeaf L = urtq_pick_leaf(p, urtq_leaf_of_group(p, col));
    const int n0 = (col - L.group_begin) * kUrtqTileBN, lc = n0 + 4 * (threadIdx.x & 31), gc = lc < L.n ? L.col_offset + lc : -1;
    float acc[T::MI][T::NI][4];
    #pragma unroll
    for (int i = 0; i < T::MI * T::NI * 4; ++i) acc[i / (T::NI * 4)][i / 4 % T::NI][i & 3] = 0.0f;
    T::contract(p, L, row0, n0, smem, acc);
    const UrtqTileEpi<T::HR> epi(p, gc);
    urtq_tile_epilogue<BM, T::WNs>(p, epi, p.row_exp + static_cast<int64_t>(epi.su) * p.m, smem, row0, acc);
}
#else
// gfx1201. The decode and the WMMA share the VALU, so wave w owns the 16 columns 16 w .. + 15 over all BM rows: a B tile is
// decoded once per block and serves BM / 16 WMMAs, from global memory to registers. A rows are double-buffered in LDS.
// WMMA operands: A lane l: row l % 16, k 8 (l / 16) .. + 7; B lane l: column l % 16, the same k; the sum: column l % 16,
// rows 8 (l / 16) .. + 7. Separate scalars and named locals: a struct of stages by reference went to scratch.
struct UrtqTileWords { uint32_t u[8]; };

// The word pairs of one trellis tile that a lane decodes into its fragment (pqx_ring_pair_meta constants, any rate)
__device__ __forceinline__ void urtq_tile_load_b(const uint32_t* t, bool ok, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, UrtqTileWords& w)
{
    #pragma unroll
    for (int i = 0; i < 8; ++i) w.u[i] = 0u;
    if (!ok) return;
    w.u[0] = t[m0 & 63u]; w.u[1] = t[(m0 >> 6) & 63u]; w.u[2] = t[m1 & 63u]; w.u[3] = t[(m1 >> 6) & 63u];
    w.u[4] = t[m2 & 63u]; w.u[5] = t[(m2 >> 6) & 63u]; w.u[6] = t[m3 & 63u]; w.u[7] = t[(m3 >> 6) & 63u];
}

__device__ __forceinline__ uint32_t urtq_tile_pair(uint32_t lo, uint32_t hi, uint32_t meta, uint32_t gap)
{
    const uint32_t v = pqx_ring_fshr(hi, lo, meta >> 12);                // window p ends gap = ceil(k2 / 2) bits before p + 1
    return urtq_h2bits(urtq_cw2((v >> gap) & 0xFFFFu, v & 0xFFFFu));
}

__device__ __forceinline__ pqx_v8h urtq_tile_decode_b(const UrtqTileWords& w, uint32_t m0, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t gap)
{
    const uint32_t h[4] = {urtq_tile_pair(w.u[0], w.u[1], m0, gap), urtq_tile_pair(w.u[2], w.u[3], m1, gap),
                           urtq_tile_pair(w.u[4], w.u[5], m2, gap), urtq_tile_pair(w.u[6], w.u[7], m3, gap)};
    pqx_v8h b;
    __builtin_memcpy(&b, h, sizeof b);
    return b;
}

#if defined(__GFX11__)
__device__ __forceinline__ pqx_v16h urtq_tile_b_gfx11(int lane, const pqx_v8h& g)
{
    uint32_t bh[4], peer[4], b16[8];
    __builtin_memcpy(bh, &g, sizeof bh);
    #pragma unroll
    for (int j = 0; j < 4; ++j) peer[j] = pqx_shfl_xor(bh[j], 16);
    urtq_gfx11_combine_b16(lane, bh, peer, b16);
    pqx_v16h out;
    __builtin_memcpy(&out, b16, sizeof out);
    return out;
}
#endif

// 16 B chunk slot of chunk ch in operand row r: the 32 fragments of one WMMA cover the LDS banks evenly
__device__ __forceinline__ int urtq_tile_slot(int r, int ch) { return ch ^ ((r >> 1) & 3); }

// With a shared offset, Clang 23 (ROCm 7.14.1) and Clang 24 (ROCm 10.2.0) put uint4 arrays in scratch.
// Keep urtq_v4u on both compilers so 16 B copies from global memory to LDS stay in registers.
typedef uint32_t urtq_v4u __attribute__((ext_vector_type(4)));
template <int NA> struct UrtqTileRows { urtq_v4u v[NA]; uint4 su; };

// A inputs of a thread for k step j: chunk ch of rows r_t, r_t + 64, .. and, with XSU, of su
template <int BM, bool XSU, int NA>
__device__ __forceinline__ void urtq_tile_load_a(const UrtqLinearParams& p, const UrtqLeaf& L, const uint16_t* arow, int row0, int j, UrtqTileRows<NA>& in)
{
    const int64_t k = 32 * static_cast<int64_t>(j) + 8 * (threadIdx.x & 3), ld = XSU ? p.ldx : p.lda;
    const int64_t off = (threadIdx.x >> 2) * ld + k;
    #pragma unroll
    for (int i = 0; i < NA; ++i)
    {
        const int r = (threadIdx.x >> 2) + 64 * i;
        in.v[i] = r < BM && row0 + r < p.m && k < p.k ? *reinterpret_cast<const urtq_v4u*>(arow + off + 64 * i * ld) : urtq_v4u{};
    }
    if constexpr (XSU) in.su = k < p.k ? *reinterpret_cast<const uint4*>(L.su + k) : make_uint4(0u, 0u, 0u, 0u);
}

template <int BM, bool XSU, int NA>
__device__ __forceinline__ void urtq_tile_stage_a(uint8_t* dst, const UrtqLinearParams& p, const UrtqLeaf& L, const UrtqTileRows<NA>& in, float f1, float f2)
{
    #pragma unroll
    for (int i = 0; i < NA; ++i)
    {
        const int r = (threadIdx.x >> 2) + 64 * i;
        if (r >= BM) break;
        uint8_t* slot = dst + r * 64 + urtq_tile_slot(r, threadIdx.x & 3) * 16;
        if constexpr (XSU) *reinterpret_cast<uint4*>(slot) = urtq_pack_xs8(__builtin_bit_cast(uint4, in.v[i]), in.su, p.x_bf16, L.scale_bf16, f1, f2);
        else *reinterpret_cast<urtq_v4u*>(slot) = in.v[i];
    }
}

template <int BM, bool XSU>
__device__ __forceinline__ void urtq_tile_body(const UrtqLinearParams& p)
{
    constexpr int MI = BM / 16, HR = 32, NA = BM / 64 ? BM / 64 : 1;
    static_assert(!XSU || NA == 1, "x * su in the kernel: one row per thread");
    __shared__ __align__(16) union { uint8_t a[2][BM * 64]; float s[HR * kUrtqTileLd]; } lds;
    int row0, col;
    urtq_tile_pos<BM>(blockIdx.x, gridDim.x, p.total_groups, row0, col);
    row0 += p.row_base;
    const UrtqLeaf L = urtq_pick_leaf(p, urtq_leaf_of_group(p, col));
    const int n0 = (col - L.group_begin) * kUrtqTileBN, tiles_n = L.n / 16, tiles_k = p.k / 16;
    const int lane = threadIdx.x & 31, wave = threadIdx.x >> 5, c = lane & 15, kh = lane >> 4, tn = n0 / 16 + wave;
    const int32_t* row_exp = p.row_exp + static_cast<int64_t>(L.su_idx) * p.m;
    const uint16_t* arow = XSU ? p.x + static_cast<int64_t>(row0) * p.ldx + static_cast<int64_t>(L.su_idx) * p.x_group : p.a16 + (static_cast<int64_t>(L.su_idx) * p.m + row0) * p.lda;
    int s0, s1;
    urtq_slice((p.k - 1) / 32 + 1, blockIdx.z, p.ksplit, s0, s1);

    const int pp = 32 * (c & 7) + 4 * (c >> 3) + 2 * kh;                 // window pairs of the lane at pp + 8 i
    const uint32_t m0 = pqx_ring_pair_meta(L.k2, pp), m1 = pqx_ring_pair_meta(L.k2, pp + 8), m2 = pqx_ring_pair_meta(L.k2, pp + 16),
                   m3 = pqx_ring_pair_meta(L.k2, pp + 24), gap = static_cast<uint32_t>(L.k2 + 1) >> 1;
    const auto words = [&](int64_t kt, bool ok) { return ok ? L.trellis + (kt * tiles_n + tn) * 4 * L.k2 : L.trellis; };

    const int r_t = threadIdx.x >> 2;
    const int e = XSU && r_t < BM && row0 + r_t < p.m ? row_exp[row0 + r_t] : 0, e1 = -e < 127 ? -e : 127;
    const float f1 = urtq_pow2(e1), f2 = urtq_pow2(-e - e1);

    pqx_v8f acc[MI];
    #pragma unroll
    for (int i = 0; i < MI; ++i)
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[i][r] = 0.0f;

    UrtqTileRows<NA> na;
    UrtqTileWords b0, b1;
    urtq_tile_load_a<BM, XSU, NA>(p, L, arow, row0, s0, na);
    const int64_t kt_init = 2 * static_cast<int64_t>(s0);
    const bool init0_ok = tn < tiles_n && kt_init < tiles_k;
    const bool init1_ok = tn < tiles_n && kt_init + 1 < tiles_k;
    urtq_tile_load_b(words(kt_init, init0_ok), init0_ok, m0, m1, m2, m3, b0);
    urtq_tile_load_b(words(kt_init + 1, init1_ok), init1_ok, m0, m1, m2, m3, b1);
    urtq_tile_stage_a<BM, XSU, NA>(lds.a[0], p, L, na, f1, f2);
    __syncthreads();
    for (int j = s0, buf = 0; j < s1; ++j, buf ^= 1)
    {
        // the fragments of this step leave b0, b1 before the loads of the next step reuse them
        const pqx_v8h g0 = urtq_tile_decode_b(b0, m0, m1, m2, m3, gap), g1 = urtq_tile_decode_b(b1, m0, m1, m2, m3, gap);
        if (j + 1 < s1)
        {
            const int64_t kt_next = 2 * static_cast<int64_t>(j) + 2;
            const bool next0_ok = tn < tiles_n && kt_next < tiles_k;
            const bool next1_ok = tn < tiles_n && kt_next + 1 < tiles_k;
            urtq_tile_load_a<BM, XSU, NA>(p, L, arow, row0, j + 1, na);
            urtq_tile_load_b(words(kt_next, next0_ok), next0_ok, m0, m1, m2, m3, b0);
            urtq_tile_load_b(words(kt_next + 1, next1_ok), next1_ok, m0, m1, m2, m3, b1);
        }
        const uint8_t* a = lds.a[buf] + c * 64;
#if defined(__GFX11__)
        {
            const pqx_v16h bg0 = urtq_tile_b_gfx11(lane, g0);
            const int o00 = urtq_tile_slot(c, 0) * 16, o01 = urtq_tile_slot(c, 1) * 16;
            #pragma unroll
            for (int i = 0; i < MI; ++i)
            {
                const uint4 ap[2] = {*reinterpret_cast<const uint4*>(a + 1024 * i + o00),
                                     *reinterpret_cast<const uint4*>(a + 1024 * i + o01)};
                pqx_v16h av;
                __builtin_memcpy(&av, ap, sizeof av);
                acc[i] = pqx_wmma_f16(av, bg0, acc[i]);
            }
        }
        {
            const pqx_v16h bg1 = urtq_tile_b_gfx11(lane, g1);
            const int o10 = urtq_tile_slot(c, 2) * 16, o11 = urtq_tile_slot(c, 3) * 16;
            #pragma unroll
            for (int i = 0; i < MI; ++i)
            {
                const uint4 ap[2] = {*reinterpret_cast<const uint4*>(a + 1024 * i + o10),
                                     *reinterpret_cast<const uint4*>(a + 1024 * i + o11)};
                pqx_v16h av;
                __builtin_memcpy(&av, ap, sizeof av);
                acc[i] = pqx_wmma_f16(av, bg1, acc[i]);
            }
        }
#else
        const int o0 = urtq_tile_slot(c, kh) * 16, o1 = urtq_tile_slot(c, 2 + kh) * 16;
        #pragma unroll
        for (int i = 0; i < MI; ++i) acc[i] = pqx_wmma_f16(*reinterpret_cast<const pqx_v8h*>(a + 1024 * i + o0), g0, acc[i]);
        #pragma unroll
        for (int i = 0; i < MI; ++i) acc[i] = pqx_wmma_f16(*reinterpret_cast<const pqx_v8h*>(a + 1024 * i + o1), g1, acc[i]);
#endif
        if (j + 1 < s1) urtq_tile_stage_a<BM, XSU, NA>(lds.a[buf ^ 1], p, L, na, f1, f2);
        __syncthreads();
    }

    const int lc = n0 + 4 * lane;
    const UrtqTileEpi<HR> epi(p, lc < L.n ? L.col_offset + lc : -1);
    #pragma unroll 1
    for (int pass = 0; pass < BM / HR; ++pass)
    {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < MI; ++i)
            if (16 * i / HR == pass)
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                {
                    int ar, ac;
                    urtq_acc_pos(lane, r, ar, ac);
                    lds.s[(16 * i % HR + ar) * kUrtqTileLd + 16 * wave + ac] = acc[i][r];
                }
        __syncthreads();
        epi.rows(p, row_exp, lds.s, row0 + pass * HR);
    }
}
#endif

__global__ __launch_bounds__(kUrtqThreads, 2) void urtq_tile_x(UrtqLinearParams p) { urtq_tile_body<kUrtqTile[0].bm, true>(p); }
__global__ __launch_bounds__(kUrtqThreads, 2) void urtq_tile_s(UrtqLinearParams p) { urtq_tile_body<kUrtqTile[1].bm, false>(p); }
// Hopper (sm_90) spills 8 B in urtq_tile_m under a 128-reg (2 blocks/SM) cap; relax to 1 block/SM on sm_90 only
// so sm_80/86/89/100/120/121a and all ROCm targets preserve 2 blocks/SM and zero spills.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 900
__global__ __launch_bounds__(kUrtqThreads, 1) void urtq_tile_m(UrtqLinearParams p) { urtq_tile_body<kUrtqTile[2].bm, false>(p); }
#else
__global__ __launch_bounds__(kUrtqThreads, 2) void urtq_tile_m(UrtqLinearParams p) { urtq_tile_body<kUrtqTile[2].bm, false>(p); }
#endif
__global__ __launch_bounds__(kUrtqThreads, 1) void urtq_tile_l(UrtqLinearParams p) { urtq_tile_body<kUrtqTile[3].bm, false>(p); }

// Dynamic shared memory of tile kernel t for rates up to k2 (HIP: static)
__host__ inline int urtq_tile_smem(int t, int k2)
{
#if PQX_HIP
    (void) t; (void) k2;
    return 0;
#else
    return t == 0 ? UrtqTile<kUrtqTile[0].bm, true>::smem_bytes(k2) : t == 1 ? UrtqTile<kUrtqTile[1].bm, false>::smem_bytes(k2)
         : t == 2 ? UrtqTile<kUrtqTile[2].bm, false>::smem_bytes(k2) : UrtqTile<kUrtqTile[3].bm, false>::smem_bytes(k2);
#endif
}
