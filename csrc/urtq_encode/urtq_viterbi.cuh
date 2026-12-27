#pragma once

// SPDX-License-Identifier: MIT
// Kernel F (M3 optimized) of pqx_ext._urtq_encode: bit-exact canonical URTQ trellis search.
// Preserves 100% bit-identical FP16 metric arithmetic, tie-break, cut modes, and ABI Amendment B integrity
// status bits (0x1 nonfinite, 0x2 exact FP16 cost overflow / unreachable boundary, 0x4 ring/prev overlap, 0x8 pack)
// on both CUDA sm_121a and ROCm gfx1201, across the 14 rates (k2..k14, k16) and four additional PQX 1.1 rates.
//
// M3 throughput optimizations (all strictly bit-preserving):
//   1. Middle-bit shared-predecessor thread layout for k4..k10:
//        H = min(B, 6), L = 6 - H, s(hi, lo) = (hi << (10 + L)) | (t << L) | lo.
//      Cuts SMEM metric loads 2x-16x (vectorized LDS.64/LDS.32/broadcast) and packs contiguous destinations into
//      1-2 vectorized stores (STS.128/STS.64/STS.32) with zero warp shuffles for OUT <= 6.
//   2. Precomputed register-resident codebook cw[32] (half2 packed in 32 U32 regs, fully constant-indexed):
//      computed ONCE per persistent block outside the tile loop -> 0 hash/bytesum/cubic ALU ops in the 512-slot loop.
//   3. Ping-pong metric buffers (m_even, m_odd): cuts __syncthreads() 2x (1 barrier/slot instead of 2) and enables
//      register-reusing half-passes on k4/k5 odd (<= 8 key regs live -> fits <= 64 regs with 0 spills on sm_121a).
//      (On ROCm gfx1201 where workgroup LDS <= 64 KiB, k5..k16 fit static ping-pong <= 50 KiB; k4 uses 32 KiB in-place.)
//      k2 and k3 have 2^15 metrics (64 KiB) after an odd slot. sm_121a: k3 ping-pongs in 96 KiB, k2 runs in place in 64 KiB.
//      gfx1201: both run in place in the full 64 KiB of LDS, so the block's scratch is a 4 KiB slice of the workspace.
//   4. Cold exact overflow scan (urtq_vit_overflows): __forceinline__ (0 stack frame, exact roster).
//   5. Persistent grid over tiles: gridDim.x <= resident blocks, history indexed by blockIdx.x (<= ~48-64 MiB active
//      footprint stays hot in L2 / Infinity Cache) while keeping ABI workspace contract 100% monotone and backward-compatible.

#include "urtq/urtq_codeword.cuh"

constexpr int kUrtqVitThreads = 1024;
constexpr int64_t kUrtqVitHistStep = 4096;          // bytes per slot
constexpr uint32_t kUrtqHalfInf = 0x7C00u;

struct UrtqVitParams
{
    const float* x;                 // [T, 256] targets in stream order
    const uint16_t* gain;           // [T, 256] F16
    const int16_t* prev;            // [T, 256] previous codes (cut > 0), else null
    int16_t* codes;                 // [T, 256]
    float* values;                  // [T, 256] = C(code)
    uint8_t* hist;                  // [grid_active, 256, 4096]
    uint32_t* status;               // [1] violation bits (atomicOr)
    int64_t tile0;                  // first tile of this launch
    int64_t n_tiles;                // total tiles in this launch (persistent grid loops by gridDim.x)
    int cut, affine;
};

constexpr uint32_t kUrtqEncNonfinite = 1u, kUrtqEncCost = 2u, kUrtqEncRing = 4u, kUrtqEncPack = 8u;

__device__ __forceinline__ bool urtq_ring_link(uint32_t w, uint32_t w_prev, int width)
{
    return (w & 0xFFFFu) >> width == (w_prev & ((1u << (16 - width)) - 1u));
}

__device__ __forceinline__ bool urtq_half_nonfinite(uint16_t h) { return (h & 0x7C00u) == 0x7C00u; }

__device__ __forceinline__ uint32_t urtq_brev5(uint32_t v) { return __brev(v) >> 27; }

__device__ __forceinline__ uint32_t urtq_umin(uint32_t a, uint32_t b) { return a < b ? a : b; }

__device__ __forceinline__ __half2 urtq_bits_to_h2(uint32_t bits)
{
    __half2 h;
    __builtin_memcpy(&h, &bits, sizeof h);
    return h;
}

// Whether K2 uses ping-pong metric buffers vs in-place (on HIP, k4 needs 64 KiB + 1.9 KiB > 64 KiB LDS limit; on CUDA,
// k2 needs 128 KiB > the 99 KiB opt-in limit).
template <int K2>
constexpr bool urtq_use_pingpong()
{
#if PQX_HIP
    return K2 >= 5;
#else
    return K2 >= 3;
#endif
}

// On HIP the metrics of k2 and k3 fill the 64 KiB of LDS: their scratch is a slice of the workspace after the history.
constexpr bool urtq_scratch_in_work(int64_t k2) { return PQX_HIP && k2 <= 3; }

constexpr int64_t kUrtqVitHistBytes = 256 * kUrtqVitHistStep;
constexpr int64_t urtq_vit_block_bytes(int64_t k2)
{
    return kUrtqVitHistBytes + (urtq_scratch_in_work(k2) ? kUrtqVitHistStep : 0);
}

// How many of the 32 packed half2 codewords stay in registers vs bank-conflict-free dynamic SMEM.
// On CUDA sm_121a (64-reg limit at 1024 threads), k10..k14 have <=10 KiB metric SMEM (90+ KiB free opt-in SMEM),
// so keeping cw[0..15] in registers and cw[16..31] in conflict-free SMEM (cw_sh[i*1024+t], 64 KiB) frees 16 regs
// and eliminates all register spills while keeping 0 hash ALU ops in the 512-slot loop.
template <int K2>
constexpr int urtq_cw_reg_count()
{
#if PQX_HIP
    return 32;
#else
    return (K2 == 14) ? 12 : ((K2 >= 10 && K2 <= 13) ? 16 : 32);
#endif
}

// Whether K2 places metric buffers in dynamic shared memory (CUDA k2=64 KiB, k3=96 KiB, k4=64 KiB, k5=48 KiB > 48 KiB static limit).
template <int K2>
constexpr bool urtq_use_dyn_metric()
{
#if PQX_HIP
    return false;
#else
    return K2 <= 5;
#endif
}

// Bytes of the metrics in dynamic shared memory; the codewords cw[CW_REG..31] of the 1024 threads follow them.
template <int K2>
constexpr size_t urtq_vit_dyn_metric_bytes()
{
    constexpr int A = K2 / 2, B = K2 - A;
    return urtq_use_dyn_metric<K2>() ? sizeof(__half) * ((size_t(1) << (16 - A)) + (urtq_use_pingpong<K2>() ? size_t(1) << (16 - B) : 0)) : 0;
}

template <int K2>
constexpr size_t urtq_vit_dyn_smem_bytes()
{
    return urtq_vit_dyn_metric_bytes<K2>() + size_t(32 - urtq_cw_reg_count<K2>()) * kUrtqVitThreads * sizeof(uint32_t);
}

// Exact cold overflow scan of all 65,536 states for one slot (called ONLY when risk[r] == 1).
// Must be __forceinline__ to preserve 0 stack frames on CUDA and the exact disassembly roster on ROCm.
// Note: m_even is initialized at step == 0 before calling this, so metric[p] already holds 0/+Inf for starting states.
template <int IN>
__device__ __forceinline__ bool urtq_vit_overflows(uint32_t g, __half target, __half gain, const __half* metric)
{
    const __half2 gn = __half2half2(gain), nt = __half2half2(__hneg(target));
    bool ov = false;
    #pragma unroll 1
    for (uint32_t c0 = 0; c0 < 64; c0 += 2)
    {
        const uint32_t s0 = g | (c0 << 10), s1 = s0 | (1u << 10), p0 = s0 >> IN, p1 = s1 >> IN;
        const uint16_t a0 = __half_as_ushort(metric[p0]);
        const uint16_t a1 = __half_as_ushort(metric[p1]);
        const __half2 d = __hfma2(urtq_cw2(s0, s1), gn, nt);
        const __half2 e = __hfma2(d, d, __halves2half2(__ushort_as_half(a0), __ushort_as_half(a1)));
        const uint32_t d0 = __half_as_ushort(__low2half(d)) & 0x7FFFu, d1 = __half_as_ushort(__high2half(d)) & 0x7FFFu;
        const uint32_t e0 = __half_as_ushort(__low2half(e)), e1 = __half_as_ushort(__high2half(e));
        ov = ov || d0 == kUrtqHalfInf || d1 == kUrtqHalfInf || (e0 == kUrtqHalfInf && a0 != kUrtqHalfInf) ||
             (e1 == kUrtqHalfInf && a1 != kUrtqHalfInf);
    }
    return ov;
}

// Vectorized store of 2^L contiguous __half metrics extracted from key[0..(1<<L)-1] to m_dst[base..base+(1<<L)-1].
template <int L>
__device__ __forceinline__ void urtq_store_metric_vec(__half* m_dst, uint32_t base, const uint32_t* key)
{
    if constexpr (L == 3)
    {
        // 8 halves = 16 bytes -> one STS.128 / ds_store_b128 (base is 8-half = 16-byte aligned!)
        uint4 v;
        v.x = (key[0] >> 16) | (key[1] & 0xFFFF0000u);
        v.y = (key[2] >> 16) | (key[3] & 0xFFFF0000u);
        v.z = (key[4] >> 16) | (key[5] & 0xFFFF0000u);
        v.w = (key[6] >> 16) | (key[7] & 0xFFFF0000u);
        *reinterpret_cast<uint4*>(m_dst + base) = v;
    }
    else if constexpr (L == 2)
    {
        // 4 halves = 8 bytes -> one STS.64 (8-byte aligned)
        uint2 v;
        v.x = (key[0] >> 16) | (key[1] & 0xFFFF0000u);
        v.y = (key[2] >> 16) | (key[3] & 0xFFFF0000u);
        *reinterpret_cast<uint2*>(m_dst + base) = v;
    }
    else if constexpr (L == 1)
    {
        // 2 halves = 4 bytes -> one STS.32 (4-byte aligned)
        uint32_t v = (key[0] >> 16) | (key[1] & 0xFFFF0000u);
        *reinterpret_cast<uint32_t*>(m_dst + base) = v;
    }
}

// Helper: update two adjacent destination keys (2j, 2j+1) using precomputed half2 codeword cw_bits and shared pred a2.
__device__ __forceinline__ void urtq_eval_pair(uint32_t cw_bits, __half2 gn, __half2 nt, __half2 a2,
                                              uint32_t cand, uint32_t& k0, uint32_t& k1)
{
    const __half2 d = __hfma2(urtq_bits_to_h2(cw_bits), gn, nt);
    const __half2 e = __hfma2(d, d, a2);
    const uint32_t e0 = __half_as_ushort(__low2half(e));
    const uint32_t e1 = __half_as_ushort(__high2half(e));
    k0 = urtq_umin(k0, (e0 << 16) | cand);
    k1 = urtq_umin(k1, (e1 << 16) | cand);
}

// Fast step for middle-bit layout (L >= 1: k4..k10).
// All accesses to cw_reg[idx] have compile-time constant indices so cw_reg stays 100% in registers.
template <int H, int L, int IN, int OUT, bool PINGPONG, int CW_REG>
__device__ __forceinline__ void urtq_vit_step_mid(uint32_t t, const uint32_t (&cw_reg)[CW_REG], const uint32_t* cw_sh,
                                                 __half target, __half gain, const __half* m_src, __half* m_dst,
                                                 uint32_t* hist_word, bool record)
{
    static_assert(H + L == 6 && L >= 1 && OUT <= H && H - OUT <= 1);
    const __half2 gn = __half2half2(gain), nt = __half2half2(__hneg(target));

    if constexpr (H == 2 && L == 4)
    {
        // k4: IN=2, OUT=2, 16 contiguous destinations (t<<4) | 0..15, cand = hi in 0..3.
        static_assert(CW_REG == 32);
        if constexpr (PINGPONG)
        {
            uint32_t word = 0u;
            #pragma unroll
            for (int half_blk = 0; half_blk < 2; ++half_blk)
            {
                uint32_t key[8];
                #pragma unroll
                for (int i = 0; i < 8; ++i) key[i] = 0xFFFFFFFFu;
                #pragma unroll
                for (int hi = 0; hi < 4; ++hi)
                {
                    const uint32_t p_base = (static_cast<uint32_t>(hi) << 12) | (t << 2) | (half_blk * 2);
                    const __half2 m2 = *reinterpret_cast<const __half2*>(m_src + p_base);
                    const __half2 a0 = __low2half2(m2), a1 = __high2half2(m2);
                    const int cbase = (hi << 3) | (half_blk << 2);
                    urtq_eval_pair(cw_reg[cbase + 0], gn, nt, a0, hi, key[0], key[1]);
                    urtq_eval_pair(cw_reg[cbase + 1], gn, nt, a0, hi, key[2], key[3]);
                    urtq_eval_pair(cw_reg[cbase + 2], gn, nt, a1, hi, key[4], key[5]);
                    urtq_eval_pair(cw_reg[cbase + 3], gn, nt, a1, hi, key[6], key[7]);
                }
                urtq_store_metric_vec<3>(m_dst, (t << 4) | (half_blk << 3), key);
                #pragma unroll
                for (int i = 0; i < 8; ++i) word |= (key[i] & 3u) << ((half_blk * 8 + i) * 2);
            }
            if (record) *hist_word = word;
            __syncthreads();
        }
        else
        {
            uint32_t key[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) key[i] = 0xFFFFFFFFu;
            #pragma unroll
            for (int hi = 0; hi < 4; ++hi)
            {
                const uint32_t p_base = (static_cast<uint32_t>(hi) << 12) | (t << 2);
                const uint2 v = *reinterpret_cast<const uint2*>(m_src + p_base);
                const __half2 m01 = urtq_bits_to_h2(v.x), m23 = urtq_bits_to_h2(v.y);
                const __half2 a0 = __low2half2(m01), a1 = __high2half2(m01);
                const __half2 a2 = __low2half2(m23), a3 = __high2half2(m23);
                const int cbase = hi << 3;
                urtq_eval_pair(cw_reg[cbase + 0], gn, nt, a0, hi, key[0], key[1]);
                urtq_eval_pair(cw_reg[cbase + 1], gn, nt, a0, hi, key[2], key[3]);
                urtq_eval_pair(cw_reg[cbase + 2], gn, nt, a1, hi, key[4], key[5]);
                urtq_eval_pair(cw_reg[cbase + 3], gn, nt, a1, hi, key[6], key[7]);
                urtq_eval_pair(cw_reg[cbase + 4], gn, nt, a2, hi, key[8], key[9]);
                urtq_eval_pair(cw_reg[cbase + 5], gn, nt, a2, hi, key[10], key[11]);
                urtq_eval_pair(cw_reg[cbase + 6], gn, nt, a3, hi, key[12], key[13]);
                urtq_eval_pair(cw_reg[cbase + 7], gn, nt, a3, hi, key[14], key[15]);
                pqx_sched_fence();
            }
            __syncthreads();
            urtq_store_metric_vec<3>(m_dst, (t << 4) + 0, key);
            urtq_store_metric_vec<3>(m_dst, (t << 4) + 8, key + 8);
            if (record)
            {
                uint32_t word = 0u;
                #pragma unroll
                for (int i = 0; i < 16; ++i) word |= (key[i] & 3u) << (i * 2);
                *hist_word = word;
            }
            __syncthreads();
        }
        return;
    }

    if constexpr (OUT == H)
    {
        // One contiguous block of 2^L destinations: dest = (t << L) | lo, cand = hi in 0..(1<<H)-1.
        constexpr int ND = 1 << L;
        constexpr int PAIRS_PER_HI = 1 << (L - 1);
        uint32_t key[ND];
        #pragma unroll
        for (int i = 0; i < ND; ++i) key[i] = 0xFFFFFFFFu;
        if constexpr (CW_REG == 32)
        {
            #pragma unroll
            for (int hi = 0; hi < (1 << H); ++hi)
            {
                if constexpr (H == 3 && L == 3 && IN == 2)
                {
                    const uint32_t p0 = (static_cast<uint32_t>(hi) << 11) | (t << 1);
                    const __half2 m2 = *reinterpret_cast<const __half2*>(m_src + p0);
                    const __half2 a0 = __low2half2(m2), a1 = __high2half2(m2);
                    const int cbase = hi << 2;
                    urtq_eval_pair(cw_reg[cbase + 0], gn, nt, a0, hi, key[0], key[1]);
                    urtq_eval_pair(cw_reg[cbase + 1], gn, nt, a0, hi, key[2], key[3]);
                    urtq_eval_pair(cw_reg[cbase + 2], gn, nt, a1, hi, key[4], key[5]);
                    urtq_eval_pair(cw_reg[cbase + 3], gn, nt, a1, hi, key[6], key[7]);
                }
                else
                {
                    const uint32_t p = ((static_cast<uint32_t>(hi) << (10 + L)) | (t << L)) >> IN;
                    const __half2 a = __half2half2(m_src[p]);
                    #pragma unroll
                    for (int j = 0; j < PAIRS_PER_HI; ++j)
                        urtq_eval_pair(cw_reg[(hi << (L - 1)) | j], gn, nt, a, hi, key[2 * j], key[2 * j + 1]);
                }
                if constexpr (H >= 5) { if ((hi & 3) == 3) pqx_sched_fence(); }
            }
        }
        else
        {
            // CUDA k10 (H=5, L=1, IN=5, OUT=5, PAIRS_PER_HI=1, CW_REG=16): 16 regs + 16 conflict-free SMEM reads.
            static_assert(H == 5 && L == 1 && CW_REG == 16);
            #pragma unroll
            for (int hi = 0; hi < 16; ++hi)
            {
                const uint32_t p = ((static_cast<uint32_t>(hi) << 11) | (t << 1)) >> IN;
                urtq_eval_pair(cw_reg[hi], gn, nt, __half2half2(m_src[p]), hi, key[0], key[1]);
                if ((hi & 3) == 3) pqx_reg_fence(key[0], key[1]);
            }
            #pragma unroll
            for (int hi = 16; hi < 32; ++hi)
            {
                const uint32_t p = ((static_cast<uint32_t>(hi) << 11) | (t << 1)) >> IN;
                urtq_eval_pair(cw_sh[(hi - 16) * kUrtqVitThreads + t], gn, nt, __half2half2(m_src[p]), hi, key[0], key[1]);
                if ((hi & 3) == 3) pqx_reg_fence(key[0], key[1]);
            }
        }
        if constexpr (!PINGPONG) __syncthreads();
        urtq_store_metric_vec<L>(m_dst, t << L, key);
        if (record)
        {
            uint32_t word = 0u;
            #pragma unroll
            for (int i = 0; i < ND; ++i) word |= (key[i] & ((1u << OUT) - 1u)) << (i * OUT);
            *hist_word = word;
        }
        __syncthreads();
    }
    else
    {
        // Half-rate odd slot (OUT == H - 1: k5 odd, k7 odd, k9 odd; CW_REG == 32 always here).
        static_assert(PINGPONG && IN >= L && CW_REG == 32);
        constexpr int ND = 1 << L;
        constexpr int PAIRS_PER_HI = 1 << (L - 1);
        uint32_t word = 0u;
        #pragma unroll
        for (int dbit = 0; dbit < 2; ++dbit)
        {
            uint32_t key[ND];
            #pragma unroll
            for (int i = 0; i < ND; ++i) key[i] = 0xFFFFFFFFu;
            #pragma unroll
            for (int cand = 0; cand < (1 << OUT); ++cand)
            {
                const int hi = (cand << 1) | dbit;
                const uint32_t p = ((static_cast<uint32_t>(hi) << (10 + L)) | (t << L)) >> IN;
                const __half2 a = __half2half2(m_src[p]);
                #pragma unroll
                for (int j = 0; j < PAIRS_PER_HI; ++j)
                    urtq_eval_pair(cw_reg[(hi << (L - 1)) | j], gn, nt, a, cand, key[2 * j], key[2 * j + 1]);
                if constexpr (OUT >= 4) { if ((cand & 3) == 3) pqx_sched_fence(); }
            }
            urtq_store_metric_vec<L>(m_dst, (static_cast<uint32_t>(dbit) << (10 + L)) | (t << L), key);
            #pragma unroll
            for (int i = 0; i < ND; ++i) word |= (key[i] & ((1u << OUT) - 1u)) << ((dbit * ND + i) * OUT);
        }
        if (record) *hist_word = word;
        __syncthreads();
    }
}

// Step of k2 and k3 (L = 5, 4; 32 codeword registers). A thread owns the destinations e = dbit << (10 + L) | t << L | lo
// in blocks of 8 contiguous ones, s = cand << (16 - OUT) | e and the predecessors s >> IN. In place on gfx1201 the packed
// metrics wait in registers until every thread has read the slot. In place on sm_121a (k2) 16 of them would spill, so the
// slot has two read phases: blocks 0 and 1 of all threads read only what blocks 0 and 2 overwrite, blocks 2 and 3 the rest.
template <int H, int L, int IN, int OUT, bool PINGPONG>
__device__ __forceinline__ void urtq_vit_step_low(uint32_t t, const uint32_t (&cw_reg)[32], __half target, __half gain,
                                                 const __half* m_src, __half* m_dst, uint32_t* hist_word, bool record)
{
    static_assert(H + L == 6 && L >= 4 && IN <= 2 && OUT <= H && H - OUT <= 1);
    constexpr int BLOCKS = 1 << (3 - OUT), CANDS = 1 << OUT, SRC = 4 >> IN;     // SRC: words of the 8 >> IN predecessors
    constexpr bool PHASED = !PQX_HIP && !PINGPONG;
    static_assert(!PHASED || (L == 5 && IN == 1 && OUT == 1));
    const __half2 gn = __half2half2(gain), nt = __half2half2(__hneg(target));
    const auto dst = [&] (int blk) {
        return reinterpret_cast<uint4*>(m_dst + ((static_cast<uint32_t>(blk >> (L - 3)) << (10 + L)) | (t << L) | ((blk << 3) & ((1 << L) - 1))));
    };
    uint4 held[BLOCKS];
    uint32_t word = 0u;
    #pragma unroll
    for (int blk = 0; blk < BLOCKS; ++blk)
    {
        const int dbit = blk >> (L - 3), lo = (blk << 3) & ((1 << L) - 1);
        uint32_t src[CANDS][SRC], v[4];
        #pragma unroll
        for (int cand = 0; cand < CANDS; ++cand)
        {
            const __half* p = m_src + (((static_cast<uint32_t>((cand << (H - OUT)) | dbit) << (10 + L)) | (t << L) | lo) >> IN);
            if constexpr (SRC == 2)
            {
                const uint2 w = *reinterpret_cast<const uint2*>(p);
                src[cand][0] = w.x; src[cand][1] = w.y;
            }
            else src[cand][0] = *reinterpret_cast<const uint32_t*>(p);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j)                    // the destinations lo + 2j, lo + 2j + 1
        {
            uint32_t k0 = 0xFFFFFFFFu, k1 = 0xFFFFFFFFu;
            #pragma unroll
            for (int cand = 0; cand < CANDS; ++cand)
            {
                const int q = (2 * j) >> IN;
                const __half2 m = urtq_bits_to_h2(src[cand][q >> 1]);
                urtq_eval_pair(cw_reg[(((cand << (H - OUT)) | dbit) << (L - 1)) | (lo >> 1) | j], gn, nt,
                              (q & 1) ? __high2half2(m) : __low2half2(m), cand, k0, k1);
            }
            v[j] = (k0 >> 16) | (k1 & 0xFFFF0000u);
            word |= ((k0 & (CANDS - 1)) | ((k1 & (CANDS - 1)) << OUT)) << ((8 * blk + 2 * j) * OUT);
        }
        held[blk] = make_uint4(v[0], v[1], v[2], v[3]);
        if constexpr (PINGPONG) *dst(blk) = held[blk];
        else if (blk == BLOCKS - 1 || (PHASED && blk == 1)) __syncthreads();      // every thread has read what follows
        if (PHASED && (blk == 1 || blk == 2)) *dst(blk == 1 ? 0 : 2) = held[blk == 1 ? 0 : 2];
    }
    if constexpr (PHASED) { *dst(1) = held[1]; *dst(3) = held[3]; }
    else if constexpr (!PINGPONG)
    {
        #pragma unroll
        for (int blk = 0; blk < BLOCKS; ++blk) *dst(blk) = held[blk];
    }
    if (record) *hist_word = word;
    __syncthreads();
}

// One slot of the middle-bit layout (L >= 1)
template <int K2, int H, int L, int IN, int OUT, bool PINGPONG, int CW_REG>
__device__ __forceinline__ void urtq_vit_step(uint32_t t, const uint32_t (&cw_reg)[CW_REG], const uint32_t* cw_sh, __half target,
                                             __half gain, const __half* m_src, __half* m_dst, uint32_t* hist_word, bool record)
{
    if constexpr (K2 <= 3) urtq_vit_step_low<H, L, IN, OUT, PINGPONG>(t, cw_reg, target, gain, m_src, m_dst, hist_word, record);
    else urtq_vit_step_mid<H, L, IN, OUT, PINGPONG, CW_REG>(t, cw_reg, cw_sh, target, gain, m_src, m_dst, hist_word, record);
}

// Fast step for high-rate layout (L == 0, H == 6: k11..k16) with precomputed cw and ping-pong SMEM.
template <int IN, int OUT, int CW_REG>
__device__ __forceinline__ void urtq_vit_step_hi(uint32_t t, uint32_t g, int lane, const uint32_t (&cw_reg)[CW_REG],
                                                const uint32_t* cw_sh, __half target, __half gain,
                                                const __half* m_src, __half* m_dst,
                                                uint32_t* hist_word, uint8_t* hist_byte, bool record)
{
    const __half2 gn = __half2half2(gain), nt = __half2half2(__hneg(target));

    if constexpr (OUT == 5)
    {
        // k11 odd: 2 destinations per thread (dbit = c & 1), cand = c >> 1 in 0..31.
        uint32_t key0 = 0xFFFFFFFFu, key1 = 0xFFFFFFFFu;
        auto do_cand = [&] (int cand, uint32_t cw_bits) {
            const uint32_t s0 = g | (static_cast<uint32_t>(2 * cand) << 10);
            const uint32_t s1 = s0 | (1u << 10);
            const __half2 a2 = __halves2half2(m_src[s0 >> IN], m_src[s1 >> IN]);
            urtq_eval_pair(cw_bits, gn, nt, a2, cand, key0, key1);
            if ((cand & 3) == 3) pqx_sched_fence(key0, key1);
        };
        #pragma unroll
        for (int cand = 0; cand < CW_REG; ++cand) do_cand(cand, cw_reg[cand]);
        if constexpr (CW_REG < 32)
        {
            #pragma unroll
            for (int cand = CW_REG; cand < 32; ++cand) do_cand(cand, cw_sh[(cand - CW_REG) * kUrtqVitThreads + t]);
        }
        m_dst[g] = __ushort_as_half((unsigned short) (key0 >> 16));
        m_dst[g | (1u << 10)] = __ushort_as_half((unsigned short) (key1 >> 16));
        if (record) *hist_word = (key0 & 31u) | ((key1 & 31u) << 5);
        __syncthreads();
    }
    else
    {
        // OUT in {6, 7, 8}: 1 destination per thread (with warp shuffle for 7, 8).
        const uint32_t lo = g >> (16 - OUT);
        uint32_t key0 = 0xFFFFFFFFu;
        auto do_pair = [&] (int p_idx, uint32_t cw_bits) {
            const uint32_t c0 = static_cast<uint32_t>(2 * p_idx);
            const uint32_t s0 = g | (c0 << 10), s1 = s0 | (1u << 10);
            const __half2 a2 = __halves2half2(m_src[s0 >> IN], m_src[s1 >> IN]);
            const __half2 d = __hfma2(urtq_bits_to_h2(cw_bits), gn, nt);
            const __half2 e = __hfma2(d, d, a2);
            const uint32_t e0 = __half_as_ushort(__low2half(e));
            const uint32_t e1 = __half_as_ushort(__high2half(e));
            key0 = urtq_umin(key0, (e0 << 16) | (c0 << (OUT - 6)) | lo);
            key0 = urtq_umin(key0, (e1 << 16) | ((c0 + 1u) << (OUT - 6)) | lo);
            if ((p_idx & 3) == 3) pqx_sched_fence(key0);
        };
        #pragma unroll
        for (int p_idx = 0; p_idx < CW_REG; ++p_idx) do_pair(p_idx, cw_reg[p_idx]);
        if constexpr (CW_REG < 32)
        {
            #pragma unroll
            for (int p_idx = CW_REG; p_idx < 32; ++p_idx) do_pair(p_idx, cw_sh[(p_idx - CW_REG) * kUrtqVitThreads + t]);
        }
        if constexpr (OUT >= 7) key0 = urtq_umin(key0, pqx_shfl_xor(key0, 2));
        if constexpr (OUT == 8) key0 = urtq_umin(key0, pqx_shfl_xor(key0, 1));
        const uint32_t dest = g & ((1u << (16 - OUT)) - 1u);
        const bool writer = OUT == 6 || (OUT == 7 ? !(lane & 2) : !(lane & 3));
        if (writer)
        {
            m_dst[dest] = __ushort_as_half((unsigned short) (key0 >> 16));
            if (record) hist_byte[dest] = static_cast<uint8_t>(key0);
        }
        __syncthreads();
    }
}

// History candidate lookup matching the exact layout of K2 (H, L).
template <int L>
__device__ __forceinline__ uint32_t urtq_vit_cand_fast(const uint8_t* hist, int r, uint32_t e, int out)
{
    const uint8_t* h = hist + r * kUrtqVitHistStep;
    if constexpr (L == 0)
    {
        if (out >= 6) return h[e];
        const uint32_t g = e & 1023u, t = ((g & 255u) << 2) | (g >> 8);
        return (reinterpret_cast<const uint32_t*>(h)[t] >> ((e >> 10) * out)) & ((1u << out) - 1u);
    }
    else
    {
        const uint32_t t = (e >> L) & 1023u;
        const uint32_t dbit = e >> (10 + L);
        const uint32_t idx = (dbit << L) | (e & ((1u << L) - 1u));
        return (reinterpret_cast<const uint32_t*>(h)[t] >> (idx * out)) & ((1u << out) - 1u);
    }
}

template<int N_A>
__device__ __forceinline__ uint32_t urtq_terminal(uint32_t t, const __half* m_even, uint32_t* red)
{
    const int lane = t & 31;
    uint32_t best = 0xFFFFFFFFu;
    for (int e = static_cast<int>(t); e < N_A; e += kUrtqVitThreads)
    {
        const uint32_t vv = static_cast<uint32_t>(e) & 1023u;
        const uint32_t rank = (urtq_brev5(vv >> 5) << 10) | (urtq_brev5(vv & 31u) << 5) | (static_cast<uint32_t>(e) >> 10);
        best = urtq_umin(best, (static_cast<uint32_t>(__half_as_ushort(m_even[e])) << 16) | rank);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) best = urtq_umin(best, pqx_shfl_xor(best, o));
    if (lane == 0) red[t >> 5] = best;
    __syncthreads();
    if (t < 32u)
    {
        uint32_t bval = red[t];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) bval = urtq_umin(bval, pqx_shfl_xor(bval, o));
        const uint32_t rank = bval & 65535u;
        const uint32_t vv = (urtq_brev5(rank >> 10) << 5) | urtq_brev5((rank >> 5) & 31u);
        return ((rank & 31u) << 10) | vv;
    }
    return 0;
}

template <int K2>
__device__ __forceinline__ void urtq_vit_body(const UrtqVitParams& p)
{
    constexpr int A = K2 / 2, B = K2 - A;
    constexpr int N_A = 1 << (16 - A), N_B = 1 << (16 - B);
    constexpr int H = B <= 6 ? B : 6;
    constexpr int L = 6 - H;
    constexpr bool PP = urtq_use_pingpong<K2>();
    constexpr bool DYN_METRIC = urtq_use_dyn_metric<K2>();
    constexpr int CW_REG = urtq_cw_reg_count<K2>();

    extern __shared__ __align__(16) uint32_t dyn_smem[];
    __shared__ __half static_metric[DYN_METRIC ? 1 : (PP ? (N_A + N_B) : N_A)];
    __half* const m_even = DYN_METRIC ? reinterpret_cast<__half*>(dyn_smem) : static_metric;
    __half* const m_odd = PP ? (m_even + N_A) : m_even;
    uint32_t* const cw_sh = (CW_REG < 32) ? dyn_smem + urtq_vit_dyn_metric_bytes<K2>() / sizeof(uint32_t) : nullptr;

    __shared__ __half sh_data[256], sh_gain[256];
    __shared__ uint32_t sh_red[32];
    __shared__ uint16_t sh_ring[256];
    __shared__ uint8_t sh_risk[256];
    __shared__ int sh_pre;
    __shared__ uint32_t sh_bad;

    const uint32_t t = static_cast<uint32_t>(threadIdx.x);
    const int lane = static_cast<int>(t & 31u);
    const uint32_t g = (t >> 2) | ((t & 3u) << 8);
    const auto width = [] (int r) { return (r & 1) ? B : A; };

    // Precompute this thread's 64 codewords ONCE per persistent block (32 packed half2 values: CW_REG in regs + optional conflict-free SMEM)!
    uint32_t cw_reg[CW_REG];
    if constexpr (L >= 1)
    {
        #pragma unroll
        for (int c = 0; c < 32; ++c)                   // the pair c = hi << (L - 1) | j: s = hi << (10 + L) | t << L | 2 j
        {
            const uint32_t s0 = (static_cast<uint32_t>(c >> (L - 1)) << (10 + L)) | (t << L) | ((2u * c) & ((1u << L) - 1u));
            const uint32_t cw = urtq_h2bits(urtq_cw2(s0, s0 | 1u));
            if (c < CW_REG) cw_reg[c < CW_REG ? c : 0] = cw;
            else cw_sh[(c - CW_REG) * kUrtqVitThreads + t] = cw;
        }
    }
    else
    {
        #pragma unroll
        for (int i = 0; i < CW_REG; ++i)
        {
            const uint32_t s0 = g | (static_cast<uint32_t>(2 * i) << 10);
            cw_reg[i] = urtq_h2bits(urtq_cw2(s0, s0 | (1u << 10)));
        }
        if constexpr (CW_REG < 32)
        {
            #pragma unroll
            for (int i = CW_REG; i < 32; ++i)
            {
                const uint32_t s0 = g | (static_cast<uint32_t>(2 * i) << 10);
                cw_sh[(i - CW_REG) * kUrtqVitThreads + t] = urtq_h2bits(urtq_cw2(s0, s0 | (1u << 10)));
            }
        }
    }

    // This block's slice of the workspace: the history (stays hot in L2 / Infinity Cache), then the scratch when LDS is full
    uint8_t* const hist = p.hist + static_cast<int64_t>(blockIdx.x) * urtq_vit_block_bytes(K2);
    constexpr bool SW = urtq_scratch_in_work(K2);
    uint8_t* const work = hist + kUrtqVitHistBytes;
    __half* const data = SW ? reinterpret_cast<__half*>(work) : sh_data;
    __half* const gain = SW ? reinterpret_cast<__half*>(work + 512) : sh_gain;
    uint16_t* const ring = SW ? reinterpret_cast<uint16_t*>(work + 1024) : sh_ring;
    uint8_t* const risk = SW ? work + 1536 : sh_risk;
    uint32_t* const red = SW ? reinterpret_cast<uint32_t*>(work + 1792) : sh_red;
    uint32_t* const bad_bits = SW ? red + 32 : &sh_bad;
    int* const last_pre = SW ? reinterpret_cast<int*>(red + 33) : &sh_pre;

    for (int64_t b = blockIdx.x; b < p.n_tiles; b += gridDim.x)
    {
        const int64_t tile = p.tile0 + b;
        const int16_t* prev = p.prev ? p.prev + tile * 256 : nullptr;
        const auto boundary = [&] (int r) { return static_cast<uint32_t>(static_cast<uint16_t>(prev[r])) & (N_A - 1); };

        if (t == 0u) *bad_bits = 0u;
        __syncthreads();
        if (t < 256u)
        {
            const float x = p.x[tile * 256 + t];
            const uint16_t gb = p.gain[tile * 256 + t];
            gain[t] = __ushort_as_half(gb);
            data[t] = __float2half_rn(p.affine ? x : x * __half2float(__ushort_as_half(gb)));
            uint32_t b_init = 0u;
            if (!isfinite(x) || urtq_half_nonfinite(gb)) b_init |= kUrtqEncNonfinite;
            else if (urtq_half_nonfinite(__half_as_ushort(data[t]))) b_init |= kUrtqEncCost;
            if (prev && !urtq_ring_link(static_cast<uint16_t>(prev[t]), static_cast<uint16_t>(prev[(t + 255u) & 255u]), width(static_cast<int>(t))))
                b_init |= kUrtqEncRing;
            if (b_init) atomicOr(bad_bits, b_init);
        }
        __syncthreads();

        int pre = -1;
        for (int roll = p.cut ? 0 : 128; roll >= 0; roll -= 128)
        {
            if (t == 0u)
            {
                const __half2 ext = urtq_cw2_a(0x6400u, 0x6400u + 1020u);
                __half m = __ushort_as_half((unsigned short) 0u);
                for (int i = 0; i < 256; ++i)
                {
                    const int r = (i + roll) & 255;
                    if (i % (p.cut ? p.cut : 256) == 0) m = __ushort_as_half((unsigned short) 0u);
                    const __half2 d = __hfma2(ext, __half2half2(gain[r]), __half2half2(__hneg(data[r])));
                    const __half dm = __hmax(__habs(__low2half(d)), __habs(__high2half(d)));
                    m = __hfma(dm, dm, m);
                    risk[r] = (__half_as_ushort(m) & 0x7FFFu) >= kUrtqHalfInf;
                }
            }
            __syncthreads();

            for (int i = 0; i < 256; i += 2)
            {
                const int r = (i + roll) & 255;
                const int step = p.cut ? i % p.cut : i;
                if (step == 0)
                {
                    if (p.cut)
                    {
                        pre = static_cast<int>(boundary((i + 255) & 255));
                        if (i > 0 && t == 0u && __half_as_ushort(m_even[pre]) >= kUrtqHalfInf) atomicOr(bad_bits, kUrtqEncCost);
                    }
                    __syncthreads();
                    const __half zero = __ushort_as_half((unsigned short) 0u);
                    const __half inf = __ushort_as_half((unsigned short) kUrtqHalfInf);
                    for (int e = static_cast<int>(t); e < N_A; e += kUrtqVitThreads)
                        m_even[e] = (pre < 0 || pre == e) ? zero : inf;
                    __syncthreads();
                }
                const bool rec = pre >= 0 || r < 128;
                uint8_t* h0 = hist + r * kUrtqVitHistStep;
                uint8_t* h1 = hist + ((r + 1) & 255) * kUrtqVitHistStep;

                if (risk[r] && urtq_vit_overflows<A>(g, data[r], gain[r], m_even))
                    atomicOr(bad_bits, kUrtqEncCost);
                if constexpr (L >= 1)
                {
                    urtq_vit_step<K2, H, L, A, B, PP, CW_REG>(t, cw_reg, cw_sh, data[r], gain[r], m_even, m_odd,
                                                             reinterpret_cast<uint32_t*>(h0) + t, rec);
                }
                else
                {
                    urtq_vit_step_hi<A, B, CW_REG>(t, g, lane, cw_reg, cw_sh, data[r], gain[r], m_even, m_odd,
                                                  reinterpret_cast<uint32_t*>(h0) + t, h0, rec);
                }

                if (risk[r + 1] && urtq_vit_overflows<B>(g, data[r + 1], gain[r + 1], m_odd))
                    atomicOr(bad_bits, kUrtqEncCost);
                if constexpr (L >= 1)
                {
                    urtq_vit_step<K2, H, L, B, A, PP, CW_REG>(t, cw_reg, cw_sh, data[r + 1], gain[r + 1], m_odd, m_even,
                                                             reinterpret_cast<uint32_t*>(h1) + t, rec);
                }
                else
                {
                    urtq_vit_step_hi<B, A, CW_REG>(t, g, lane, cw_reg, cw_sh, data[r + 1], gain[r + 1], m_odd, m_even,
                                                  reinterpret_cast<uint32_t*>(h1) + t, h1, rec);
                }
            }

            if (roll) pre = urtq_terminal<N_A>(t, m_even, red);
            if (t == 0u)
            {
                uint32_t e = static_cast<uint32_t>(pre);
                if (__half_as_ushort(m_even[p.cut ? boundary(255) : e]) >= kUrtqHalfInf) atomicOr(bad_bits, kUrtqEncCost);
                for (int i = 255; i >= roll; --i)
                {
                    const int r = (i + roll) & 255;
                    if (p.cut && (r + 1) % p.cut == 0) e = boundary(r);
                    const int out = (r & 1) ? A : B, in = (r & 1) ? B : A;
                    const uint32_t s = e | (urtq_vit_cand_fast<L>(hist, r, e, out) << (16 - out));
                    e = s >> in;
                    if (!roll) ring[r] = static_cast<uint16_t>(s);
                    if (!roll && p.cut && r % p.cut == 0 && e != boundary((r + 255) & 255)) atomicOr(bad_bits, kUrtqEncRing);
                }
                if (!roll && !p.cut && e != static_cast<uint32_t>(pre)) atomicOr(bad_bits, kUrtqEncRing);
                *last_pre = static_cast<int>(e);
            }
            __syncthreads();
            pre = *last_pre;
            __syncthreads();
        }

        float v = 0.f;
        if (t < 256u)
        {
            const uint32_t s = ring[t];
            if (!urtq_ring_link(s, ring[(t + 255u) & 255u], width(static_cast<int>(t)))) atomicOr(bad_bits, kUrtqEncRing);
            v = __low2float(urtq_cw2(s, s));
        }
        __syncthreads();
        const uint32_t bad = *bad_bits;
        if (t < 256u)
        {
            p.codes[tile * 256 + t] = static_cast<int16_t>(ring[t]);
            p.values[tile * 256 + t] = bad ? __int_as_float(0x7FC00000) : v;
        }
        if (t == 0u && bad) atomicOr(p.status, bad);
        __syncthreads();
    }
}

#define URTQ_VITERBI(K2) \
    __global__ __launch_bounds__(kUrtqVitThreads, 1) void urtq_viterbi_k##K2(UrtqVitParams p) { urtq_vit_body<K2>(p); }
URTQ_VITERBI(2) URTQ_VITERBI(3) URTQ_VITERBI(4) URTQ_VITERBI(5) URTQ_VITERBI(6) URTQ_VITERBI(7) URTQ_VITERBI(8) URTQ_VITERBI(9)
URTQ_VITERBI(10) URTQ_VITERBI(11) URTQ_VITERBI(12) URTQ_VITERBI(13) URTQ_VITERBI(14) URTQ_VITERBI(16)
#undef URTQ_VITERBI

__device__ __forceinline__ int urtq_pack_slot(int P, int k2) { return (2 * (P + 1) + k2 - 1) / k2 - 1; }

__global__ __launch_bounds__(256)
void urtq_pack_words(const uint16_t* windows, uint32_t* out, uint32_t* status, int64_t w0, int64_t words, int k2)
{
    const int64_t w = w0 + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (w >= words) return;
    const int64_t tile = w / (4 * k2);
    const int j = static_cast<int>(w % (4 * k2));
    const uint16_t* win = windows + tile * 256;
    uint32_t word = 0u;
    for (int b = 0; b < 32; ++b)
    {
        const int P = 32 * j + b, i = urtq_pack_slot(P, k2), E = ((i + 1) * k2) >> 1;
        word = (word << 1) | ((static_cast<uint32_t>(win[i]) >> (E - 1 - P)) & 1u);
    }
    out[w] = word;
    const int i1 = j + 1 == 4 * k2 ? 256 : urtq_pack_slot(32 * (j + 1), k2);
    bool ok = true;
    for (int i = urtq_pack_slot(32 * j, k2); i < i1; ++i)
        ok = ok && urtq_ring_link(win[i], win[(i + 255) & 255], (((i + 1) * k2) >> 1) - ((i * k2) >> 1));
    if (!ok) atomicOr(status, kUrtqEncPack);
}

__global__ __launch_bounds__(256)
void urtq_codeword_book(uint16_t* out)
{
    const uint32_t z = blockIdx.x * 256 + threadIdx.x;
    if (z < 1021u) out[z] = __half_as_ushort(__low2half(urtq_cw2_a(0x6400u + z, 0x6400u + z)));
}

// One thread reduces 32 / B consecutive destinations. Only the packed winners
// survive the read barrier. The history has one word per thread per group.
template<int A, int B, bool Repeat>
__device__ __forceinline__ void urtq_group(uint32_t t, __half* m, const __half* data, const __half* gain,
                                         uint32_t* hist, uint32_t* bad)
{
    constexpr int N = 32 / B;
    const __half2 g = __half2half2(gain[0]), x = __half2half2(__hneg(data[0]));
    uint32_t held[N / 2], word = 0, overflow = 0;
    #pragma unroll
    for (int j = 0; j < N; j += 2)
    {
        // Keep the compiler from hoisting a whole codebook across the tile loop.
        uint32_t dest = t * N + j;
        pqx_reg_fence(dest, word);
        uint32_t lo = ~0u, hi = ~0u;
        #pragma unroll 1
        for (uint32_t c = 0; c < (1u << B); ++c)
        {
            const uint32_t s = (c << (16 - B)) | dest;
            const __half prev = m[s >> A];
            __half2 d = __hfma2(urtq_cw2(s, s + 1), g, x);
            __half2 cost = __hfma2(d, d, __half2half2(prev));
            if constexpr (Repeat)
            {
                d = __hfma2(urtq_cw2(pqx_phase(s), pqx_phase(s + 1)),
                            __half2half2(gain[1]), __half2half2(__hneg(data[1])));
                cost = __hfma2(d, d, cost);
            }
            const uint32_t a = __half_as_ushort(__low2half(cost)), b = __half_as_ushort(__high2half(cost));
            overflow |= (a >= kUrtqHalfInf || b >= kUrtqHalfInf) && __half_as_ushort(prev) < kUrtqHalfInf;
            lo = urtq_umin(lo, (a << B) | c);
            hi = urtq_umin(hi, (b << B) | c);
        }
        held[j / 2] = (lo >> B) | ((hi >> B) << 16);
        constexpr unsigned mask = (1u << B) - 1;
        word |= ((lo & mask) | ((hi & mask) << B)) << (j * B);
        pqx_sched_fence(word, overflow);
    }
    if (overflow) atomicOr(bad, kUrtqEncCost);
    *hist = word;
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < N / 2; ++j)
        reinterpret_cast<uint32_t*>(m)[t * (N / 2) + j] = held[j];
    __syncthreads();
}

constexpr int urtq_groups(int q) { return q < 4 ? q : 4; }
constexpr int64_t urtq_quarter_bytes(int q) { return (64 * urtq_groups(q) + 1) * kUrtqVitHistStep; }

template<int Q, int J>
__device__ __forceinline__ void urtq_group_at(uint32_t t, __half* m, const __half* data, const __half* gain,
                                            uint32_t* h, uint32_t* bad)
{
    constexpr int P = Q == 2 ? 2 * J : J, Next = P + 1 + (pqx_k4_width(Q, P + 1) == 0);
    urtq_group<pqx_k4_width(Q, P), pqx_k4_width(Q, Next), Next == P + 2>(
        t, m, data + P, gain + P, h + J * kUrtqVitThreads + t, bad);
}

template<int Q>
__device__ __forceinline__ void urtq_quarter_search(const UrtqVitParams& p)
{
    constexpr int G = urtq_groups(Q), N = 1 << (16 - pqx_k4_width(Q, 0));
    extern __shared__ __align__(16) uint32_t dyn_smem[];
    __half* const m = reinterpret_cast<__half*>(dyn_smem);
    const uint32_t t = threadIdx.x;
    uint8_t* const base = p.hist + blockIdx.x * urtq_quarter_bytes(Q);
    auto* const hist = reinterpret_cast<uint32_t*>(base);
    auto* const data = reinterpret_cast<__half*>(base + urtq_quarter_bytes(Q) - kUrtqVitHistStep);
    auto* const gain = data + 256;
    auto* const ring = reinterpret_cast<uint16_t*>(gain + 256);
    auto* const red = reinterpret_cast<uint32_t*>(ring + 256);
    auto* const bad = red + 32;
    auto* const start = red + 33;

    for (int64_t tile = blockIdx.x; tile < p.n_tiles; tile += gridDim.x)
    {
        if (!t) *bad = 0;
        __syncthreads();
        if (t < 256)
        {
            const float x = p.x[tile * 256 + t];
            const uint16_t gb = p.gain[tile * 256 + t];
            gain[t] = __ushort_as_half(gb);
            data[t] = __float2half_rn(p.affine ? x : x * __half2float(gain[t]));
            if (!isfinite(x) || urtq_half_nonfinite(gb) || ((gb & 0x8000u) && (gb & 0x7fffu)))
                atomicOr(bad, kUrtqEncNonfinite);
            else if (urtq_half_nonfinite(__half_as_ushort(data[t]))) atomicOr(bad, kUrtqEncCost);
        }
        __syncthreads();
        // Do not turn an invalid input into a metric overflow in the recurrence.
        if (*bad)
        {
            if (t < 256)
            {
                p.codes[tile * 256 + t] = 0;
                p.values[tile * 256 + t] = __int_as_float(0x7FC00000);
            }
            if (!t) atomicOr(p.status, *bad);
            __syncthreads();
            continue;
        }
        for (int roll = 128; roll >= 0; roll -= 128)
        {
            const uint32_t boundary = roll ? 0 : *start;
            for (unsigned e = t; e < N; e += kUrtqVitThreads)
                m[e] = __ushort_as_half(roll || e == boundary ? 0 : kUrtqHalfInf);
            __syncthreads();
            #pragma unroll 1
            for (int i = 0; i < 256; i += Q == 2 ? 2 : 4)
            {
                const int r = (i + roll) & 255;
                auto* h = hist + (r * G / 4) * kUrtqVitThreads;
                urtq_group_at<Q, 0>(t, m, data + r, gain + r, h, bad);
                if constexpr (G >= 3) urtq_group_at<Q, 1>(t, m, data + r, gain + r, h, bad);
                if constexpr (G >= 3) urtq_group_at<Q, 2>(t, m, data + r, gain + r, h, bad);
                if constexpr (G == 4) urtq_group_at<Q, 3>(t, m, data + r, gain + r, h, bad);
            }
            uint32_t e = roll ? urtq_terminal<N>(t, m, red) : boundary;
            if (!t)
            {
                if (__half_as_ushort(m[e]) >= kUrtqHalfInf) atomicOr(bad, kUrtqEncCost);
                for (int r = 255 - roll; r >= 0; --r)
                {
                    const int a = pqx_k4_width(Q, r);
                    if (!a) continue;
                    const bool repeat = !pqx_k4_width(Q, r + 1);
                    const int b = pqx_k4_width(Q, r + 1 + repeat);
                    const int group = (r / 4) * G + (Q == 2 ? (r & 3) / 2 : r & 3);
                    const uint32_t word = hist[group * kUrtqVitThreads + e * b / 32];
                    const uint32_t c = (word >> ((e * b) & 31)) & ((1u << b) - 1);
                    const uint32_t s = e | (c << (16 - b));
                    ring[r] = s;
                    if (repeat) ring[r + 1] = s;
                    e = s >> a;
                }
                if (!roll && e != boundary) atomicOr(bad, kUrtqEncRing);
                *start = e;
            }
            __syncthreads();
        }
        if (t < 256 && !urtq_ring_link(ring[t], ring[(t + 255) & 255], pqx_k4_width(Q, t)))
            atomicOr(bad, kUrtqEncRing);
        __syncthreads();
        if (t < 256)
        {
            const uint32_t u = pqx_emission(ring[t], pqx_k4_width(Q, t));
            p.codes[tile * 256 + t] = static_cast<int16_t>(ring[t]);
            p.values[tile * 256 + t] = *bad ? __int_as_float(0x7FC00000) : __low2float(urtq_cw2(u, u));
        }
        if (!t && *bad) atomicOr(p.status, *bad);
        __syncthreads();
    }
}

#define URTQ_QUARTER(Q) \
    __global__ __launch_bounds__(kUrtqVitThreads, 1) void urtq_viterbi_k4_q##Q(UrtqVitParams p) { urtq_quarter_search<Q>(p); }
URTQ_QUARTER(2) URTQ_QUARTER(3) URTQ_QUARTER(5) URTQ_QUARTER(7)
#undef URTQ_QUARTER

__global__ __launch_bounds__(256)
void urtq_pack_quarter(const uint16_t* windows, uint32_t* out, uint32_t* status, int64_t w0, int64_t words, int q)
{
    const int64_t w = w0 + static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (w >= words) return;
    const uint16_t* win = windows + (w / (2 * q)) * 256;
    const int begin = 32 * (w % (2 * q)), end = begin + 32;
    uint32_t word = 0;
    bool ok = true;
    for (int i = 4 * (begin / q); i < 4 * ((end + q - 1) / q); ++i)
    {
        const int width = pqx_k4_width(q, i), pos = pqx_k4_end(q, i);
        ok = ok && urtq_ring_link(win[i], win[(i + 255) & 255], width);
        for (int j = 0; j < width; ++j)
            if (pos + j >= begin && pos + j < end)
                word = (word << 1) | ((win[i] >> (width - 1 - j)) & 1);
    }
    out[w] = word;
    if (!ok) atomicOr(status, kUrtqEncPack);
}
