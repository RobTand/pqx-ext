#pragma once

// SPDX-License-Identifier: MIT
// Single authoritative WMMA lane-layout and RDNA 3 / 3.5 (gfx11) half-wave exchange helpers.
// Shared directly between device kernels (urtq_mma.cuh, urtq_moe.cuh) and the host symbolic verifier
// (tests/urtq_gfx11_wmma_host.cpp) so the test exercises production indexing with zero copy-paste drift.

#include <cstdint>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define URTQ_WMMA_HD __host__ __device__ __forceinline__
#else
#define URTQ_WMMA_HD inline
#endif

// Fragment element j in [0..7] of warp tile accumulator -> (row, col) in [0..15] x [0..15].
template <bool Hip, bool Gfx11>
URTQ_WMMA_HD void urtq_acc_pos_arch(int lane, int j, int& r, int& c)
{
    if constexpr (Hip)
    {
        if constexpr (Gfx11)
            r = 2 * j + (lane >> 4);               // gfx11 D: column lane % 16, interleaved rows 2 j + (lane / 16)
        else
            r = 8 * (lane >> 4) + j;               // gfx12 D: column lane % 16, contiguous rows 8 (lane / 16) .. + 7
        c = lane & 15;
    }
    else
    {
        r = (lane >> 2) + ((j & 2) ? 8 : 0);       // m16n8k16 C of n8 half j >> 2: rows g, g + 8; cols 2 tig, + 1
        c = 8 * (j >> 2) + 2 * (lane & 3) + (j & 1);
    }
}

// HIP WMMA B-fragment ring stream position for lane L (col = L & 15, half-wave k = 8*(L >> 4) + 2*j..+1).
URTQ_WMMA_HD int urtq_hip_wmma_b_stream_pos(int lane, int j)
{
    const int n = lane & 15;
    const int pi = 4 * (lane >> 4) + j;
    return 32 * (n & 7) + 4 * (n >> 3) + 8 * (pi & 3) + 2 * (pi >> 2);
}

// RDNA 3 / 3.5 (gfx11) half-wave B exchange: combine this lane's 4 half2 words (bh) with peer (lane ^ 16)
// into 8 half2 words ordered k = 0..7 in b16[0..3] and k = 8..15 in b16[4..7] for both wave halves.
URTQ_WMMA_HD void urtq_gfx11_combine_b16(int lane, const uint32_t bh[4], const uint32_t peer[4], uint32_t b16[8])
{
    const bool hi = (lane & 16) != 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j)
    {
        b16[j] = hi ? peer[j] : bh[j];             // k = 0..7
        b16[j + 4] = hi ? bh[j] : peer[j];         // k = 8..15
    }
}

// RDNA 3 / 3.5 (gfx11) LDS A-operand coordinates for warp m-tile m, k-tile ks, lane L.
URTQ_WMMA_HD int urtq_gfx11_a_row(int m, int lane) { return 16 * m + (lane & 15); }
URTQ_WMMA_HD int urtq_gfx11_a_col(int ks) { return 16 * ks; }
