#pragma once

// SPDX-License-Identifier: MIT
// Eight consecutive K values in one column. Both matrix tiles and the wide-row dot use this wire order.
#include "trellis_ring.cuh"
#include "urtq/urtq_leaf.h"
#include "urtq/urtq_wmma_layout.h"

URTQ_WMMA_HD constexpr float urtq_act_int_max(bool i4) { return i4 ? 7.0f : 127.0f; }
URTQ_WMMA_HD constexpr float urtq_act_int_step(bool i4) { return i4 ? 0.8165f / 7.0f : 1.5068359375f / 127.0f; }

template <bool I4>
PQX_RING_FN uint32_t urtq_act_int(float v)
{
    constexpr float top = urtq_act_int_max(I4);
    return static_cast<uint32_t>(static_cast<int>(rintf(fminf(fmaxf(v, -top), top)))) & (I4 ? 15u : 255u);
}

// Each shared tile reserves 16 vectors of 16 bytes at the maximum rate. Only k2 vectors exist on the wire.
template <int BN>
PQX_RING_FN const uint32_t* urtq_act_chunk(const UrtqLeaf& L, int n0, int k, int step, int x)
{
    const int tile = x / 16, kt = step * 4 + tile / (BN / 16), nt = n0 / 16 + tile % (BN / 16);
    if (kt >= k / 16 || nt >= L.n / 16 || x % 16 >= L.k2) return nullptr;
    return L.trellis + ((kt * (L.n / 16) + nt) * L.k2 + x % 16) * 4;
}

template <bool INT>
PQX_RING_FN uint64_t urtq_act_decode8(const uint32_t* tile, int k2, int lane)
{
    constexpr float inv = INT ? 1.0f / urtq_act_int_step(false) : 64.0f;
    uint64_t w = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const uint32_t m = pqx_ring_pair_meta(k2, urtq_hip_wmma_b_stream_pos(lane, i));
        const uint32_t v = pqx_ring_fshr(tile[(m >> 6) & 63u], tile[m & 63u], m >> 12);
        const auto cw = urtq_cw2((v >> ((k2 + 1) >> 1)) & 0xFFFFu, v & 0xFFFFu);
        const float a = __low2float(cw) * inv, b = __high2float(cw) * inv;
        const uint32_t pair = INT ? urtq_act_int<false>(a) | (urtq_act_int<false>(b) << 8) : pqx_cvt_fp8x2(a, b);
        w |= static_cast<uint64_t>(pair) << (16 * i);
    }
    return w;
}

// One warp per 16 x 16 tile. A zero trellis word decodes to a nonzero weight, so mask the decoded bytes.
template <int BN, bool INT>
PQX_RING_FN void urtq_act_decode_b(const UrtqLeaf& L, int n0, int k, int step, int tid, const uint32_t* raw, uint8_t* b)
{
    const int lane = tid & 31;
    #pragma unroll 1
    for (int tile = tid / 32; tile < BN / 4; tile += 8)
    {
        const int kt = tile / (BN / 16), col = tile % (BN / 16) * 16 + (lane & 15);
        const int off = col * 64 + (kt ^ ((col >> 1) & 3)) * 16 + (lane >> 4) * 8;
        const bool valid = step * 4 + kt < k / 16 && n0 + col < L.n;
        const uint64_t w = valid ? urtq_act_decode8<INT>(raw + tile * 64, L.k2, lane) : 0;
        __builtin_memcpy(b + off, &w, sizeof w);
    }
}

PQX_RING_FN int urtq_act_wide_dot(const UrtqLeaf& L, int k, int col, int group, const int8_t* a)
{
    int dot = 0;
    for (int i = 0; i < 16 && group * 16 + i < k / 8; ++i)
    {
        const int kt = group * 8 + i / 2;
        const uint32_t* tile = L.trellis + (kt * (L.n / 16) + col / 16) * 4 * L.k2;
        const uint64_t w = urtq_act_decode8<true>(tile, L.k2, (col & 15) + 16 * (i & 1));
        #pragma unroll
        for (int h = 0; h < 8; ++h) dot += a[i * 8 + h] * static_cast<int8_t>(w >> (h * 8));
    }
    return dot;
}
