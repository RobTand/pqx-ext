#pragma once

// SPDX-License-Identifier: MIT
// Kernel E of pqx_ext._atgq: decode tiles (mode T, unscaled FP16 codewords, bit-exact) and the codeword sweep.

#include "atgq/atgq_codeword.cuh"
#include "atgq/atgq_params.cuh"

constexpr int kAtgqThreads = 256;
constexpr int kAtgqWarps = kAtgqThreads / 32;

// One warp per (tile id g, k tile kt): out[g, 16 kt + k, n] = C of the window at (k, n). An invalid id writes zeros
// and reads no trellis word.
__global__ __launch_bounds__(kAtgqThreads)
void atgq_decode_tiles(AtgqTilesParams p)
{
    const int lane = threadIdx.x & 31;
    const int64_t w = static_cast<int64_t>(blockIdx.x) * kAtgqWarps + (threadIdx.x >> 5);
    if (w >= p.g * p.tiles_k) return;
    const int64_t g = w / p.tiles_k;
    const int kt = static_cast<int>(w % p.tiles_k);
    const int id = p.ids[g];
    uint16_t* o = p.out + (g * p.tiles_k + kt) * 256;
    const int c = lane >> 2, r = 2 * (lane & 3);
    uint32_t v[4] = { 0u, 0u, 0u, 0u };
    if (id >= 0 && id < p.tiles_n)
    {
        const uint32_t* tile = p.trellis + (static_cast<int64_t>(kt) * p.tiles_n + id) * 4 * p.k2;
        __half2 cw[4];
        ATGQ_K2_SWITCH(p.k2, atgq_lane_cw<K2>(tile, lane, cw));
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = atgq_h2bits(cw[i]);
    }
    o[(r + 0) * 16 + c] = static_cast<uint16_t>(v[0]);     o[(r + 1) * 16 + c] = static_cast<uint16_t>(v[0] >> 16);
    o[(r + 8) * 16 + c] = static_cast<uint16_t>(v[1]);     o[(r + 9) * 16 + c] = static_cast<uint16_t>(v[1] >> 16);
    o[(r + 0) * 16 + c + 8] = static_cast<uint16_t>(v[2]); o[(r + 1) * 16 + c + 8] = static_cast<uint16_t>(v[2] >> 16);
    o[(r + 8) * 16 + c + 8] = static_cast<uint16_t>(v[3]); o[(r + 9) * 16 + c + 8] = static_cast<uint16_t>(v[3] >> 16);
}

// out[s] = C(s) for every state s < 65536, two states per thread (the V1 sweep of the device ALU-h2 path)
__global__ __launch_bounds__(kAtgqThreads)
void atgq_codeword(uint32_t* out)
{
    const uint32_t i = blockIdx.x * kAtgqThreads + threadIdx.x;
    if (i < 32768u) out[i] = atgq_h2bits(atgq_cw2(2u * i, 2u * i + 1u));
}
