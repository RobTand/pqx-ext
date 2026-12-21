#pragma once

// SPDX-License-Identifier: MIT
// Kernel E of pqx_ext._atgq: selective columns (mode F32), decode tiles (mode T, unscaled FP16 codewords, bit-exact)
// and the codeword sweep.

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

// One warp per (row m, request s): out[m, s] = column ids[s] (or ids[m, s]) of x W, mode F32. Lane l takes k tiles
// kt = l >> 3 (mod 4) and the window pair l & 7 of the column: rows 2 (l & 7), + 1 at stream positions p, p + 1 with
// p = 32 (c % 8) + 4 (c / 8) + 8 (pi % 4) + 2 (pi / 4). An invalid id writes negative infinity and reads nothing.
template <int K2>
__device__ __forceinline__ float atgq_column_sum(const AtgqColumnsParams& p, int64_t row, int id, int lane)
{
    const int c = id & 15, pi = lane & 7, tiles_k = p.k / 16, tiles_n = p.leaf.n / 16;
    const uint32_t meta = pqx_ring_pair_meta(K2, 32 * (c & 7) + 4 * (c >> 3) + 8 * (pi & 3) + 2 * (pi >> 2));
    const uint32_t* col = p.leaf.trellis + static_cast<int64_t>(id >> 4) * 4 * K2;
    const uint16_t* xr = p.x + row * p.k + 2 * pi;
    float acc = 0.0f;
    for (int kt = lane >> 3; kt < tiles_k; kt += 4)
    {
        uint32_t wa, wb;
        pqx_ring_pair<K2>(col + static_cast<int64_t>(kt) * tiles_n * 4 * K2, meta, wa, wb);
        const __half2 h = atgq_cw2(wa, wb);
        const int64_t k = 16 * static_cast<int64_t>(kt) + 2 * pi;
        acc = fmaf(__low2float(h), pqx_bf16_fmul_hw(atgq_h2f(xr[16 * static_cast<int64_t>(kt)], p.x_bf16), atgq_h2f(p.leaf.su[k], p.leaf.scale_bf16)), acc);
        acc = fmaf(__high2float(h), pqx_bf16_fmul_hw(atgq_h2f(xr[16 * static_cast<int64_t>(kt) + 1], p.x_bf16), atgq_h2f(p.leaf.su[k + 1], p.leaf.scale_bf16)), acc);
    }
    return acc;
}

__global__ __launch_bounds__(kAtgqThreads)
void atgq_columns(AtgqColumnsParams p)
{
    const int lane = threadIdx.x & 31;
    const int64_t w = p.w0 + static_cast<int64_t>(blockIdx.x) * kAtgqWarps + (threadIdx.x >> 5);
    if (w >= p.m * p.s) return;
    const int64_t row = w / p.s;
    const int id = p.ids[p.ids_per_row ? w : w % p.s];
    if (id < 0 || id >= p.leaf.n)
    {
        if (lane == 0) atgq_store_ninf(p.out, w, p.out_fmt);
        return;
    }
    float acc = 0.0f;
    ATGQ_K2_SWITCH(p.leaf.k2, acc = atgq_column_sum<K2>(p, row, id, lane));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc = pqx_bf16_fadd(acc, pqx_shfl_xor(acc, o));   // the same tree on every lane
    if (lane == 0) atgq_store_f32(p.out, w, pqx_bf16_fmul(acc, atgq_h2f(p.leaf.sv[id], p.leaf.scale_bf16)), p.bias, id, p.out_fmt);
}
