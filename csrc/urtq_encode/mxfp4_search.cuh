#pragma once

// SPDX-License-Identifier: MIT
#include "urtq_encode/urtq_viterbi.cuh"
#include "urtq/mxfp4_codeword.cuh"

struct MxSearch
{
    const float *x, *gain;
    const uint8_t* exponents;
    uint32_t* packed;
    float* values;
    uint8_t* history;
    uint32_t* status;
    const uint16_t* plane;
    int64_t words;
    int q, tiles, stride;
};

// The encoder only reads the stretch table. Check its extent before reading an entry.
__device__ __forceinline__ bool mx_has_stretch(MxSearch p, int e)
{
    const int lo = p.plane[2] & 255, span = p.plane[2] >> 8;
    if (p.plane[0] != 0x584d || p.plane[1] != 0x314c || lo < mx4::min_e || lo + span > mx4::max_e + 1 ||
        e < lo || e >= lo + span || mx4::header_words + 2*span > p.words) return false;
    const float u = __uint_as_float(uint32_t(e) << 23), s = mx4::stretch(p.plane, e);
    return s >= mx4::reach*u && s <= mx4::max_stretch*u;
}

// Each thread retains up to 16 winning costs until the block finishes reading the old metrics.
template<int B>
__device__ __forceinline__ void mx_step(float* m, const float* book, uint8_t* hist, int a, float g, float target)
{
    constexpr int n = 65536 >> B;
    float cost[n / 1024];
    #pragma unroll
    for (int i = 0; i < n / 1024; ++i)
    {
        const int d = threadIdx.x + i * 1024;
        float best = __uint_as_float(0x7f800000u);
        uint8_t high = 0;
        #pragma unroll 1
        for (int j = 0; j < 1 << B; ++j)
        {
            const int s = d + j*n;
            const float y = book[pqx_bytesum_add(urtq_hash(s), 0)];
            const float delta = fmaf(y, g, -target);
            const float v = fmaf(delta, delta, m[s >> a]);
            if (v < best) { best = v; high = j; }
        }
        cost[i] = best;
        hist[d] = high;
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < n / 1024; ++i) m[threadIdx.x + i*1024] = cost[i];
    __syncthreads();
}

__global__ __launch_bounds__(1024, 1) void mx_search(MxSearch p)
{
    extern __shared__ __align__(16) float mx_metric[];
    __shared__ uint32_t boundary, best, rank, bad;
    __shared__ uint16_t raw[256];
    const int tid = threadIdx.x, q = p.q, n = 65536 >> pqx_k4_width(q, 0);
    float* book = mx_metric + p.stride;
    auto* hist = p.history + int64_t(blockIdx.x)*256*p.stride;
    for (int64_t t = blockIdx.x; t < p.tiles; t += gridDim.x)
    {
        const auto* exp = p.exponents + t*16;
        const auto* x = p.x + t*256;
        const auto* gain = p.gain + t*256;
        if (!tid) bad = 0;
        __syncthreads();
        if ((tid < 16 && !mx_has_stretch(p, exp[tid])) ||
            (tid < 256 && !(fabsf(x[tid]) <= 65504.f && gain[tid] >= 0.f && gain[tid] <= 65504.f)))
            atomicOr(&bad, kUrtqEncNonfinite);
        __syncthreads();
        if (bad)
        {
            if (!tid) atomicOr(p.status, bad);
            if (tid < 2*q) p.packed[t*2*q + tid] = 0;
            if (tid < 256) p.values[t*256 + tid] = __uint_as_float(0x7fc00000u);
            __syncthreads();
            continue;
        }
        for (int roll = 128; roll >= 0; roll -= 128)
        {
            for (int i = tid; i < n; i += 1024)
                mx_metric[i] = roll || i == boundary ? 0.f : __uint_as_float(0x7f800000u);
            if (!tid) best = rank = 0xffffffffu;
            __syncthreads();
            #pragma unroll 1
            for (int i = 0; i < 256; ++i)
            {
                const int r = (i + roll) & 255;
                if ((r & 3) == 0)
                {
                    // Four slots share the same output column and source exponent.
                    if (tid < 1021)
                        book[tid] = __low2float(urtq_cw2_e2m1((0x6400u + tid)*0x10001u, p.plane, exp[mx4::column(r)]));
                    __syncthreads();
                }
                const int a = pqx_k4_width(q, r), b = pqx_k4_width(q, r+1);
                const float g = gain[r], target = x[r]*g;
                auto* h = hist + r*p.stride;
                if (b == 2) mx_step<2>(mx_metric, book, h, a, g, target);
                else if (b == 3) mx_step<3>(mx_metric, book, h, a, g, target);
                else mx_step<4>(mx_metric, book, h, a, g, target);
            }
            if (roll)
            {
                // The same terminal tie order as urtq_terminal, with nonnegative FP32 costs.
                uint32_t v = 0xffffffffu;
                for (int i = tid; i < n; i += 1024) v = urtq_umin(v, __float_as_uint(mx_metric[i]));
                atomicMin(&best, v);
                __syncthreads();
                for (int i = tid; i < n; i += 1024)
                    if (__float_as_uint(mx_metric[i]) == best)
                        atomicMin(&rank, (urtq_brev5((i >> 5) & 31) << 10) | (urtq_brev5(i & 31) << 5) | (i >> 10));
                __syncthreads();
            }
            if (!tid)
            {
                uint32_t e = roll ? ((rank & 31) << 10) | (urtq_brev5(rank >> 10) << 5) | urtq_brev5((rank >> 5) & 31) : boundary;
                if (!isfinite(mx_metric[e])) bad |= kUrtqEncCost;
                for (int r = 255-roll; r >= 0; --r)
                {
                    const int b = pqx_k4_width(q, r+1);
                    raw[r] = e | (uint32_t(hist[r*p.stride + e]) << (16-b));
                    e = raw[r] >> pqx_k4_width(q, r);
                }
                if (!roll && e != boundary) bad |= kUrtqEncRing;
                boundary = e;
            }
            __syncthreads();
        }
        if (tid < 256)
        {
            const uint32_t s = raw[tid];
            if (!urtq_ring_link(s, raw[(tid + 255) & 255], pqx_k4_width(q, tid))) atomicOr(&bad, kUrtqEncRing);
            const auto h = urtq_hash(s);
            const auto v = urtq_cw2_e2m1(pqx_bytesum2(h, h, 0x64006400u), p.plane, exp[mx4::column(tid)]);
            p.values[t*256 + tid] = __low2float(v);
        }
        if (tid < 2*q)
        {
            uint32_t word = 0;
            const int begin = 32*tid;
            for (int r = 4*(begin/q); r < 4*((begin+31)/q+1); ++r)
                for (int j = pqx_k4_end(q,r); j < pqx_k4_end(q,r+1); ++j)
                    if (j >= begin && j < begin+32) word = (word << 1) | ((raw[r] >> (pqx_k4_end(q,r+1)-j-1)) & 1);
            p.packed[t*2*q + tid] = word;
        }
        __syncthreads();
        if (!tid && bad) atomicOr(p.status, bad);
        __syncthreads();
    }
}
