#pragma once

// SPDX-License-Identifier: MIT
#include "urtq/mxfp4_codeword.cuh"

struct MxDecode
{
    const uint32_t* tiles;
    const uint16_t* plane;
    int k, n, q, count, bf16;
};

// One warp reads a 16x16 tile in the B-fragment order of m16n8k16.
__device__ __forceinline__ void mx_fragment(MxDecode p, int kt, int nt, int lane, uint32_t (&b)[4])
{
    const int block = (kt / 2) * (p.n/16) + nt;
    const float stretch = __half2float(__ushort_as_half(p.plane[2]));
    const auto* tr = p.tiles + (int64_t(kt) * (p.n/16) + nt) * 2 * p.q;
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        uint32_t x, y;
        pqx_pair_k4(tr, pqx_pair_meta_k4(p.q, 8*lane + 2*i), x, y);
        const int e = mx4::read(p.plane, p.count/2, block, lane/4 + (i/2)*8);
        const auto bits = pqx_bytesum2(urtq_hash(x), urtq_hash(y), 0x64006400u);
        const __half2 v = urtq_cw2_e2m1(bits, stretch, e);
        // All admitted values are exact in both types.
        b[i] = p.bf16 ? (__float_as_uint(__low2float(v)) >> 16) |
                        (__float_as_uint(__high2float(v)) & 0xffff0000u) : urtq_h2bits(v);
    }
}

__global__ void mx_decode(MxDecode p, uint16_t* out)
{
    const int t = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (t >= p.count) return;
    const int kt = t / (p.n/16), nt = t % (p.n/16);
    uint32_t b[4];
    mx_fragment(p, kt, nt, lane, b);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        const int c = lane/4 + (i/2)*8, r = (lane%4)*2 + (i%2)*8;
        auto* dst = out + int64_t(nt*16 + c) * p.k + kt*16 + r;
        __builtin_memcpy(dst, b+i, sizeof b[i]);
    }
}

__global__ void mx_linear(MxDecode p, const uint32_t* x, float* out, int m)
{
#if PQX_NATIVE_PTX
    const int nt = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (nt >= p.n/16) return;
    const int row = blockIdx.y*16 + lane/4, pair = lane%4;
    float acc[8]{};
    for (int kt = 0; kt < p.k/16; ++kt)
    {
        uint32_t a[4], b[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const int r = row + (i%2)*8;
            a[i] = r < m ? x[int64_t(r)*(p.k/2) + kt*8 + pair + (i/2)*4] : 0;
        }
        mx_fragment(p, kt, nt, lane, b);
        #pragma unroll
        for (int j = 0; j < 2; ++j)
        {
            float* d = acc + 4*j;
            if (p.bf16) pqx_mma_m16n8k16_bf16(d, a, b + 2*j);
            else pqx_mma_m16n8k16_f32(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], b[2*j], b[2*j+1]);
        }
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        const int r = row + ((i/2)%2)*8;
        if (r < m) out[int64_t(r)*p.n + nt*16 + (i/4)*8 + pair*2 + i%2] = acc[i];
    }
#endif
}
