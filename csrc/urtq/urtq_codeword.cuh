#pragma once

// SPDX-License-Identifier: MIT
// The urtq1_cubic codeword of a 16-bit trellis state s, in packed FP16 arithmetic (ALU-h2, two states per call):
//   h = (s * 0x83DCD12D) mod 2^32;  z = sum of the four bytes of h  (0 <= z <= 1020)
//   t = FMA16(halfbits(0x6400 + z), halfbits(0x16EE), halfbits(0xC131));  C = RN16(t * FMA16(t, t, 1.0))
// Every FP16 operation rounds once, so C is the canonical table: SHA-256 of the 1,021 FP16 codewords (z = 0..1020,
// little-endian U16) d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a. An FP32 cubic is a different
// map. No codeword is zero (|C| >= 4.5e-4) and no intermediate is an FP16 subnormal.

#include "trellis_ring.cuh"

constexpr uint32_t kUrtqHashM = 0x83DCD12Du;

// (s * 0x83DCD12D) mod 2^32 for s < 2^16.
__device__ __forceinline__ uint32_t urtq_hash(uint32_t s)
{
#if PQX_HIP
    return pqx_mul24_split(s, kUrtqHashM >> 16, kUrtqHashM & 0xFFFFu);
#else
    return s * kUrtqHashM;
#endif
}

// C of the byte sums z0 (low half) and z1 (high half), given packed as the half2 bits (0x6400 + z0) | (0x6400 + z1) << 16
__device__ __forceinline__ __half2 urtq_cw2_p(uint32_t bits)
{
    __half2 a;
    __builtin_memcpy(&a, &bits, sizeof a);
    const __half2 g = __half2half2(__ushort_as_half((unsigned short) 0x16EEu));
    const __half2 b = __half2half2(__ushort_as_half((unsigned short) 0xC131u));
    const __half2 one = __half2half2(__ushort_as_half((unsigned short) 0x3C00u));
    const __half2 t = __hfma2(a, g, b);
    return __hmul2(t, __hfma2(t, t, one));
}

// C of the byte sums z0 (low half) and z1 (high half), given as a = 0x6400 + z
__device__ __forceinline__ __half2 urtq_cw2_a(uint32_t a0, uint32_t a1) { return urtq_cw2_p((a0 & 0xFFFFu) | (a1 << 16)); }

// C of the states s0 (low half) and s1 (high half): both byte sums land packed in one word (pqx_bytesum2)
__device__ __forceinline__ __half2 urtq_cw2(uint32_t s0, uint32_t s1)
{
    return urtq_cw2_p(pqx_bytesum2(urtq_hash(s0), urtq_hash(s1), 0x64006400u));
}

__device__ __forceinline__ uint32_t urtq_h2bits(__half2 h)
{
    return (uint32_t) __half_as_ushort(__low2half(h)) | ((uint32_t) __half_as_ushort(__high2half(h)) << 16);
}

// The 8 codewords of lane L of a tile as 4 half2: (k, n) = (2r, c) | (2r + 1, c), (2r + 8, c) | (2r + 9, c), and the
// same at column c + 8 (c = L >> 2, r = L & 3)
template <int K2>
__device__ __forceinline__ void urtq_lane_cw(const uint32_t* tile, int lane, __half2 (&cw)[4])
{
    uint32_t w[8];
    pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, lane), w, K2 >= 14 ? pqx_ring_lane_meta(K2, lane, 3) : 0u);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        cw[i] = urtq_cw2(w[2 * i], w[2 * i + 1]);
}

// BODY once per rate, with constexpr int K2 bound; block-uniform k2 (7.5 is not a rate)
#define URTQ_K2_CASE(N, ...) case N: { constexpr int K2 = N; __VA_ARGS__; } break;
#define URTQ_K2_SWITCH_LO(k2, ...)                                                                          \
    switch (k2)                                                                                            \
    {                                                                                                      \
        URTQ_K2_CASE(2, __VA_ARGS__) URTQ_K2_CASE(3, __VA_ARGS__) URTQ_K2_CASE(4, __VA_ARGS__)               \
        URTQ_K2_CASE(5, __VA_ARGS__) URTQ_K2_CASE(6, __VA_ARGS__)                                            \
        URTQ_K2_CASE(7, __VA_ARGS__) URTQ_K2_CASE(8, __VA_ARGS__)                                            \
        default: break;                                                                                    \
    }
#define URTQ_K2_SWITCH(k2, ...)                                                                              \
    switch (k2)                                                                                            \
    {                                                                                                      \
        URTQ_K2_CASE(2, __VA_ARGS__) URTQ_K2_CASE(3, __VA_ARGS__) URTQ_K2_CASE(4, __VA_ARGS__)               \
        URTQ_K2_CASE(5, __VA_ARGS__) URTQ_K2_CASE(6, __VA_ARGS__)                                            \
        URTQ_K2_CASE(7, __VA_ARGS__) URTQ_K2_CASE(8, __VA_ARGS__) URTQ_K2_CASE(9, __VA_ARGS__)               \
        URTQ_K2_CASE(10, __VA_ARGS__) URTQ_K2_CASE(11, __VA_ARGS__) URTQ_K2_CASE(12, __VA_ARGS__)            \
        URTQ_K2_CASE(13, __VA_ARGS__) URTQ_K2_CASE(14, __VA_ARGS__) URTQ_K2_CASE(16, __VA_ARGS__)            \
        default: break;                                                                                    \
    }
