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
template <int K4>
__device__ __forceinline__ void urtq_lane_cw_k4(const uint32_t* tile, int lane, __half2 (&cw)[4])
{
    uint32_t w[8];
    pqx_lane_k4<K4>(tile, lane, w);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        cw[i] = urtq_cw2(w[2 * i], w[2 * i + 1]);
}


__device__ __forceinline__ __half2 urtq_pair_cw(const uint32_t* t, uint32_t m)
{
    uint32_t a, b;
    pqx_pair_k4(t, m, a, b);
    return urtq_cw2(a, b);
}

#if PQX_HIP
// Clang keeps the prefetched vector in registers across the rate switch.
template<int Q> using UrtqChunk = uint32_t __attribute__((ext_vector_type((Q & 1) ? 2 : 4)));
#else
template<int Q> using UrtqChunk = std::conditional_t<(Q & 1) != 0, uint2, uint4>;
#endif
template<int Q> constexpr int urtq_chunks = (Q & 1) ? Q : Q / 2;

#if !PQX_HIP
template<int Q>
__device__ __forceinline__ void urtq_copy_chunk(void* dst, const void* src, bool valid)
{
    if constexpr (Q & 1) pqx_cp8z_u32(static_cast<uint32_t>(__cvta_generic_to_shared(dst)), src, valid);
    else pqx_cp16z(dst, src, valid);
}
#endif

// One block-uniform dispatch. The legacy codec admits only the original rates.
#define URTQ_K4_CASE(N, ...) case N: { constexpr int K4 = N; __VA_ARGS__; } break;
#define URTQ_K4_NEW(...) URTQ_K4_CASE(2, __VA_ARGS__) URTQ_K4_CASE(3, __VA_ARGS__) URTQ_K4_CASE(5, __VA_ARGS__) URTQ_K4_CASE(7, __VA_ARGS__)
#define URTQ_K4_LO(...) URTQ_K4_CASE(4, __VA_ARGS__) URTQ_K4_CASE(6, __VA_ARGS__) URTQ_K4_CASE(8, __VA_ARGS__) \
    URTQ_K4_CASE(10, __VA_ARGS__) URTQ_K4_CASE(12, __VA_ARGS__) URTQ_K4_CASE(14, __VA_ARGS__) URTQ_K4_CASE(16, __VA_ARGS__)
#define URTQ_K4_OLD(...) URTQ_K4_LO(__VA_ARGS__) URTQ_K4_CASE(18, __VA_ARGS__) URTQ_K4_CASE(20, __VA_ARGS__) \
    URTQ_K4_CASE(22, __VA_ARGS__) URTQ_K4_CASE(24, __VA_ARGS__) URTQ_K4_CASE(26, __VA_ARGS__) URTQ_K4_CASE(28, __VA_ARGS__) URTQ_K4_CASE(32, __VA_ARGS__)
#define URTQ_K4_SWITCH_LO(q, ...) switch (q) { URTQ_K4_NEW(__VA_ARGS__) URTQ_K4_LO(__VA_ARGS__) }
#define URTQ_K4_SWITCH(q, ...) switch (q) { URTQ_K4_NEW(__VA_ARGS__) URTQ_K4_OLD(__VA_ARGS__) }
#define URTQ_K4_LEGACY(q, ...) switch (q) { URTQ_K4_OLD(__VA_ARGS__) }
