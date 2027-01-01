#pragma once

// SPDX-License-Identifier: MIT
#include "urtq/mxfp4_lattice.h"
#include "trellis_ring.cuh"
#include <cmath>

namespace mx4 {
PQX_RING_FN int column(int slot) { return (slot >> 5) + (slot & 4) * 2; }

PQX_RING_FN float stretch(const uint16_t* plane, int e)
{
    float value;
    __builtin_memcpy(&value, plane + header_words + 2*(e - (plane[2] & 255)), sizeof value);
    return value;
}

PQX_RING_FN int read(const uint16_t* p, uint32_t count, uint32_t t, int c)
{
    const int offset = header_words + 2*(p[2] >> 8);
    const uint16_t* h = p + offset + t / 32 * page_words;
    const uint32_t mask = h[2] | (uint32_t(h[3]) << 16), bit = 1u << (t % 32);
    if (!(mask & bit)) return (p[3] >> (((h[4 + t%32] >> c) & 1) * 8)) & 255;
    const uint32_t before = mask & (bit - 1);
#ifdef PQX_COMPAT_HOST_TEST
    const uint32_t rank = __builtin_popcount(before);
#else
    const uint32_t rank = __popc(before);
#endif
    const size_t start = offset + ((count + 31) / 32) * page_words;
    const size_t row = (h[0] | (uint32_t(h[1]) << 16)) + rank;
    return (p[start + row * 8 + c/2] >> (8 * (c%2))) & 255;
}

// Round onto grids of pitch 1/2, 1 and 2. Midpoints choose the even significand.
PQX_RING_FN float rounded(float x, float scale)
{
    const float v = fminf(fabsf(x) / scale, 6.f);
    const float pitch = v < 2.f ? .5f : v < 4.f ? 1.f : 2.f;
    const float mag = rintf(v / pitch) * pitch * scale;
    return mag == 0.f ? 0.f : copysignf(mag, x);
}
} // namespace mx4

#ifndef PQX_COMPAT_HOST_TEST
#include "urtq/urtq_codeword.cuh"

// Both inputs use the same source group. bits holds two biased byte sums, as in urtq_cw2_p.
__device__ __forceinline__ __half2 urtq_cw2_e2m1(uint32_t bits, const uint16_t* plane, int exponent)
{
    const float scale = __uint_as_float(uint32_t(exponent) << 23);
    const float stretch = mx4::stretch(plane, exponent);
    const __half2 h = urtq_cw2_p(bits);
    return __floats2half2_rn(mx4::rounded(__low2float(h) * stretch, scale),
                            mx4::rounded(__high2float(h) * stretch, scale));
}

#define MX_K4_SWITCH(q, ...) switch (q) { URTQ_K4_CASE(8, __VA_ARGS__) URTQ_K4_CASE(10, __VA_ARGS__) \
    URTQ_K4_CASE(12, __VA_ARGS__) URTQ_K4_CASE(13, __VA_ARGS__) URTQ_K4_CASE(14, __VA_ARGS__) URTQ_K4_CASE(15, __VA_ARGS__) }

#if PQX_NATIVE_PTX || PQX_HIP
// One source exponent: its stretch, the bits of its unit 2^(e-127) and the packed FP16 codeword limit at level 6.
// Every limit between levels 5 and 7 rounds to 6, so the approximate quotient gives exact results.
struct MxScale
{
    float stretch;
    uint32_t unit, limit;
};

__device__ __forceinline__ MxScale mx_scale(float stretch, uint32_t unit)
{
#if PQX_HIP
    const float limit = 6 * __uint_as_float(unit) / stretch;
#else
    const float limit = __fdividef(6 * __uint_as_float(unit), stretch);
#endif
    return {stretch, unit, __half_as_ushort(__float2half_rn(limit)) * 0x10001u};
}

__device__ __forceinline__ __half2 mx_half2(uint32_t v) { __half2 h; __builtin_memcpy(&h, &v, sizeof h); return h; }
__device__ __forceinline__ uint32_t mx_bits(__half2 h) { uint32_t v; __builtin_memcpy(&v, &h, sizeof v); return v; }

// mx4::rounded without a division: 1.5 * 2^23 pitches added and subtracted round once, ties to even, to a positive zero.
// The pitch is half the binade of x, at least half a unit. fmaf keeps the FP32 rounding of x itself.
__device__ __forceinline__ float mx_round(float x, uint32_t unit)
{
    const uint32_t b = __float_as_uint(x) & 0x7f800000u;
    const float m = __uint_as_float(b > unit ? b : unit);
    return fmaf(m, -0x1.8p22f, fmaf(m, 0x1.8p22f, x));
}

// urtq_cw2_e2m1 of two packed byte sums, as FP16 or BF16 bits. Both types hold every level exactly.
template <bool BF16>
__device__ __forceinline__ uint32_t mx_cw2(uint32_t bits, const MxScale& s)
{
    const __half2 h = pqx_limit_h2(urtq_cw2_p(bits), mx_half2(s.limit));
    const float a = mx_round(__low2float(h) * s.stretch, s.unit), b = mx_round(__high2float(h) * s.stretch, s.unit);
    if constexpr (BF16) return __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x7632u);
    else return mx_bits(__floats2half2_rn(a, b));
}
#endif
#endif
