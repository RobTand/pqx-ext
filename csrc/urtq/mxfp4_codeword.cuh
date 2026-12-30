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
#endif
