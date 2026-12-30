// SPDX-License-Identifier: MIT
#include "urtq/mxfp4_codeword.cuh"
#include "urtq/urtq_guards.h"
#include <cassert>
#include <cstdio>

int main()
{
    constexpr int n = 48, k = 32*23, count = 69;
    std::vector<uint8_t> scales(n*k/32);
    for (int t = 0; t < count; ++t)
        for (int c = 0; c < 16; ++c)
            scales[(t%3*16+c)*23+t/3] = c%3 ? 120 : 121;
    const auto common = mx4::pack(scales.data(), n, k, 0x3c00);
    assert(common.size() == 8 + 3*36 && common[3] == 0x7978 && common[12] == 0x9249);
    for (int t : {0, 15, 16, 31, 32, 63, 68})
        for (int c = 0; c < 16; ++c)
            scales[(t%3*16+c)*23+t/3] = 114 + (t+c)%27;
    auto wire = mx4::pack(scales.data(), n, k, 0x3c00);
    assert(wire.size() == common.size() + 7*8 && wire[44] == 4 && wire[80] == 6);
    assert(mx4::valid(wire.data(), wire.size(), n, k));
    for (int t = 0; t < count; ++t)
        for (int c = 0; c < 16; ++c)
            assert(mx4::read(wire.data(), count, t, c) == scales[(t%3*16+c)*23+t/3]);
    for (size_t i = 0; i < wire.size(); ++i) assert(!mx4::valid(wire.data(), i, n, k));
    for (int i : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 44, 82, 116})
    {
        auto corrupt = wire;
        corrupt[i] = 0xffff;
        assert(!mx4::valid(corrupt.data(), corrupt.size(), n, k));
    }
    for (int bad : {0, 113, 141, 255})
    {
        scales[0] = bad;
        try { mx4::pack(scales.data(), n, k, 0x3c00); std::abort(); }
        catch (const std::invalid_argument&) {}
    }
    for (int q = -1; q <= 33; ++q)
    {
        assert(mx4::rate(q) == (q == 8 || q == 10 || q == 12 || q == 13 || q == 14 || q == 15));
        assert(urtq_valid_k4(q) == (q == 2 || q == 3 || q == 5 || q == 7 || q == 32 || (q >= 4 && q <= 28 && !(q%2))));
    }
    const float levels[] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int e = 114; e <= 140; ++e)
        for (int i = -1024; i <= 1024; ++i)
        {
            const float scale = std::ldexp(1.f, e-127), v = std::abs(i) / 128.f;
            int best = 0;
            for (int j = 1; j < 8; ++j)
            {
                float a = std::abs(v-levels[j]), b = std::abs(v-levels[best]);
                if (a < b || (a == b && j%2 == 0)) best = j;
            }
            const float got = mx4::rounded(i*scale/128, scale);
            assert(got == (i < 0 ? -1 : 1)*scale*levels[best] && (got || !std::signbit(got)));
        }
    for (int q : {8, 10, 12, 13, 14, 15})
    {
        uint32_t ring[30]{};
        for (int b = 0; b < 64*q; ++b)
        {
            ring[b/32] = 1u << (31-b%32);
            int end = 0;
            for (int s = 0; s < 256; ++s)
            {
                end += q/4 + ((q%4 == 2) ? s%2 : s%4 < q%4);
                const int shift = (end - 1 - b + 64*q) % (64*q);
                uint32_t a, c;
                pqx_pair_k4(ring, pqx_pair_meta_k4(q, s & ~1), a, c);
                assert((s%2 ? c : a) == (shift < 16 ? 1u << shift : 0u));
                assert(mx4::column(s) == (s/32) + 8*((s/4)%2));
            }
            ring[b/32] = 0;
        }
    }
    std::puts("MXL1 plane, E2M1, ABI 2 and all six ring schedules passed");
}
