// SPDX-License-Identifier: MIT
#include "urtq/mxfp4_codeword.cuh"
#include "urtq/urtq_guards.h"
#include <cassert>
#include <cstdio>
#include <cstring>

int main()
{
    constexpr int n = 48, k = 32*23, count = 69;
    std::vector<uint8_t> scales(n*k/32), weights(n*k/2, 0xe2); // +1 and -4
    auto pack = [&] { return mx4::pack(scales.data(), n, k, weights.data()); };
    auto valid = [&](const auto& p) { return mx4::valid(p.data(), p.size(), n, k); };
    for (int t = 0; t < count; ++t)
        for (int c = 0; c < 16; ++c)
            scales[(t%3*16+c)*23+t/3] = c%3 ? 120 : 121;
    auto common = pack();
    assert(valid(common) && common.size() == 12 + 3*36 && common[2] == 0x0278);
    assert(common[3] == 0x7978 && common[16] == 0x9249);
    assert(mx4::stretch(common.data(), 120) == float(1.1 * std::sqrt(8.5) / .293886130554747 / 128));
    assert(mx4::stretch(common.data(), 121) == 2 * mx4::stretch(common.data(), 120));
    common[3] = 0x7879;
    for (int i = 0; i < count; ++i) common[16 + i/32*36 + i%32] ^= 0xffff;
    assert(!valid(common)); // Same exponents, reversed frequency order.
    for (int t : {0, 15, 16, 31, 32, 63, 68})
        for (int c = 0; c < 16; ++c)
            scales[(t%3*16+c)*23+t/3] = 114 + (t+c)%27;
    const auto wire = pack();
    constexpr int offset = 8 + 2*27;
    assert(valid(wire) && wire[2] == 0x1b72 && wire.size() == offset + 3*36 + 7*8);
    assert(wire[offset+36] == 4 && wire[offset+72] == 6);
    for (int t = 0; t < count; ++t)
        for (int c = 0; c < 16; ++c)
            assert(mx4::read(wire.data(), count, t, c) == scales[(t%3*16+c)*23+t/3]);
    for (size_t i = 0; i < wire.size(); ++i) assert(!mx4::valid(wire.data(), i, n, k));
    for (int i : {0, 1, 2, 3, 4, 5, 6, 7, offset, offset+1, offset+4, offset+36, offset+74, offset+81, offset+108})
    {
        auto corrupt = wire;
        corrupt[i] = 0xffff;
        assert(!valid(corrupt));
    }
    for (float s : {0.f, -1.f, NAN, INFINITY, 3.5f/8192, 23.f/8192})
    {
        auto corrupt = wire;
        std::memcpy(corrupt.data()+8, &s, sizeof s);
        assert(!valid(corrupt));
    }
    std::fill(weights.begin(), weights.end(), 0x80);
    std::fill(scales.begin(), scales.end(), 120);
    auto single = pack();
    assert(valid(single) && single[3] == 0x7878 && mx4::stretch(single.data(), 120) == 3.53125f/128);
    single[14] = 1;
    assert(!valid(single));
    std::fill(scales.begin()+scales.size()/2, scales.end(), 122);
    auto gap = pack();
    assert(valid(gap) && gap[3] == 0x7a78 && mx4::stretch(gap.data(), 121) == 0);
    gap[11] = 0x8000; // A hole must have the all-zero representation.
    assert(!valid(gap));
    gap = pack();
    gap[14+72+2] = 1 << 4;
    gap[14+72+4+4] = 0;
    gap.insert(gap.end(), 8, 0x7a7a); // Last block needs no exception.
    assert(!valid(gap));
    gap = pack();
    gap.push_back(0);
    assert(!valid(gap));
    for (int bad : {0, 113, 141, 255})
    {
        scales[0] = bad;
        try { pack(); std::abort(); }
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
    for (int64_t topk : {1, 3, 8, 32})
        for (int64_t e : {1, 9, 64, 384, 1024})
        {
            int64_t last = 0;
            for (int64_t rows = 0; rows <= 2100; ++rows)
            {
                const auto p = mx4::pass(rows, topk, e, 96);
                const int64_t one = std::min(p.slots, e);               // the worst route: every expert has one slot, and the rest fill chunks
                assert(p.slots == std::min<int64_t>(rows, 2048) * topk && p.chunks >= one + (p.slots - one) / 32);
                assert(p.mid % 256 == 0 && p.mid >= 128*p.chunks && p.bytes % 256 == 0 && p.bytes >= p.mid + 2*96*p.slots);
                assert(p.bytes >= last && (rows ? p.bytes > 0 : p.bytes == 0));
                last = p.bytes;
            }
        }
    // A launch has fewer than 2^32 threads in x: products of 128 threads on HIP and 320 on CUDA, and mx_decode of 256
    const auto product = [] (int64_t n, int64_t threads) { return mx4::one_launch(mx4::linear_blocks(n), threads); };
    assert(product(2147483584, 128) && !product(2147483600, 128) && !product(2147483616, 128));
    assert(product(858993408, 320) && !product(858993424, 320));
    const auto decode = [] (int64_t n, int64_t k) { return mx4::one_launch(mx4::decode_blocks(n, k), 256); };
    static_assert(mx4::decode_blocks(524160, 131104) == (1 << 24) - 1 && mx4::decode_blocks(262144, 262144) == 1 << 24);
    assert(decode(524160, 131104) && !decode(262144, 262144) && decode(262144, 262112) && !decode(2147483616, 32));
    const auto map = [] (std::vector<int64_t> m, int64_t e, bool complete) { return urtq_moe_map(m.data(), m.size(), e, complete); };
    assert(!map({0}, 1, true) && !map({-1, 1, -1, 0}, 2, true) && !map({0, -1}, 2, false) && !map({}, 2, false));
    assert(std::strstr(map({0, -1}, 2, true), "leaves out") && std::strstr(map({}, 1, true), "leaves out"));
    for (bool complete : {false, true})
    {
        assert(std::strstr(map({0, 0}, 1, complete), "twice"));
        for (int64_t bad : {int64_t(-2), int64_t(2), INT64_MIN, int64_t(1) << 32}) assert(std::strstr(map({0, 1, bad}, 2, complete), "not -1 or a local"));
    }
    std::puts("MXL1 plane, E2M1, ABI 2, all six ring schedules, routed workspace, launch limits and route maps passed");
}
