// SPDX-License-Identifier: MIT
// V2 (host build): every 16-bit window value s at every ring position p of every URTQ rate, through the shared
// extractor of csrc/trellis_ring.cuh (class A for k2 <= 13, class B for 14 and 16), the pair extractor and the GEMV
// lane span (position p in the span of lane p / 32, window p % 32).
// Build: g++ -O2 -std=c++17 -DPQX_COMPAT_HOST_TEST -I csrc tests/urtq_ring_host.cpp
#include <cstdio>
#include <cstdint>
#include <random>
#include <vector>
#include "trellis_ring.cuh"

// Write the 16-bit window s that ends at ring bit e (MSB-first, circular over 128 k2 bits)
static void put_window(std::vector<uint32_t>& t, int k2, int e, uint32_t s)
{
    const int L = 128 * k2;
    for (int h = 0; h < 16; ++h)
    {
        const int bit = ((e - 16 + h) % L + L) % L;
        const uint32_t v = (s >> (15 - h)) & 1u;
        uint32_t& w = t[bit >> 5];
        const uint32_t m = 1u << (31 - (bit & 31));
        w = v ? (w | m) : (w & ~m);
    }
}

static uint32_t ref_window(const std::vector<uint32_t>& t, int k2, int e)
{
    const int L = 128 * k2;
    uint32_t s = 0;
    for (int h = 0; h < 16; ++h)
    {
        const int bit = ((e - 16 + h) % L + L) % L;
        s = (s << 1) | ((t[bit >> 5] >> (31 - (bit & 31))) & 1u);
    }
    return s;
}

template <int K2> static uint32_t lane_window(const uint32_t* tile, int p)
{
    uint32_t w[8];
    const int lane = p >> 3;
    pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, lane), w, K2 >= 14 ? pqx_ring_lane_meta(K2, lane, 3) : 0u);
    return w[p & 7];
}

template <int K2> static uint32_t pair_window(const uint32_t* tile, int p)
{
    uint32_t a, b;
    pqx_ring_pair<K2>(tile, pqx_ring_pair_meta(K2, p & ~1), a, b);
    return (p & 1) ? b : a;
}

template <int K2> static uint32_t span_window(const uint32_t* tile, int p)
{
    const int c = p >> 5;
    uint32_t u[pqx_span_words<K2>()], v[pqx_span_len<K2>()], w[8];
    u[0] = tile[pqx_span_wrap(K2, c)];
    for (int m = 1; m < pqx_span_words<K2>(); ++m) u[m] = tile[pqx_span_first(K2, c) + m - 1];
    pqx_span_align<K2>(u, 16u - 16u * static_cast<uint32_t>(c & 1), v);
    switch ((p >> 3) & 3)
    {
        case 0: pqx_span_extract8<K2, 0>(v, w); break;
        case 1: pqx_span_extract8<K2, 1>(v, w); break;
        case 2: pqx_span_extract8<K2, 2>(v, w); break;
        default: pqx_span_extract8<K2, 3>(v, w); break;
    }
    return w[p & 7];
}

template <int K2> static long run_rate(std::mt19937& rng, long& checked)
{
    long fail = 0;
    std::vector<uint32_t> tile(4 * K2);
    for (int p = 0; p < 256; ++p)
    {
        for (auto& u : tile) u = rng();
        const int e = ((p + 1) * K2) >> 1;
        for (uint32_t s = 0; s < 65536u; ++s)
        {
            put_window(tile, K2, e, s);
            const uint32_t want = ref_window(tile, K2, e);
            const uint32_t a = lane_window<K2>(tile.data(), p), b = pair_window<K2>(tile.data(), p);
            const uint32_t d = span_window<K2>(tile.data(), p);
            checked += 3;
            if ((want != s || a != s || b != s || d != s) && ++fail <= 5)
                std::printf("FAIL k2=%d p=%d s=%u ref=%u lane=%u pair=%u span=%u\n", K2, p, s, want, a, b, d);
        }
    }
    return fail;
}

int main()
{
    std::mt19937 rng(20261220u);
    long fail = 0, checked = 0;
    fail += run_rate<2>(rng, checked);  fail += run_rate<3>(rng, checked);
    fail += run_rate<4>(rng, checked);  fail += run_rate<5>(rng, checked);  fail += run_rate<6>(rng, checked);
    fail += run_rate<7>(rng, checked);  fail += run_rate<8>(rng, checked);  fail += run_rate<9>(rng, checked);
    fail += run_rate<10>(rng, checked); fail += run_rate<11>(rng, checked); fail += run_rate<12>(rng, checked);
    fail += run_rate<13>(rng, checked); fail += run_rate<14>(rng, checked); fail += run_rate<16>(rng, checked);
    std::printf("URTQ_RING_HOST rates=14 windows_checked=%ld fail=%ld\n", checked, fail);
    return fail == 0 ? 0 : 1;
}
