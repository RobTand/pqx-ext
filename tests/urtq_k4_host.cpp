// SPDX-License-Identifier: MIT
// Check each basis bit of each packed tile through the shipping readers.
#include <cstdio>
#include <cstdlib>
#include "trellis_ring.cuh"
#include "urtq/urtq_wmma_layout.h"

template<int Q, int I>
static void check_span(const uint32_t* tile, int c, const uint32_t* expected)
{
    uint32_t v[pqx_span_size<Q>], w[8];
    if constexpr (pqx_new_rate<Q>) pqx_short_span<Q>(tile, c, v);
    else
    {
        constexpr int K = Q / 2;
        uint32_t u[pqx_span_words<K>()];
        u[0] = tile[pqx_span_wrap(K, c)];
        for (int m = 1; m < pqx_span_words<K>(); ++m) u[m] = tile[pqx_span_first(K, c) + m - 1];
        pqx_span_align<K>(u, 16u - 16u * (c & 1), v);
    }
    pqx_span_k4<Q, I>(v, w, std::make_integer_sequence<int, 8>{});
    for (int j = 0; j < 8; ++j) if (w[j] != expected[32*c + 8*I + j]) std::abort();
}

template<int Q>
static void check_rate()
{
    constexpr int bits = 64 * Q;
    constexpr int mask = Q == 2 ? 5 : Q == 3 || Q == 7 ? 7 : Q == 5 ? 1 : Q % 4 ? 10 : 0;
    uint32_t tile[2 * Q]{}, expected[256];
    for (int bit = 0; bit < bits; ++bit)
    {
        tile[bit / 32] = 1u << (31 - bit % 32);
        int end = 0;
        for (int p = 0; p < 256; ++p)
        {
            const int width = Q / 4 + ((mask >> (p % 4)) & 1);
            end += width;
            if (end != pqx_k4_end(Q, p + 1) || width != pqx_k4_width(Q, p)) std::abort();
            const int shift = (end - 1 - bit + bits) % bits;
            const uint32_t raw = shift < 16 ? 1u << shift : 0;
            expected[p] = width ? raw : ((raw * 32 % 65536 + raw / 2048) ^ 0xa5c3u);
        }
        for (int lane = 0; lane < 32; ++lane)
        {
            uint32_t w[8];
            pqx_lane_k4<Q>(tile, lane, w);
            for (int j = 0; j < 8; ++j) if (w[j] != expected[8*lane + j]) std::abort();
            for (int j = 0; j < 4; ++j)
            {
                const int row = 8*(lane/16) + 2*j, col = lane%16;
                const int p = 32*(col%8) + 8*((row%8)/2) + 4*(col/8) + 2*(row/8);
                if (urtq_hip_wmma_b_stream_pos(lane, j) != p) std::abort();
                uint32_t a, b;
                pqx_lane_pair_k4(tile, Q, lane, j, a, b);
                if (a != expected[8*lane + 2*j] || b != expected[8*lane + 2*j+1]) std::abort();
                pqx_pair_k4(tile, pqx_pair_meta_k4(Q, p), a, b);
                if (a != expected[p] || b != expected[p+1]) std::abort();
            }
        }
        for (int c = 0; c < 8; ++c)
        {
            check_span<Q, 0>(tile, c, expected);
            check_span<Q, 1>(tile, c, expected);
            check_span<Q, 2>(tile, c, expected);
            check_span<Q, 3>(tile, c, expected);
        }
        tile[bit / 32] = 0;
    }
}

int main()
{
    for (unsigned s = 0; s < 65536; ++s)
        if (pqx_phase(s) != ((s * 32 % 65536 + s / 2048) ^ 0xa5c3u)) return 1;
    check_rate<2>(); check_rate<3>(); check_rate<4>(); check_rate<5>(); check_rate<6>(); check_rate<7>();
    check_rate<8>(); check_rate<10>(); check_rate<12>(); check_rate<14>(); check_rate<16>(); check_rate<18>();
    check_rate<20>(); check_rate<22>(); check_rate<24>(); check_rate<26>(); check_rate<28>(); check_rate<32>();
    std::puts("URTQ_K4_HOST_PASS rates=18 lane=all pair=all span=all phase=65536");
}
