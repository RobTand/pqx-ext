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
#define PQX_BF16_HOST_TEST
#include "pqx_bf16_math.cuh"
#include "native_fp/native_fp_guards.h"
#include "urtq/urtq_guards.h"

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

static uint32_t ref_window(const uint32_t* t, int k2, int e)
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
            const uint32_t want = ref_window(tile.data(), K2, e);
            const uint32_t a = lane_window<K2>(tile.data(), p), b = pair_window<K2>(tile.data(), p);
            const uint32_t d = span_window<K2>(tile.data(), p);
            checked += 3;
            if ((want != s || a != s || b != s || d != s) && ++fail <= 5)
                std::printf("FAIL k2=%d p=%d s=%u ref=%u lane=%u pair=%u span=%u\n", K2, p, s, want, a, b, d);
        }
    }
    return fail;
}

// Host forms of the packed FP16 and FP8 instructions. Use the same three FP16 roundings as urtq_act_oracle.py.
static float cubic(uint32_t s)
{
    const auto rn = [](float x) { return pqx_f16_to_f32(pqx_f32_to_f16(x)); };
    const uint32_t z = pqx_bytesum_add_ref(s * 0x83DCD12Du, 0);
    const float t = rn((1024 + z) * pqx_f16_to_f32(0x16EE) + pqx_f16_to_f32(0xC131));
    return rn(t * rn(1 + t * t));
}
static auto urtq_cw2(uint32_t a, uint32_t b) { return std::make_pair(cubic(a), cubic(b)); }
static float __low2float(std::pair<float, float> v) { return v.first; }
static float __high2float(std::pair<float, float> v) { return v.second; }
static uint32_t pqx_cvt_fp8x2(float a, float b) { return nfp_f32_to_e4m3fn_rn(a) | (nfp_f32_to_e4m3fn_rn(b) << 8); }
#include "urtq/urtq_act_decode.cuh"

template <int BN, bool INT>
static bool check_decode(std::mt19937& rng, int rate, bool hip)
{
    constexpr int K = 272, LD = 384;
    UrtqShape s{K, {16, 272, 144}, {3, rate, 16}, 3, 2};
    UrtqLeaf leaves[3]{};
    std::vector<uint32_t> words[3];
    for (int i = 0; i < 3; ++i)
    {
        words[i].resize(K / 16 * (s.n[i] / 16) * 4 * s.k2[i]);
        for (auto& w : words[i]) w = rng();
        leaves[i].trellis = words[i].data();
        leaves[i].n = s.n[i];
        leaves[i].k2 = s.k2[i];
        leaves[i].su_idx = i & 1;
    }
    const int ids[] = {0, 1, 2};
    UrtqActLayout l;
    if (urtq_act_layout(s, leaves, {INT ? kActInt8 : kActFp8, ids, 3}, hip ? kUrtqTargetGfx1201 : kUrtqTargetSm121a, 257, l)) return false;
    int8_t a[LD];
    for (auto& x : a) x = static_cast<int>(rng() % 255) - 127;  // Nonzero padding exposes a wide dot past K.
    for (int start = 0; start < l.tiles_n * 128; start += BN)
    {
        const int li = start >= l.tile[2] * 128 ? 2 : start >= l.tile[1] * 128 ? 1 : 0;
        const UrtqLeaf& L = leaves[li];
        const int n0 = start - 128 * l.tile[li];
        if (n0 % BN || (li < 2 && start + BN > l.tile[li + 1] * 128)) return false;
        int dots[BN][LD / 128] = {};
        for (int j = 0; j < LD / 64; ++j)
        {
            uint32_t raw[BN * 16];
            uint8_t b[BN * 64];
            std::memset(raw, 0xA5, sizeof raw);
            std::memset(b, 0x5A, sizeof b);
            for (int x = 0; x < BN * 4; ++x)
                if (auto src = urtq_act_chunk<BN>(L, n0, K, j, x)) std::memcpy(raw + 4 * x, src, 16);
            for (int tid = 0; tid < 256; ++tid) urtq_act_decode_b<BN, INT>(L, n0, K, j, tid, raw, b);
            for (int c = 0; c < BN; ++c)
                for (int r = 0; r < 64; ++r)
                {
                    const int n = n0 + c, k = 64 * j + r;
                    const uint8_t got = b[64 * c + (r ^ ((c & 6) << 3))];
                    if (n >= L.n || k >= K) { if (got) return false; continue; }
                    // Reconstruct the old row-major weight from individual MSB-first bits, without any pair metadata.
                    const int pos = 32 * (n % 8) + 8 * (k % 8 / 2) + 4 * (n % 16 / 8) + 2 * (k % 16 / 8) + k % 2;
                    const uint32_t* t = L.trellis + (k / 16 * (L.n / 16) + n / 16) * 4 * L.k2;
                    const float v = cubic(ref_window(t, L.k2, (pos + 1) * L.k2 / 2));
                    if (INT)
                    {
                        const int w = static_cast<int>(std::nearbyint(v * (1.0f / (1.5068359375f / 127.0f))));
                        if (static_cast<int8_t>(got) != w) return false;
                        dots[c][k / 128] += w * a[k];
                    }
                    else
                    {
                        const float q = std::ldexp(1.0f, std::ilogb(v * 64) - 3);
                        if (nfp_e4m3fn_to_f32(got) != std::nearbyint(v * 64 / q) * q) return false;
                    }
                }
        }
        if (INT)
            for (int c = 0; c < BN && n0 + c < L.n; ++c)
                for (int g = 0; g < LD / 128; ++g)
                    if (urtq_act_wide_dot(L, K, n0 + c, g, a + g * 128) != dots[c][g]) return false;
    }
    return true;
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
    for (int k2 : {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16})
        if (!check_decode<128, false>(rng, k2, false) || !check_decode<64, true>(rng, k2, false) ||
            !check_decode<256, false>(rng, k2, true) || !check_decode<128, true>(rng, k2, true))
        {
            std::printf("FAIL FP8 or INT8 tile or wide dot k2=%d\n", k2);
            ++fail;
        }
    std::printf("URTQ_RING_HOST rates=14 fused_layouts=4 windows_checked=%ld fail=%ld\n", checked, fail);
    return fail == 0 ? 0 : 1;
}
