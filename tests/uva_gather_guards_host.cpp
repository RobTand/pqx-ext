// SPDX-License-Identifier: MIT

#include "uva_gather/uva_gather_guards.h"
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#endif

static void require(bool ok, const char* what, unsigned w = 0, unsigned s = 0)
{
    if (!ok) {
        std::fprintf(stderr, "FAIL %s (weight=%02x scale=%08x)\n", what, w, s);
        std::exit(1);
    }
}

static uint32_t bits(float f)
{
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return u;
}

static float value(uint32_t u)
{
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static double weight(unsigned w)
{
    const int e = (w >> 3) & 15;
    const double x = (w & 127) == 127 ? std::numeric_limits<double>::quiet_NaN()
        : std::ldexp((w & 7) / 8.0 + (e != 0), e ? e - 7 : -6);
    return w & 128 ? -x : x;
}

// Round the magnitude to an integral count of BF16 units in its binade.
static uint16_t bf16(double x)
{
    if (std::isnan(x)) return 0x7fc0;
    const unsigned sign = std::signbit(x) ? 0x8000 : 0;
    x = std::abs(x);
    if (x >= 0x1p128) return sign | 0x7f80;
    if (x == 0) return sign;
    const int e = std::max(-126, std::ilogb(x));
    const unsigned units = static_cast<unsigned>(std::nearbyint(std::ldexp(x, 7 - e)));
    return sign | ((e + 126) * 128 + units);
}

struct Case { uint8_t w; uint32_t scale; uint16_t expected; };

static void verify(const std::vector<uint16_t>& groups, const std::vector<Case>& rows)
{
    for (unsigned w = 0; w < 256; ++w)
        for (unsigned s = 0; s < 256; ++s)
            require(uva_dequant_e4m3_e8m0_bf16(w, s) == groups[w * 256 + s], "E8M0", w, s);
    for (const auto& c : rows)
        require(uva_dequant_e4m3_rowscale_bf16(c.w, value(c.scale)) == c.expected, "FP32", c.w, c.scale);
}

static void check_math()
{
#if defined(__x86_64__) || defined(_M_X64)
    const unsigned saved = _mm_getcsr(), flush = (1u << 15) | (1u << 6);
    _mm_setcsr(saved & ~flush);
    volatile float tiny = std::numeric_limits<float>::min(), half = 0.5f;
    volatile float sub = value(0x400000), two = 2.0f;
    require(bits(tiny * half) == 0x400000 && bits(sub * two) == 0x800000, "FTZ/DAZ off");
#endif
    std::vector<uint16_t> groups;
    std::vector<Case> rows;
    for (unsigned w = 0; w < 256; ++w) {
        const double x = weight(w);
        const uint32_t decoded = bits(uva_e4m3fn_to_f32(w));
        require(decoded == (std::isnan(x) ? (w & 128 ? 0xffc00000u : 0x7fc00000u) : bits(float(x))),
                "E4M3fn", w);
        for (unsigned s = 0; s < 256; ++s) {
            const double y = s == 255 ? std::numeric_limits<double>::quiet_NaN()
                                      : s ? std::ldexp(1.0, int(s) - 127) : 0.0;
            require(bits(uva_e8m0_to_f32(s)) == (s == 255 ? 0x7fc00000u : bits(float(y))), "E8M0 decode", w, s);
            groups.push_back(bf16(x * y));
        }
        for (uint32_t b : {0u, 1u, 2u, 0x7fffu, 0x8000u, 0x8001u, 0x18000u, 0x3fffffu, 0x400000u,
                           0x7fffffu, 0x800000u, 0x800001u, 0x1000001u, 0x47fffffu, 0x4ffffffu,
                           0x5000000u, 0x3eaaaaabu, 0x3f800000u, 0x3f808000u, 0x3f818000u, 0x3f818001u,
                           0x7f7f7fffu, 0x7f7f8000u, 0x7f7fffffu, 0x7f800000u, 0x7f800001u, 0x7fc12345u}) {
            for (uint32_t sign : {0u, 0x80000000u}) {
                const float s = value(sign | b);
                require(uva_f32_to_bf16_rn(s) == bf16(s), "BF16 cast", w, sign | b);
                const float product = static_cast<float>(x * double(s));
                rows.push_back({uint8_t(w), sign | b, bf16(product)});
            }
        }
    }
    verify(groups, rows);
#if defined(__x86_64__) || defined(_M_X64)
    _mm_setcsr(saved | flush);
    require(bits(tiny * half) == 0 && bits(sub * two) == 0, "FTZ/DAZ on");
    verify(groups, rows);
    _mm_setcsr(saved);
#endif
    std::printf("Verified %zu E8M0 and %zu FP32 products\n", groups.size(), rows.size());
}

int main()
{
    uint64_t n = 0;
    require(uva_checked_mul_u64(UINT64_MAX, 1, n) && n == UINT64_MAX, "multiply limit");
    require(!uva_checked_mul_u64(UINT64_MAX, 2, n), "multiply overflow");
    require(uva_checked_add_u64(UINT64_MAX - 1, 1, n) && n == UINT64_MAX, "add limit");
    require(!uva_checked_add_u64(UINT64_MAX, 1, n), "add overflow");
    require(uva_checked_table_bytes(1LL << 30, 32, 2, n) && n == (1ULL << 36), "large plane");
    require(!uva_checked_table_bytes(1LL << 62, 2, 2, n) && !uva_checked_table_bytes(-1, 1, 2, n), "bad plane");
    int64_t i = -1;
    require(!uva_index_in_bounds(INT64_MIN, 1, 5, i) && !uva_index_in_bounds(-1, INT64_MAX, 1, i), "lower bound");
    require(!uva_index_in_bounds(INT64_MAX, 0, INT64_MAX, i), "upper bound");
    require(uva_index_in_bounds(INT64_MAX, INT64_MAX - 1, 2, i) && i == 1, "high shard");
    require(uva_index_in_bounds(INT64_MAX, INT64_MAX, 1, i) && i == 0, "one row");
    require(!uva_index_in_bounds(0, -1, 1, i) && !uva_index_in_bounds(0, 0, 0, i), "bad range");
    require(uva_canary_row_indices(1, 2) == std::vector<int64_t>{0}, "one canary");
    require(uva_canary_row_indices(20, 1LL << 30) == std::vector<int64_t>{0, 10, 19, 3, 4, 5, 7, 8, 9, 15, 16, 17},
            "4, 8 and 16 GiB");
    require(uva_canary_row_indices(10, (1LL << 30) + 1) == std::vector<int64_t>{0, 5, 9, 2, 3, 4, 6, 7, 8},
            "unaligned crossings");
    for (int flags = 0; flags < 8; ++flags) {
        require(uva_device_is_discrete_eligible(flags & 1, flags & 2, flags & 4, false) == (flags == 6), "cuda topology");
        require(uva_device_is_discrete_eligible(flags & 1, flags & 2, flags & 4, true) == ((flags & 5) == 4), "hip topology");
    }
    check_math();
}
