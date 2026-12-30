#pragma once

// SPDX-License-Identifier: MIT
// MXL1. One selector per 32 weights. A set page bit selects an exact 16-byte row of exponents.
#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace mx4 {
constexpr bool rate(int64_t q) { return q == 8 || q == 10 || (q >= 12 && q <= 15); }
constexpr bool exponent(int e) { return e >= 114 && e <= 140; } // 0.5 .. 6 stay normal and finite in FP16.
constexpr bool stretch(uint16_t h) { return h >= 0x400 && h < 0x7c00; }
constexpr int page_words = 36; // 32-bit prefix, 32-bit exception mask, 32 selectors of 16 bits each
constexpr int header_words = 8;

inline uint32_t groups(int64_t n, int64_t k)
{
    if (n <= 0 || k <= 0 || n % 16 || k % 32 || n > INT32_MAX || k > INT32_MAX || n * k / 256 > INT32_MAX)
        throw std::invalid_argument("MXL1 requires N%16=K%32=0 and a positive int32 tile count");
    return n * k / 512;
}

inline std::vector<uint16_t> pack(const uint8_t* scales, int64_t n, int64_t k, uint16_t gain)
{
    const uint32_t count = groups(n, k);
    if (!stretch(gain)) throw std::invalid_argument("invalid MXL1 stretch");
    uint64_t freq[256]{};
    for (int64_t i = 0; i < n*k/32; ++i)
    {
        if (!exponent(scales[i])) throw std::invalid_argument("MXL1 exponent outside [114,140]");
        ++freq[scales[i]];
    }
    const int a = std::max_element(freq, freq + 256) - freq;
    freq[a] = 0;
    const auto* next = std::max_element(freq, freq + 256);
    const int b = *next ? int(next - freq) : a;
    std::vector<uint16_t> plane{0x584d, 0x314c, gain, uint16_t(a | b << 8),
                                uint16_t(n), uint16_t(n >> 16), uint16_t(k), uint16_t(k >> 16)};
    plane.resize(header_words + (count + 31) / 32 * page_words);
    uint32_t rows = 0;
    for (uint32_t t = 0; t < count; ++t)
    {
        const auto h = header_words + (t / 32) * page_words;
        if (t % 32 == 0) { plane[h] = uint16_t(rows); plane[h+1] = uint16_t(rows >> 16); }
        uint8_t e[16];
        bool rare = false;
        for (int c = 0; c < 16; ++c)
        {
            e[c] = scales[((t % (n/16))*16 + c)*(k/32) + t/(n/16)];
            rare |= e[c] != a && e[c] != b;
            if (e[c] != a) plane[h + 4 + t%32] |= 1u << c;
        }
        if (rare)
        {
            plane[h + 4 + t%32] = 0;
            plane[h + 2 + t%32/16] |= 1u << (t%16);
            for (int c = 0; c < 16; c += 2) plane.push_back(e[c] | e[c+1] << 8);
            ++rows;
        }
    }
    return plane;
}

inline bool valid(const uint16_t* p, size_t words, int64_t n, int64_t k)
{
    const uint32_t count = groups(n, k), pages = (count + 31) / 32;
    const size_t fixed = header_words + pages * page_words;
    if (words < fixed || p[0] != 0x584d || p[1] != 0x314c || !stretch(p[2]) ||
        !exponent(p[3] & 255) || !exponent(p[3] >> 8) ||
        p[4] != uint16_t(n) || p[5] != n >> 16 || p[6] != uint16_t(k) || p[7] != k >> 16) return false;
    size_t rows = 0;
    for (uint32_t i = 0; i < pages; ++i)
    {
        const auto* h = p + header_words + i * page_words;
        if (h[0] != uint16_t(rows) || h[1] != rows >> 16) return false;
        for (int j = 0; j < 32; ++j)
        {
            const bool rare = h[2 + j/16] & (1u << (j%16));
            if (i*32 + j >= count && (rare || h[4+j])) return false;
            if (rare && h[4+j]) return false;
            rows += rare;
        }
    }
    if (words != fixed + rows * 8) return false;
    for (size_t i = fixed; i < words; ++i)
        if (!exponent(p[i] & 255) || !exponent(p[i] >> 8)) return false;
    return true;
}
} // namespace mx4
