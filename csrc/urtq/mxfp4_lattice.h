#pragma once

// SPDX-License-Identifier: MIT
// MXL1. The source bytes determine both the exponent selectors and the stretch table.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>

// One matrix on the device: the parameter of the dense MXL1 kernels and a row of the table of Mxfp4MoePlan
struct MxDecode
{
    const uint32_t* tiles;
    const uint16_t *plane, *pages, *rows;   // the whole plane, its first page and its first exception row
    int k, n, q, bf16;
    int lo, span, common;                   // plane[2] and plane[3]: lowest exponent, table entries, the two exponents
};
using MxMoeEntry = MxDecode;
static_assert(sizeof(MxMoeEntry) == 64, "Mxfp4MoePlan has a table of 192 bytes for each expert: w1, w3, w2");

namespace mx4 {
constexpr bool rate(int64_t q) { return q == 8 || q == 10 || (q >= 12 && q <= 15); }
constexpr int min_e = 114, max_e = 140; // 0.5 .. 6 stay normal and finite in FP16.
constexpr double gain = 1.1 / 0.293886130554747; // RMS of the 65,536 canonical FP16 cubic states.
constexpr float reach = 3.53125f, max_stretch = float(6 * gain);
constexpr int page_words = 36; // 32-bit prefix, 32-bit exception mask, 32 selectors of 16 bits each
constexpr int header_words = 8;

inline uint32_t groups(int64_t n, int64_t k)
{
    if (n <= 0 || k <= 0 || n % 16 || k % 32 || n > INT32_MAX || k > INT32_MAX || n * k / 256 > INT32_MAX)
        throw std::invalid_argument("MXL1 requires N%16=K%32=0 and a positive int32 tile count");
    return n * k / 512;
}

using Counts = std::array<uint64_t, 256>;

inline uint16_t pair(Counts freq)
{
    const int a = std::max_element(freq.begin(), freq.end()) - freq.begin();
    freq[a] = 0;
    const auto next = std::max_element(freq.begin(), freq.end());
    const int b = *next ? int(next - freq.begin()) : a;
    return uint16_t(a | b << 8);
}

inline std::vector<uint16_t> pack(const uint8_t* scales, int64_t n, int64_t k, const uint8_t* weights)
{
    const uint32_t count = groups(n, k);
    Counts freq{}, squares{};
    int lo = max_e, hi = min_e;
    constexpr uint8_t sq[] = {0, 1, 4, 9, 16, 36, 64, 144}; // (2 * E2M1)^2
    for (int64_t i = 0; i < n*k/32; ++i)
    {
        const int e = scales[i];
        if (e < min_e || e > max_e) throw std::invalid_argument("MXL1 exponent outside [114,140]");
        lo = std::min(lo, e);
        hi = std::max(hi, e);
        ++freq[e];
        int sum = 0;
        for (int j = 0; j < 16; ++j)
        {
            const auto x = weights[16*i+j];
            sum += sq[x & 7] + sq[(x >> 4) & 7];
        }
        squares[e] += sum;
    }
    const int span = hi - lo + 1, offset = header_words + 2*span;
    std::vector<uint16_t> plane{0x584d, 0x314c, uint16_t(lo | span << 8), pair(freq),
                                uint16_t(n), uint16_t(n >> 16), uint16_t(k), uint16_t(k >> 16)};
    plane.resize(offset + (count + 31) / 32 * page_words);
    for (int e = lo; e <= hi; ++e)
        if (freq[e])
        {
            const double rms = std::sqrt(double(squares[e]) / (128 * freq[e]));
            const float s = std::ldexp(std::max(double(reach), gain * rms), e - 127);
            std::memcpy(plane.data() + header_words + 2*(e-lo), &s, sizeof s);
        }
    const int a = plane[3] & 255, b = plane[3] >> 8;
    uint32_t rows = 0;
    for (uint32_t t = 0; t < count; ++t)
    {
        const auto h = offset + (t / 32) * page_words;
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

// The blocks of a launch in x. mx_decode has 256 threads for 8 blocks of 32 x 16 weights, and a product has kMxThreads for 64 outputs.
// A launch needs fewer than 2^32 threads in x (the HIP limit; CUDA allows more).
constexpr int64_t decode_blocks(int64_t n, int64_t k) { return (n*k/512 + 7) / 8; }
constexpr int64_t linear_blocks(int64_t n) { return (n + 63) / 64; }
constexpr bool one_launch(int64_t blocks, int64_t threads) { return blocks * threads < int64_t(1) << 32; }

// One pass of the routed plan. Its S = rows topk slots go to chunks of chunk_rows places, and a chunk has one expert. An expert with s > 0
// slots needs at most s / chunk_rows + 1 chunks, so this chunk count holds for every route.
constexpr int64_t pass_rows = 2048, chunk_rows = 32;
struct Pass
{
    int64_t slots, chunks, mid, bytes;      // mid: the byte offset of the BF16 input of w2, [slots, i]. Before it: int32 [chunks, chunk_rows]
};
inline Pass pass(int64_t rows, int64_t topk, int64_t experts, int64_t i)
{
    const auto align = [](int64_t b) { return (b + 255) / 256 * 256; };
    Pass p{};
    p.slots = (rows < pass_rows ? rows : pass_rows) * topk;
    p.chunks = p.slots / chunk_rows + (p.slots < experts ? p.slots : experts);
    p.mid = align(p.chunks * chunk_rows * 4);
    p.bytes = p.mid + align(p.slots * i * 2);
    return p;
}

inline bool valid(const uint16_t* p, size_t words, int64_t n, int64_t k)
{
    const uint32_t count = groups(n, k), pages = (count + 31) / 32;
    if (words < header_words || p[0] != 0x584d || p[1] != 0x314c ||
        p[4] != uint16_t(n) || p[5] != n >> 16 || p[6] != uint16_t(k) || p[7] != k >> 16) return false;
    const int lo = p[2] & 255, span = p[2] >> 8, hi = lo + span - 1, a = p[3] & 255, b = p[3] >> 8;
    const size_t offset = header_words + 2*span, fixed = offset + pages * page_words;
    if (!span || lo < min_e || hi > max_e || words < fixed) return false;
    Counts freq{};
    size_t rows = 0;
    for (uint32_t i = 0; i < pages; ++i)
    {
        const auto* h = p + offset + i * page_words;
        if (h[0] != uint16_t(rows) || h[1] != rows >> 16) return false;
        for (int j = 0; j < 32; ++j)
        {
            const bool rare = h[2 + j/16] & (1u << (j%16));
            const auto selector = h[4+j];
            if (i*32 + j >= count)
            {
                if (rare || selector) return false;
                continue;
            }
            if (!rare)
            {
                if (a == b && selector) return false;
                const int ones = __builtin_popcount(selector);
                freq[a] += 16 - ones;
                freq[b] += ones;
                continue;
            }
            if (selector || fixed + 8*(rows+1) > words) return false;
            const auto* row = reinterpret_cast<const uint8_t*>(p + fixed + 8*rows++);
            bool needed = false;
            for (int c = 0; c < 16; ++c)
            {
                needed |= row[c] != a && row[c] != b;
                ++freq[row[c]];
            }
            if (!needed) return false;
        }
    }
    if (words != fixed + rows * 8 || pair(freq) != p[3] || !freq[lo] || !freq[hi]) return false;
    for (int e = 0; e < 256; ++e)
    {
        if (e < lo || e > hi) { if (freq[e]) return false; continue; }
        const auto* entry = p + header_words + 2*(e-lo);
        if (!freq[e]) { if (entry[0] || entry[1]) return false; continue; }
        float s;
        std::memcpy(&s, entry, sizeof s);
        const float u = std::ldexp(1.f, e - 127);
        if (!(s >= reach*u && s <= max_stretch*u)) return false;
    }
    return true;
}
} // namespace mx4
