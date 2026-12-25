#pragma once

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PrismaQuant Contributors
//
// URTQ1 circular 16-bit bit-window extraction helpers for 16x16 trellis tiles.
// A 16x16 tile at half-bit rate k2 in {2..14, 16} (1.0..7.0 and 8.0 bpp) stores 128 * k2 bits in a circular
// MSB-first ring of 4 * k2 uint32 words. Window t in [0, 255] spans the 16 bits ending at bit offset
// E(t) = ((t + 1) * k2) >> 1 (modulo 128 * k2). Each 32-lane warp assigns lane L positions 8L..8L+7 matching
// the m16n8k16 B-fragment layout:
//   - Rates k2 <= 13: all 8 windows of a lane fit within 3 consecutive ring words.
//   - Rates k2 in {14, 16}: split into two 4-window halves of 3 words each.
// Compiles for device code, or for host verification with -DPQX_COMPAT_HOST_TEST.

#include <utility>

#include "pqx_compat.cuh"

#if defined(PQX_COMPAT_HOST_TEST)
    #define PQX_RING_FN inline
#else
    #define PQX_RING_FN __device__ __forceinline__
#endif

PQX_RING_FN uint32_t pqx_ring_fshr(uint32_t lo, uint32_t hi, uint32_t n)
{
#if defined(PQX_COMPAT_HOST_TEST)
    return pqx_fshr_ref(lo, hi, n);
#else
    return pqx_fshr(lo, hi, n);
#endif
}

PQX_RING_FN uint32_t pqx_ring_bytesum_add(uint32_t a, uint32_t c)
{
#if defined(PQX_COMPAT_HOST_TEST)
    return pqx_bytesum_add_ref(a, c);
#else
    return pqx_bytesum_add(a, c);
#endif
}

// Pack (idx0 | idx1 << 6 | idx2 << 12 | shift << 18) for the three consecutive ring words ending at bit `end`.
PQX_RING_FN uint32_t pqx_ring_meta_at(int k2, int end)
{
    const int ring_words = 4 * k2;
    const int bit_pos = end + 128 * k2;
    const uint32_t idx2 = static_cast<uint32_t>(((bit_pos - 1) >> 5) - ring_words);
    const uint32_t idx1 = idx2 ? idx2 - 1u : static_cast<uint32_t>(ring_words - 1);
    const uint32_t idx0 = idx1 ? idx1 - 1u : static_cast<uint32_t>(ring_words - 1);
    const uint32_t rshift = static_cast<uint32_t>((-bit_pos) & 31);
    return idx0 | (idx1 << 6) | (idx2 << 12) | (rshift << 18);
}

// Per-lane descriptor anchored at window `last` (7 for full/upper half, 3 for lower half when k2 >= 14).
PQX_RING_FN uint32_t pqx_ring_lane_meta(int k2, int lane, int last = 7)
{
    return pqx_ring_meta_at(k2, ((8 * lane + last + 1) * k2) >> 1);
}

// Extract window J from the 64-bit aligned stream (mid:lo) whose LSB aligns with the end of window LAST.
template <int K2, int J, int LAST>
PQX_RING_FN uint32_t pqx_ring_win(uint32_t lo, uint32_t mid)
{
    constexpr int offset = (((LAST + 1) * K2) >> 1) - (((J + 1) * K2) >> 1);
    static_assert(offset >= 0 && offset + 16 <= 64, "window must lie within 64-bit aligned slice");
    if constexpr (offset + 16 <= 32)
        return (lo >> offset) & 0xFFFFu;
    else if constexpr (offset >= 32)
        return (mid >> (offset - 32)) & 0xFFFFu;
    else
        return pqx_ring_fshr(lo, mid, offset) & 0xFFFFu;
}

template <int K2, int LAST, int FIRST, int... J>
PQX_RING_FN void pqx_ring_wins(uint32_t lo, uint32_t mid, uint32_t (&w)[8], std::integer_sequence<int, J...>)
{
    ((w[FIRST + J] = pqx_ring_win<K2, FIRST + J, LAST>(lo, mid)), ...);
}

// Extract windows FIRST..LAST from the three preloaded ring words described by `meta`.
template <int K2, int FIRST, int LAST>
PQX_RING_FN void pqx_ring_extract_words(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t meta, uint32_t (&w)[8])
{
    const uint32_t sh = meta >> 18;
    const uint32_t lo = pqx_ring_fshr(u2, u1, sh);
    const uint32_t mid = pqx_ring_fshr(u1, u0, sh);
    pqx_ring_wins<K2, LAST, FIRST>(lo, mid, w, std::make_integer_sequence<int, LAST - FIRST + 1>{});
}

template <int K2, int FIRST, int LAST>
PQX_RING_FN void pqx_ring_extract(const uint32_t* tile, uint32_t meta, uint32_t (&w)[8])
{
    pqx_ring_extract_words<K2, FIRST, LAST>(
        tile[meta & 63u], tile[(meta >> 6) & 63u], tile[(meta >> 12) & 63u], meta, w);
}

// Register cache of ring words for one lane: 3 words for k2 <= 13, 6 words (upper + lower halves) for k2 >= 14.
template <int K2>
struct PqxRingWords
{
    uint32_t u[K2 >= 14 ? 6 : 3];
};

template <int K2>
PQX_RING_FN void pqx_ring_load(const uint32_t* tile, uint32_t meta, uint32_t meta3, PqxRingWords<K2>& r)
{
    r.u[0] = tile[meta & 63u];
    r.u[1] = tile[(meta >> 6) & 63u];
    r.u[2] = tile[(meta >> 12) & 63u];
    if constexpr (K2 >= 14)
    {
        r.u[3] = tile[meta3 & 63u];
        r.u[4] = tile[(meta3 >> 6) & 63u];
        r.u[5] = tile[(meta3 >> 12) & 63u];
    }
}

// Decode all 8 windows for a lane from preloaded ring words.
template <int K2>
PQX_RING_FN void pqx_ring_extract8_words(const PqxRingWords<K2>& r, uint32_t meta, uint32_t (&w)[8], uint32_t meta3 = 0)
{
    static_assert(K2 >= 2 && K2 <= 16 && K2 != 15, "k2 must be in 2..14 or 16");
    if constexpr (K2 <= 13)
    {
        pqx_ring_extract_words<K2, 0, 7>(r.u[0], r.u[1], r.u[2], meta, w);
    }
    else
    {
        pqx_ring_extract_words<K2, 0, 3>(r.u[3], r.u[4], r.u[5], meta3, w);
        pqx_ring_extract_words<K2, 4, 7>(r.u[0], r.u[1], r.u[2], meta, w);
    }
}

template <int K2>
PQX_RING_FN void pqx_ring_extract8(const uint32_t* tile, uint32_t meta, uint32_t (&w)[8], uint32_t meta3 = 0)
{
    PqxRingWords<K2> r;
    pqx_ring_load<K2>(tile, meta, meta3, r);
    pqx_ring_extract8_words<K2>(r, meta, w, meta3);
}

// 32-window contiguous span for staged GEMV / MoE decode (lane c covers positions 32c..32c+31).
// Loading the consecutive ring words once avoids redundant per-group word fetches.
// Even k2 aligns at bit 32 + E(j); odd k2 shifts by sh16 = 16 - 16 * (c & 1) to align at bit 16 + E(j).
template <int K2> constexpr int pqx_span_words() { return K2 % 2 == 0 ? K2 / 2 + 1 : (K2 + 3) / 2; }
template <int K2> constexpr int pqx_span_len() { return K2 % 2 == 0 ? pqx_span_words<K2>() : pqx_span_words<K2>() - 1; }

PQX_RING_FN int pqx_span_first(int k2, int c) { return (c * k2) >> 1; }
PQX_RING_FN int pqx_span_wrap(int k2, int c) { return c ? ((c * k2) >> 1) - 1 : 4 * k2 - 1; }

template <int K2, int... M>
PQX_RING_FN void pqx_span_align_seq(const uint32_t (&u)[pqx_span_words<K2>()], uint32_t sh16,
                                    uint32_t (&v)[pqx_span_len<K2>()], std::integer_sequence<int, M...>)
{
    if constexpr (K2 % 2 == 0)
        ((v[M] = u[M]), ...);
    else
        ((v[M] = pqx_ring_fshr(u[M + 1], u[M], sh16)), ...);
}

template <int K2>
PQX_RING_FN void pqx_span_align(const uint32_t (&u)[pqx_span_words<K2>()], uint32_t sh16,
                                uint32_t (&v)[pqx_span_len<K2>()])
{
    pqx_span_align_seq<K2>(u, sh16, v, std::make_integer_sequence<int, pqx_span_len<K2>()>{});
}

template <int K2, int J>
PQX_RING_FN uint32_t pqx_span_win(const uint32_t (&v)[pqx_span_len<K2>()])
{
    constexpr int end_bit = (K2 % 2 == 0 ? 32 : 16) + (((J + 1) * K2) >> 1);
    constexpr int word_idx = (end_bit - 1) >> 5;
    constexpr int rshift = (-end_bit) & 31;
    static_assert(word_idx < pqx_span_len<K2>() && (rshift <= 16 || word_idx >= 1), "window out of span");
    if constexpr (rshift <= 16)
    {
#if !defined(PQX_COMPAT_HOST_TEST) && !PQX_HIP
        if constexpr (rshift == 8)
            return __byte_perm(v[word_idx], 0u, 0x4421u);
#endif
        return (v[word_idx] >> rshift) & 0xFFFFu;
    }
    else
        return pqx_ring_fshr(v[word_idx], v[word_idx - 1], rshift) & 0xFFFFu;
}

template <int K2, int I, int... J>
PQX_RING_FN void pqx_span_wins(const uint32_t (&v)[pqx_span_len<K2>()], uint32_t (&w)[8],
                               std::integer_sequence<int, J...>)
{
    ((w[J] = pqx_span_win<K2, 8 * I + J>(v)), ...);
}

template <int K2, int I>
PQX_RING_FN void pqx_span_extract8(const uint32_t (&v)[pqx_span_len<K2>()], uint32_t (&w)[8])
{
    pqx_span_wins<K2, I>(v, w, std::make_integer_sequence<int, 8>{});
}

// Descriptor for an adjacent pair of windows (p, p + 1) with even p: idx_lo | idx_hi << 6 | shift << 12.
PQX_RING_FN uint32_t pqx_ring_pair_meta(int k2, int p)
{
    const int ring_words = 4 * k2;
    const int bit_pos = (((p + 2) * k2) >> 1) + 128 * k2;
    const uint32_t hi = static_cast<uint32_t>(((bit_pos - 1) >> 5) - ring_words);
    const uint32_t lo = hi ? hi - 1u : static_cast<uint32_t>(ring_words - 1);
    const uint32_t rshift = static_cast<uint32_t>((-bit_pos) & 31);
    return lo | (hi << 6) | (rshift << 12);
}

// Extract window pair (wa = window p, wb = window p + 1) from two consecutive ring words.
template <int K2>
PQX_RING_FN void pqx_ring_pair_words(uint32_t lo, uint32_t hi, uint32_t meta, uint32_t& wa, uint32_t& wb)
{
    const uint32_t aligned = pqx_ring_fshr(hi, lo, meta >> 12);
    wb = aligned & 0xFFFFu;
    wa = (aligned >> ((K2 + 1) >> 1)) & 0xFFFFu;
}

template <int K2>
PQX_RING_FN void pqx_ring_pair(const uint32_t* tile, uint32_t meta, uint32_t& wa, uint32_t& wb)
{
    pqx_ring_pair_words<K2>(tile[meta & 63u], tile[(meta >> 6) & 63u], meta, wa, wb);
}
