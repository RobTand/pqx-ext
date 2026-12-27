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
#include <type_traits>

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

// PQX 1.1. Count bits before slot p. The odd schedules put the wider shifts first.
PQX_RING_FN constexpr int pqx_k4_end(int q, int p)
{
    if (q == 2) return (p + 1) >> 1;
    if (!(q & 1)) return p * q >> 2;
    const int j = p & 3, extra = q & 3;
    return (p >> 2) * q + j * (q >> 2) + (j < extra ? j : extra);
}

PQX_RING_FN constexpr int pqx_k4_width(int q, int p)
{
    return pqx_k4_end(q, p + 1) - pqx_k4_end(q, p);
}

PQX_RING_FN uint32_t pqx_phase(uint32_t s)
{
    return (((s << 5) | (s >> 11)) & 65535u) ^ 0xa5c3u;
}

PQX_RING_FN uint32_t pqx_emission(uint32_t s, int width)
{
    return width ? s : pqx_phase(s);
}

template<int Q> constexpr bool pqx_new_rate = Q == 2 || (Q & 1);

// The upper bits hold the gap. The funnel uses only the low five shift bits.
PQX_RING_FN uint32_t pqx_pair_meta_k4(int q, int p)
{
    const int end = pqx_k4_end(q, p + 2);
    const unsigned hi = (end - 1) >> 5, lo = hi ? hi - 1 : 2 * q - 1;
    return lo | (hi << 6) | (((-end) & 31u) << 12) | ((end - pqx_k4_end(q, p + 1)) << 17);
}

PQX_RING_FN void pqx_pair_words_k4(uint32_t lo, uint32_t hi, uint32_t meta, uint32_t& a, uint32_t& b)
{
    const uint32_t v = pqx_ring_fshr(hi, lo, (meta >> 12) & 31u), gap = meta >> 17;
    a = (v >> gap) & 65535u;
    b = pqx_emission(v & 65535u, gap);
}

template<int Q>
PQX_RING_FN uint32_t pqx_lane_meta_k4(int lane, int last = 7)
{
    if constexpr (pqx_new_rate<Q>) return pqx_pair_meta_k4(Q, 8 * lane + 6);
    else return pqx_ring_lane_meta(Q / 2, lane, last);
}

struct PqxShortWords { uint32_t u[2]; };
template<int Q> using PqxLaneWords = std::conditional_t<pqx_new_rate<Q>, PqxShortWords, PqxRingWords<Q / 2>>;

template<int Q>
PQX_RING_FN void pqx_load_k4(const uint32_t* tile, uint32_t m, uint32_t m3, PqxLaneWords<Q>& r)
{
    if constexpr (pqx_new_rate<Q>) r = {{tile[m & 63u], tile[(m >> 6) & 63u]}};
    else pqx_ring_load<Q / 2>(tile, m, m3, r);
}

template<int Q, int... J>
PQX_RING_FN void pqx_short_windows(uint32_t v, uint32_t (&w)[8], std::integer_sequence<int, J...>)
{
    static_assert(2 * Q - pqx_k4_end(Q, 1) <= 16);
    ((w[J] = pqx_emission((v >> (2 * Q - pqx_k4_end(Q, J + 1))) & 65535u, pqx_k4_width(Q, J))), ...);
}

template<int Q>
PQX_RING_FN void pqx_words_k4(const PqxLaneWords<Q>& r, uint32_t m, uint32_t (&w)[8], uint32_t m3)
{
    if constexpr (pqx_new_rate<Q>)
        pqx_short_windows<Q>(pqx_ring_fshr(r.u[1], r.u[0], (m >> 12) & 31u), w, std::make_integer_sequence<int, 8>{});
    else pqx_ring_extract8_words<Q / 2>(r, m, w, m3);
}

template<int Q>
PQX_RING_FN void pqx_lane_k4(const uint32_t* tile, int lane, uint32_t (&w)[8])
{
    const uint32_t m = pqx_lane_meta_k4<Q>(lane), m3 = Q >= 28 ? pqx_lane_meta_k4<Q>(lane, 3) : 0;
    PqxLaneWords<Q> r;
    pqx_load_k4<Q>(tile, m, m3, r);
    pqx_words_k4<Q>(r, m, w, m3);
}

PQX_RING_FN void pqx_pair_k4(const uint32_t* tile, uint32_t m, uint32_t& a, uint32_t& b)
{
    pqx_pair_words_k4(tile[m & 63u], tile[(m >> 6) & 63u], m, a, b);
}

// In the shared tile loop, compute the pair at use to keep four descriptors
// out of the register file. The first pair uses ceil(q/2) bits in every group.
PQX_RING_FN void pqx_lane_pair_k4(const uint32_t* t, int q, int lane, int i, uint32_t& a, uint32_t& b)
{
    const uint32_t e = 2 * lane * q + (i >> 1) * q + ((i & 1) ? q : (q + 1) >> 1);
    const uint32_t gap = (q == 2 ? 0 : (q + 2) / 4) - ((q & 3) == 3 && (i & 1));
    const uint32_t hi = (e - 1) >> 5, lo = hi ? hi - 1 : 2 * q - 1;
    const uint32_t v = pqx_ring_fshr(t[hi], t[lo], (-e) & 31);
    a = (v >> gap) & 65535u;
    b = pqx_emission(v & 65535u, gap);
}

// Align the 16 preceding bits and the next 8*Q bits to the top of v[0].
// Only c=0 wraps. The last partial word never reads the next tile.
template<int Q> constexpr int pqx_span_size = pqx_new_rate<Q> ? (16 + 8 * Q + 31) / 32 : pqx_span_len<Q / 2>();

template<int Q>
PQX_RING_FN void pqx_short_span(const uint32_t* tile, int c, uint32_t (&v)[pqx_span_size<Q>])
{
    const int start = 8 * c * Q - 16, first = ((start + 32) >> 5) - 1;
    const int last = (8 * (c + 1) * Q - 1) >> 5;
    const uint32_t x = tile[first < 0 ? 2 * Q - 1 : first];
    const uint32_t y = first < last ? tile[first + 1] : 0;
    const uint32_t z = first + 1 < last ? tile[first + 2] : 0;
    const int shift = (-start) & 31;
    v[0] = shift ? pqx_ring_fshr(y, x, shift) : x;
    if constexpr (pqx_span_size<Q> >= 2) v[1] = shift ? pqx_ring_fshr(z, y, shift) : y;
    if constexpr (pqx_span_size<Q> == 3) v[2] = z << (start & 31);
}

template<int Q, int P>
PQX_RING_FN uint32_t pqx_short_win(const uint32_t (&v)[pqx_span_size<Q>])
{
    constexpr int end = 16 + pqx_k4_end(Q, P + 1), i = (end - 1) >> 5, shift = (-end) & 31;
    static_assert(i < pqx_span_size<Q> && (i > 0 || shift <= 16));
    const uint32_t w = shift <= 16 ? (v[i] >> shift) : pqx_ring_fshr(v[i], v[i - 1], shift);
    return pqx_emission(w & 65535u, pqx_k4_width(Q, P));
}

template<int Q, int I, int... J>
PQX_RING_FN void pqx_span_k4(const uint32_t (&v)[pqx_span_size<Q>], uint32_t (&w)[8], std::integer_sequence<int, J...>)
{
    if constexpr (pqx_new_rate<Q>) ((w[J] = pqx_short_win<Q, 8 * I + J>(v)), ...);
    else pqx_span_extract8<Q / 2, I>(v, w);
}
