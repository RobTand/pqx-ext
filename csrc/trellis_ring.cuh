#pragma once

// SPDX-License-Identifier: MIT
// The trellis ring of a 16 x 16 tile (mul1, rtq1, utq1): window t of 16 bits ends at bit ((t + 1) * k2) >> 1 of a
// circular MSB-first stream of 4 * k2 uint32 words. Lane L holds positions 8L .. 8L + 7 in the m16n8k16 B-fragment order.
// Adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp) quant/exl3_dq.cuh, for k2 = 3..14 and 16. Class A
// (k2 <= 13): 8 windows from 3 words. Class B (k2 14, 16): two halves of 4. Host code with -DPQX_COMPAT_HOST_TEST.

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

// idx0 | idx1 << 6 | idx2 << 12 | shift << 18: the three words before ring bit `end` (1 .. 128 k2) and the shift
PQX_RING_FN uint32_t pqx_ring_meta_at(int k2, int end)
{
    const int words = 4 * k2, e = end + 128 * k2;              // plus one ring for the wrap
    const uint32_t idx2 = static_cast<uint32_t>(((e - 1) >> 5) - words);
    const uint32_t idx1 = idx2 ? idx2 - 1u : static_cast<uint32_t>(words - 1);
    const uint32_t idx0 = idx1 ? idx1 - 1u : static_cast<uint32_t>(words - 1);
    return idx0 | (idx1 << 6) | (idx2 << 12) | (static_cast<uint32_t>((-e) & 31) << 18);
}

// Lane constant of lane L: the words before the end of window `last` (7; and 3 for the first half of class B)
PQX_RING_FN uint32_t pqx_ring_lane_meta(int k2, int lane, int last = 7) { return pqx_ring_meta_at(k2, ((8 * lane + last + 1) * k2) >> 1); }

// Window J ends O = E(LAST) - E(J) bits before window LAST; the window lies in the 64 bits that end at window LAST
template <int K2, int J, int LAST>
PQX_RING_FN uint32_t pqx_ring_win(uint32_t lo, uint32_t mid)
{
    constexpr int O = (((LAST + 1) * K2) >> 1) - (((J + 1) * K2) >> 1);
    static_assert(O >= 0 && O + 16 <= 64, "window inside the 64 bits that end at window LAST");
    if constexpr (O + 16 <= 32) return (lo >> O) & 0xFFFFu;
    else if constexpr (O >= 32) return (mid >> (O - 32)) & 0xFFFFu;
    else return pqx_ring_fshr(lo, mid, O) & 0xFFFFu;
}

template <int K2, int LAST, int FIRST, int... J>
PQX_RING_FN void pqx_ring_wins(uint32_t lo, uint32_t mid, uint32_t (&w)[8], std::integer_sequence<int, J...>)
{
    ((w[FIRST + J] = pqx_ring_win<K2, FIRST + J, LAST>(lo, mid)), ...);
}

// Windows FIRST .. LAST of a lane from the three words u0, u1, u2 that meta names (the lane constant of window LAST)
template <int K2, int FIRST, int LAST>
PQX_RING_FN void pqx_ring_extract_words(uint32_t u0, uint32_t u1, uint32_t u2, uint32_t meta, uint32_t (&w)[8])
{
    const uint32_t sh = meta >> 18;
    const uint32_t lo = pqx_ring_fshr(u2, u1, sh);             // the 32 ring bits that end at window LAST
    const uint32_t mid = pqx_ring_fshr(u1, u0, sh);            // the 32 bits before them
    pqx_ring_wins<K2, LAST, FIRST>(lo, mid, w, std::make_integer_sequence<int, LAST - FIRST + 1>{});
}

template <int K2, int FIRST, int LAST>
PQX_RING_FN void pqx_ring_extract(const uint32_t* tile, uint32_t meta, uint32_t (&w)[8])
{
    pqx_ring_extract_words<K2, FIRST, LAST>(tile[meta & 63u], tile[(meta >> 6) & 63u], tile[(meta >> 12) & 63u], meta, w);
}

// The ring words of a lane, read once into registers: meta's three, then meta3's (k2 >= 14)
template <int K2>
struct PqxRingWords
{
    uint32_t u[K2 >= 14 ? 6 : 3];
};

template <int K2>
PQX_RING_FN void pqx_ring_load(const uint32_t* tile, uint32_t meta, uint32_t meta3, PqxRingWords<K2>& r)
{
    r.u[0] = tile[meta & 63u]; r.u[1] = tile[(meta >> 6) & 63u]; r.u[2] = tile[(meta >> 12) & 63u];
    if constexpr (K2 >= 14)
    {
        r.u[3] = tile[meta3 & 63u]; r.u[4] = tile[(meta3 >> 6) & 63u]; r.u[5] = tile[(meta3 >> 12) & 63u];
    }
}

// The 8 windows of a lane: class A from meta alone, class B also from meta3 (pqx_ring_lane_meta(k2, lane, 3))
template <int K2>
PQX_RING_FN void pqx_ring_extract8_words(const PqxRingWords<K2>& r, uint32_t meta, uint32_t (&w)[8], uint32_t meta3 = 0)
{
    static_assert(K2 >= 2 && K2 <= 16 && K2 != 15, "k2 2..14 or 16");
    if constexpr (K2 <= 13)
        pqx_ring_extract_words<K2, 0, 7>(r.u[0], r.u[1], r.u[2], meta, w);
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

// The span of lane c of the dense GEMV: positions 32 c .. 32 c + 31 of a tile (mma lanes 4 c .. 4 c + 3, the windows of
// utq_gemv_tile in its order). Their bits are W consecutive ring words: u[0] the word before u[1] (circular: the last
// word for c = 0), u[1] word (c k2) >> 1. Even k2: window j ends at bit 32 + E(j) of u, E(j) = ((j + 1) k2) >> 1, an offset
// fixed per rate. Odd k2: a lane with c odd starts 16 bits into u[1]; v[m] = fshr(u[m + 1], u[m], 16 - 16 (c & 1)) aligns
// both phases, and window j ends at bit 16 + E(j) of v. One load of each word replaces 3 per mma lane (6 for class B).
template <int K2> constexpr int pqx_span_words() { return K2 % 2 == 0 ? K2 / 2 + 1 : (K2 + 3) / 2; }
template <int K2> constexpr int pqx_span_len() { return K2 % 2 == 0 ? pqx_span_words<K2>() : pqx_span_words<K2>() - 1; }

PQX_RING_FN int pqx_span_first(int k2, int c) { return (c * k2) >> 1; }
PQX_RING_FN int pqx_span_wrap(int k2, int c) { return c ? ((c * k2) >> 1) - 1 : 4 * k2 - 1; }

template <int K2, int... M>
PQX_RING_FN void pqx_span_align_seq(const uint32_t (&u)[pqx_span_words<K2>()], uint32_t sh16, uint32_t (&v)[pqx_span_len<K2>()],
                                    std::integer_sequence<int, M...>)
{
    if constexpr (K2 % 2 == 0) ((v[M] = u[M]), ...);
    else ((v[M] = pqx_ring_fshr(u[M + 1], u[M], sh16)), ...);
}

// The stream v of the windows from the words u: u itself (even k2), or u aligned by sh16 = 16 - 16 (c & 1) (odd k2)
template <int K2>
PQX_RING_FN void pqx_span_align(const uint32_t (&u)[pqx_span_words<K2>()], uint32_t sh16, uint32_t (&v)[pqx_span_len<K2>()])
{
    pqx_span_align_seq<K2>(u, sh16, v, std::make_integer_sequence<int, pqx_span_len<K2>()>{});
}

// Window J of the span: the 16 bits of v that end at bit e (MSB first)
template <int K2, int J>
PQX_RING_FN uint32_t pqx_span_win(const uint32_t (&v)[pqx_span_len<K2>()])
{
    constexpr int e = (K2 % 2 == 0 ? 32 : 16) + (((J + 1) * K2) >> 1), m = (e - 1) >> 5, sh = (-e) & 31;
    static_assert(m < pqx_span_len<K2>() && (sh <= 16 || m >= 1), "window inside the span");
    if constexpr (sh <= 16) return (v[m] >> sh) & 0xFFFFu;
    else return pqx_ring_fshr(v[m], v[m - 1], sh) & 0xFFFFu;
}

template <int K2, int I, int... J>
PQX_RING_FN void pqx_span_wins(const uint32_t (&v)[pqx_span_len<K2>()], uint32_t (&w)[8], std::integer_sequence<int, J...>)
{
    ((w[J] = pqx_span_win<K2, 8 * I + J>(v)), ...);
}

// Windows 8 I .. 8 I + 7 of the span (mma lane 4 c + I): the w of pqx_ring_extract8 for that lane
template <int K2, int I>
PQX_RING_FN void pqx_span_extract8(const uint32_t (&v)[pqx_span_len<K2>()], uint32_t (&w)[8])
{
    pqx_span_wins<K2, I>(v, w, std::make_integer_sequence<int, 8>{});
}

// Pair constant of windows p and p + 1 for an even p (the gfx12 WMMA B fragment and the column route): idx_lo |
// idx_hi << 6 | shift << 12 of the 2 words before the end of window p + 1
PQX_RING_FN uint32_t pqx_ring_pair_meta(int k2, int p)
{
    const int words = 4 * k2, e = (((p + 2) * k2) >> 1) + 128 * k2;
    const uint32_t hi = static_cast<uint32_t>(((e - 1) >> 5) - words);
    const uint32_t lo = hi ? hi - 1u : static_cast<uint32_t>(words - 1);
    return lo | (hi << 6) | (static_cast<uint32_t>((-e) & 31) << 12);
}

// Windows p (wa) and p + 1 (wb) from the two words meta names, lo = tile[meta & 63] and hi = tile[(meta >> 6) & 63]:
// window p ends ceil(k2 / 2) bits before window p + 1 (16 + 8 bits at most)
template <int K2>
PQX_RING_FN void pqx_ring_pair_words(uint32_t lo, uint32_t hi, uint32_t meta, uint32_t& wa, uint32_t& wb)
{
    const uint32_t v = pqx_ring_fshr(hi, lo, meta >> 12);
    wb = v & 0xFFFFu;
    wa = (v >> ((K2 + 1) >> 1)) & 0xFFFFu;
}

template <int K2>
PQX_RING_FN void pqx_ring_pair(const uint32_t* tile, uint32_t meta, uint32_t& wa, uint32_t& wb)
{
    pqx_ring_pair_words<K2>(tile[meta & 63u], tile[(meta >> 6) & 63u], meta, wa, wb);
}
