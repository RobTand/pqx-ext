#pragma once

// SPDX-License-Identifier: MIT
// Torch-free host rules of the ATGQ plans (csrc/atgq/atgq_host.cu): rates, shapes, the route threshold, the split-K
// choice and the workspace layout. Each check returns null when the call is valid, else the reason.

#include <cstddef>
#include <cstdint>
#include <limits>
#include "pqx_gemv_bf16_epilogue.cuh"   // PqxEpiSpan, pqx_epi_check_spans, pqx_epi_choose_ksplit

constexpr int64_t kAtgq1AbiVersion = 1;
constexpr int kAtgqMaxLeaves = 4;
constexpr int kAtgqMGemv = 4;                       // rows served by the F32 GEMV; more rows use the H16 MMA
constexpr int kAtgqGroupCols = 64;                  // output columns of one GEMV block (4 tiles)
constexpr int64_t kAtgqWorkAlign = 256;
constexpr int64_t kAtgqI32Max = std::numeric_limits<int32_t>::max();
enum AtgqOutFmt : int { kAtgqOutF16 = 0, kAtgqOutBF16 = 1, kAtgqOutF32 = 2 };
enum AtgqTarget : int { kAtgqTargetNone = 0, kAtgqTargetSm121a = 1, kAtgqTargetGfx1201 = 2 };

// k2 = 2 * bits: 4..14 and 16 (2 to 8 bits; 7.5 is not a rate)
static inline bool atgq_valid_k2(int64_t k2) { return k2 >= 4 && k2 <= 16 && k2 != 15; }

static inline int64_t atgq_align(int64_t b) { return (b + kAtgqWorkAlign - 1) / kAtgqWorkAlign * kAtgqWorkAlign; }

struct AtgqShape
{
    int64_t K = 0, n[kAtgqMaxLeaves] = {}, k2[kAtgqMaxLeaves] = {};
    int num_leaves = 0, num_su = 1;
};

// One plan's shapes: 1..4 leaves, K and every N positive multiples of 16, valid rates, all in int32
static inline const char* atgq_check_shape(const AtgqShape& s)
{
    if (s.num_leaves < 1 || s.num_leaves > kAtgqMaxLeaves) return "give 1 to 4 leaves";
    if (s.K <= 0 || s.K % 16 != 0 || s.K > kAtgqI32Max) return "K must be a positive multiple of 16 that fits int32";
    if (s.num_su < 1 || s.num_su > s.num_leaves) return "num_su must be in [1, num_leaves]";
    int64_t total = 0;
    for (int i = 0; i < s.num_leaves; ++i)
    {
        if (!atgq_valid_k2(s.k2[i])) return "k2 must be in 4..14 or 16 (2 to 8 bits; 7.5 is not a rate)";
        if (s.n[i] <= 0 || s.n[i] % 16 != 0) return "every N must be a positive multiple of 16";
        if (s.K / 16 * (s.n[i] / 16) * 4 * s.k2[i] > kAtgqI32Max) return "a trellis word count must fit int32";
        total += s.n[i];
    }
    return total > kAtgqI32Max ? "the sum of N must fit int32" : nullptr;
}

static inline int64_t atgq_groups(const AtgqShape& s)
{
    int64_t g = 0;
    for (int i = 0; i < s.num_leaves; ++i) g += (s.n[i] + kAtgqGroupCols - 1) / kAtgqGroupCols;
    return g;
}

static inline int64_t atgq_total_n(const AtgqShape& s)
{
    int64_t t = 0;
    for (int i = 0; i < s.num_leaves; ++i) t += s.n[i];
    return t;
}

// The split-K factor of the GEMV for M rows (1 .. kAtgqMGemv): the rule of the stacked BF16 GEMV with 64-column groups
static inline int atgq_gemv_ksplit(const AtgqShape& s, int64_t M, int64_t num_sms)
{
    int64_t bytes = 0;
    for (int i = 0; i < s.num_leaves; ++i) bytes += s.K / 16 * (s.n[i] / 16) * 16 * s.k2[i];
    const char* why = nullptr;
    const int ks = pqx_epi_choose_ksplit(atgq_groups(s), s.K, M, bytes, num_sms, 0, &why);
    return ks < 1 ? 1 : ks;
}

// Workspace parts of one call with M rows: split-K partials (GEMV) or the row exponents (MMA), byte offsets
struct AtgqWork { int64_t partials = 0, row_exp = 0, total = 0; int ksplit = 1; };

static inline AtgqWork atgq_work(const AtgqShape& s, int64_t M, int64_t num_sms)
{
    AtgqWork w;
    if (M <= 0) return w;
    if (M <= kAtgqMGemv)
    {
        w.ksplit = atgq_gemv_ksplit(s, M, num_sms);
        w.total = w.ksplit > 1 ? atgq_align(w.ksplit * M * atgq_total_n(s) * 4) : 0;
        return w;
    }
    w.total = atgq_align(s.num_su * M * 4);         // int32 exponent of each (distinct su, row)
    return w;
}

// Worst case over every M <= rows: monotone in rows
static inline int64_t atgq_workspace_bytes(const AtgqShape& s, int64_t rows, int64_t num_sms)
{
    int64_t best = 0;
    for (int64_t M = 1; M <= rows && M <= kAtgqMGemv; ++M)
    {
        const int64_t b = atgq_work(s, M, num_sms).total;
        best = b > best ? b : best;
    }
    const int64_t mma = rows > kAtgqMGemv ? atgq_work(s, rows, num_sms).total : 0;
    return mma > best ? mma : best;
}
