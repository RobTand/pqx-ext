#pragma once

// SPDX-License-Identifier: MIT
// Torch-free host rules of the ATGQ plans (csrc/atgq/atgq_host.cu): rates, shapes, the route threshold, the split-K
// choice and the one checked workspace and launch layout that both workspace_bytes() and run_into() use. Every size is
// computed in int64 and checked before any narrowing; a call that does not fit is refused before its first launch.

#include <cstddef>
#include <cstdint>
#include <limits>
#include "pqx_gemv_bf16_epilogue.cuh"   // PqxEpiSpan, pqx_epi_span, pqx_epi_check_spans

constexpr int64_t kAtgq1AbiVersion = 1;
constexpr int kAtgqMaxLeaves = 4;
constexpr int kAtgqMGemv = 8;                       // rows served by the F32 GEMV (r1, r2, r4, r8); more rows use H16 MMA
constexpr int kAtgqGroupCols = 64;                  // output columns of one GEMV or MMA block (4 tiles)
constexpr int kAtgqMaxSplit = 64;                   // split-K slices of one call
constexpr int kAtgqSliceTilesGemv = 32;             // k tiles per GEMV slice at least (4 per warp; measured, see below)
constexpr int kAtgqSliceTilesGemvSat = 256;         // the same on a saturated grid (2 or more blocks per SM; 32 per warp)
constexpr int kAtgqSliceTilesMma = 8;               // k tiles per MMA slice at least (two k steps of 64)
constexpr int64_t kAtgqWorkAlign = 256;
constexpr int64_t kAtgqI32Max = std::numeric_limits<int32_t>::max();
// Blocks of one 1-D launch: grid x block threads stay below 2^32 (the HIP limit; CUDA allows more); grid-stride kernels
// cover the rest of their range
constexpr int64_t kAtgqGrid1D = (int64_t(1) << 24) - 1;
static inline int64_t atgq_grid1d(int64_t blocks) { return blocks < kAtgqGrid1D ? blocks : kAtgqGrid1D; }
constexpr int64_t kAtgqGridY = 65535;               // CUDA and HIP grid.y and grid.z limit
enum AtgqOutFmt : int { kAtgqOutF16 = 0, kAtgqOutBF16 = 1, kAtgqOutF32 = 2 };
enum AtgqTarget : int { kAtgqTargetNone = 0, kAtgqTargetSm121a = 1, kAtgqTargetGfx1201 = 2 };

// k2 = 2 * bits: 4..14 and 16 (2 to 8 bits; 7.5 is not a rate)
static inline bool atgq_valid_k2(int64_t k2) { return k2 >= 4 && k2 <= 16 && k2 != 15; }

static inline int64_t atgq_align(int64_t b) { return (b + kAtgqWorkAlign - 1) / kAtgqWorkAlign * kAtgqWorkAlign; }
static inline int64_t atgq_cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Row element offset inside the MMA FP16 operand buffer [num_su, M, K]: widen before multiplying so r * K cannot wrap
// signed int32 (e.g. M = 9, K = 268,435,456, r = 8 -> 2^31 halves).
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
static inline
#endif
int64_t atgq_a16_row_offset(int r, int k)
{
    return static_cast<int64_t>(r) * k;
}

struct AtgqShape
{
    int64_t K = 0, n[kAtgqMaxLeaves] = {}, k2[kAtgqMaxLeaves] = {};
    int num_leaves = 0, num_su = 1;
};

// One plan's shapes: 1..4 leaves, K and every N positive multiples of 16, valid rates; words, columns, groups in int32
static inline const char* atgq_check_shape(const AtgqShape& s)
{
    if (s.num_leaves < 1 || s.num_leaves > kAtgqMaxLeaves) return "give 1 to 4 leaves";
    if (s.K <= 0 || s.K % 16 != 0 || s.K > kAtgqI32Max - 15) return "K must be a positive multiple of 16 that fits int32";
    if (s.num_su < 1 || s.num_su > s.num_leaves) return "num_su must be in [1, num_leaves]";
    int64_t total = 0;
    for (int i = 0; i < s.num_leaves; ++i)
    {
        if (!atgq_valid_k2(s.k2[i])) return "k2 must be in 4..14 or 16 (2 to 8 bits; 7.5 is not a rate)";
        if (s.n[i] <= 0 || s.n[i] % 16 != 0 || s.n[i] > kAtgqI32Max - 15) return "every N must be a positive multiple of 16";
        if (s.K / 16 > kAtgqI32Max / (s.n[i] / 16) / (4 * s.k2[i])) return "a trellis word count must fit int32";
        total += s.n[i];
    }
    if (total > kAtgqI32Max - kAtgqGroupCols) return "the sum of N must fit int32";
    int64_t groups = 0;
    for (int i = 0; i < s.num_leaves; ++i) groups += (s.n[i] + kAtgqGroupCols - 1) / kAtgqGroupCols;
    return groups > kAtgqGrid1D ? "the 64-column groups of N exceed one launch" : nullptr;
}

static inline int64_t atgq_groups(const AtgqShape& s)
{
    int64_t g = 0;
    for (int i = 0; i < s.num_leaves; ++i) g += atgq_cdiv(s.n[i], kAtgqGroupCols);
    return g;
}

static inline int64_t atgq_total_n(const AtgqShape& s)
{
    int64_t t = 0;
    for (int i = 0; i < s.num_leaves; ++i) t += s.n[i];
    return t;
}

// Concurrent blocks of each route on the device: SMs (CUs) times the occupancy of the kernel, queried by the plan
struct AtgqSlots
{
    int64_t gemv[4] = {1, 1, 1, 1};                 // r1, r2, r4, r8
    int64_t mma[3] = {1, 1, 1};                     // BM 16, 64, 128
    int64_t sms = 1;                                // SMs (CUs) of the device
};

static inline AtgqSlots atgq_slots_uniform(int64_t sms, int64_t per_sm)
{
    AtgqSlots s;
    for (int64_t& v : s.gemv) v = sms * per_sm;
    for (int64_t& v : s.mma) v = sms * per_sm;
    s.sms = sms;
    return s;
}

// Split-K slices of a pass of `blocks` blocks over `slots` concurrent blocks. None at two or more waves, nor (sms > 0,
// the MMA route) at two or more blocks per SM: a saturated MMA grid ran slower split (152 groups on 64 CUs, 0.69 to
// 0.79x, A/B f9bF1DdXScX), while a GEMV grid of 128 groups over 1,792 k tiles ran 1.19x faster split (70B down, M = 1,
// b17 against b23 receipts); its short slices are bounded by slice_tiles instead. Below, the
// count with the fewest waves per unit of work, ceil(blocks * ks / slots) / ks (the smallest of equal ones), so an
// underfilled grid fills the device and a wave tail is not left a quarter full. Each slice keeps at least `slice_tiles`
// k tiles; at most kAtgqMaxSplit slices. No byte floor (an underfilled narrow projection splits). GEMV slices of 8 to 13
// k tiles ran 5 to 30 % slower than 1 or 2 slices on gfx1201, slices of 43 or more 8 to 32 % faster (A/B f9bF1DdXScX):
// a GEMV slice keeps 32 k tiles.
static inline int atgq_choose_split(int64_t blocks, int64_t tiles_k, int64_t slots, int64_t slice_tiles, int64_t sms)
{
    if (blocks <= 0 || slots <= 0 || blocks >= 2 * slots || (sms > 0 && blocks >= 2 * sms)) return 1;
    int64_t cap = tiles_k / slice_tiles;
    cap = cap < kAtgqMaxSplit ? cap : kAtgqMaxSplit;
    int64_t best = 1, best_w = atgq_cdiv(blocks, slots);
    for (int64_t ks = 2; ks <= cap; ++ks)
    {
        const int64_t w = atgq_cdiv(blocks * ks, slots);
        if (w * best < best_w * ks) { best = ks; best_w = w; }       // strictly fewer waves per unit of work
    }
    return static_cast<int>(best);
}

// The route, grid and workspace of one call with M rows. Workspace: [row exponents | FP32 partials], 256 B parts.
struct AtgqLayout
{
    int rows = 0;                   // GEMV rows per block (1, 2, 4, 8), or 0 for the MMA route
    int bm = 0;                     // MMA rows per block (16, 64, 128)
    int ksplit = 1;
    int64_t row_blocks = 0, row_exp = 0, a16 = 0, partials = 0, total = 0;   // byte offsets and the total
};

static inline const char* atgq_layout(const AtgqShape& s, int64_t M, const AtgqSlots& slots, AtgqLayout& l)
{
    l = AtgqLayout{};
    if (M < 0 || M > kAtgqI32Max) return "M must be in [0, 2^31)";
    if (M == 0) return nullptr;
    const int64_t groups = atgq_groups(s), n_total = atgq_total_n(s), tiles_k = s.K / 16;
    if (M <= kAtgqMGemv)
    {
        l.rows = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8;
        l.row_blocks = 1;
        // a saturated grid splits only a deep K: 2560x9728 (152 groups on 64 CUs) ran 0.87 to 0.89x with 32-tile slices,
        // 28672x8192 (128 groups) 1.08 to 1.12x with 597-tile slices (A/B f9bm4dD4q4T)
        l.ksplit = atgq_choose_split(groups, tiles_k, slots.gemv[l.rows == 1 ? 0 : l.rows == 2 ? 1 : l.rows == 4 ? 2 : 3],
                                     groups >= 2 * slots.sms ? kAtgqSliceTilesGemvSat : kAtgqSliceTilesGemv, 0);
    }
    else
    {
        if (s.num_su * M > kAtgqI32Max) return "num_su * M must fit int32 (row exponent blocks)";
        l.bm = M <= 16 ? 16 : M <= 256 ? 64 : 128;
        l.row_blocks = atgq_cdiv(M, l.bm);
        if (groups > kAtgqI32Max / l.row_blocks) return "the MMA grid does not fit int32 blocks";
        l.ksplit = atgq_choose_split(groups * l.row_blocks, tiles_k, slots.mma[l.bm == 16 ? 0 : l.bm == 64 ? 1 : 2],
                                     kAtgqSliceTilesMma, slots.sms);
        l.row_exp = 0;
        l.total = atgq_align(s.num_su * M * 4);                     // int32 exponent of each (distinct su, row)
        if (M > std::numeric_limits<int64_t>::max() / 4 / s.num_su / s.K) return "the FP16 operands do not fit int64 bytes";
        l.a16 = l.total;
        l.total += atgq_align(s.num_su * M * s.K * 2);              // FP16 operands of each (distinct su, row)
    }
    if (l.ksplit > 1)
    {
        if (M * n_total > std::numeric_limits<int64_t>::max() / 4 / l.ksplit) return "the split-K partials do not fit int64";
        l.partials = l.total;
        l.total += atgq_align(static_cast<int64_t>(l.ksplit) * M * n_total * 4);
    }
    if (M * n_total > kAtgqI32Max * static_cast<int64_t>(256)) return "M * N is too large for the reduce launch";
    return nullptr;
}

// Worst case over every M <= rows (monotone in rows): every M up to the point where no larger M splits, then M = rows
static inline int64_t atgq_workspace_bytes(const AtgqShape& s, int64_t rows, const AtgqSlots& slots, const char** why)
{
    int64_t best = 0;
    AtgqLayout l;
    *why = nullptr;
    const int64_t most = slots.mma[2] > slots.mma[1] ? slots.mma[2] : slots.mma[1];
    const int64_t stop = 256 + 128 * (atgq_cdiv(2 * most, atgq_groups(s)) + 1);   // beyond: BM 128, ksplit 1, grows with M
    for (int64_t M = 1; M <= rows && M <= stop; ++M)
    {
        if ((*why = atgq_layout(s, M, slots, l)) != nullptr) return -1;
        best = l.total > best ? l.total : best;
    }
    if (rows > stop)
    {
        if ((*why = atgq_layout(s, rows, slots, l)) != nullptr) return -1;
        best = l.total > best ? l.total : best;
    }
    return best;
}
