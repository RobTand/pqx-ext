#pragma once

// SPDX-License-Identifier: MIT
// Torch-free host rules of the UTQ plans (csrc/utq/utq_host.cu): rates, shapes, the route of a row count, the split-K
// choice and the one checked workspace and launch layout that both workspace_bytes() and run_into() use. Every size is
// computed in int64 and checked before any narrowing; a call that does not fit is refused before its first launch.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>

struct PqxEpiSpan { uintptr_t lo, hi; uintptr_t align; const char* name; };

static inline PqxEpiSpan pqx_epi_span(const void* p, int64_t bytes, uintptr_t align, const char* name)
{
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    return { a, a + static_cast<uintptr_t>(bytes < 0 ? 0 : bytes), align, name };
}

// Every span with bytes is non-null, aligned and does not wrap; no written span meets another written or read span
static inline const char* pqx_epi_check_spans(const PqxEpiSpan* w, int nw, const PqxEpiSpan* r, int nr)
{
    const auto ok = [] (const PqxEpiSpan& s) { return s.hi == s.lo || (s.lo != 0 && s.lo % s.align == 0 && s.hi > s.lo); };
    const auto meet = [] (const PqxEpiSpan& a, const PqxEpiSpan& b) { return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi; };
    for (int i = 0; i < nw; ++i)
        if (!ok(w[i])) return w[i].name;
    for (int i = 0; i < nr; ++i)
        if (!ok(r[i])) return r[i].name;
    for (int i = 0; i < nw; ++i)
    {
        for (int j = i + 1; j < nw; ++j)
            if (meet(w[i], w[j])) return "written buffers overlap";
        for (int k = 0; k < nr; ++k)
            if (meet(w[i], r[k])) return "a written buffer overlaps an input";
    }
    return nullptr;
}

constexpr int64_t kUtq1AbiVersion = 1;
constexpr int kUtqMaxLeaves = 4;
constexpr int kUtqMGemv = 8;                       // rows served by the F32 GEMV (r1, r2, r4, r8); more rows use H16 MMA
constexpr int kUtqMSmall = 16;                     // rows up to this: utq_mma_small; more rows: the fused tiles
constexpr int kUtqMBlas = 256;                     // rows <= 256 always stay A16 (low-bit activation modes engage above this)
constexpr int64_t kUtqMDense = 256;                // rows up to this never decode W_f16 once
constexpr int64_t kUtqDenseMaxK = 262144;          // synthetic huge-K guard of the dequant-once and low-bit routes
constexpr int64_t kUtqDenseWCapBytes = 48LL << 20; // 48 MiB cap on decoded W_f16 [N_strip, K]
constexpr int64_t kUtqBlasCCapBytes = 40LL << 20;  // 40 MiB cap on C_f32 [M_strip, N_strip] (keeps C_f32 L3-hot on gfx1201: gate/up M=1024, q M=2048)
constexpr int64_t kUtqBlasMinMStrip = 256;         // keep BLAS M-strips large enough for WMMA wave occupancy
constexpr int64_t kUtqBlasWsBytes = 32LL << 20;    // 32 MiB caller-owned BLAS scratch slice inside work
constexpr int kUtqGroupCols = 64;                  // output columns of one GEMV or utq_mma_small block (4 tiles)
constexpr int kUtqTileBN = 128;                    // output columns of one fused tile (8 tiles)
constexpr int kUtqMaxSplit = 64;                   // split-K slices of one call
constexpr int kUtqSliceTilesGemv = 32;             // k tiles per GEMV slice at least (4 per warp; measured, see below)
constexpr int kUtqSliceTilesSat = 256;            // k tiles per slice on a saturated grid, both routes (2 or more blocks per SM)
constexpr int kUtqSliceTilesMma = 8;               // k tiles per MMA slice at least (two k steps of 64)
constexpr int kUtqSliceTilesDeep = 512;            // k tiles per slice of a fused tile grid that already fills its waves
constexpr int64_t kUtqWorkAlign = 256;
constexpr int64_t kUtqI32Max = std::numeric_limits<int32_t>::max();
// Blocks of one 1-D launch: grid x block threads stay below 2^32 (the HIP limit; CUDA allows more); grid-stride kernels
// cover the rest of their range
constexpr int64_t kUtqGrid1D = (int64_t(1) << 24) - 1;
static inline int64_t utq_grid1d(int64_t blocks) { return blocks < kUtqGrid1D ? blocks : kUtqGrid1D; }
constexpr int64_t kUtqGridY = 65535;               // CUDA and HIP grid.y and grid.z limit
enum UtqOutFmt : int { kUtqOutF16 = 0, kUtqOutBF16 = 1, kUtqOutF32 = 2 };
enum UtqTarget : int
{
    kUtqTargetNone = 0,
    kUtqTargetSm121a = 1,
    kUtqTargetGfx1201 = 2,
    kUtqTargetSm80 = 3,
    kUtqTargetSm86 = 4,
    kUtqTargetSm89 = 5,
    kUtqTargetSm90 = 6,
    kUtqTargetSm120 = 7,
    kUtqTargetGfx1151 = 8,
    kUtqTargetGfx1100 = 9,
};

static inline bool utq_csv_contains(const char* csv, const char* token)
{
    if (!csv || !token || !token[0]) return false;
    const size_t n = std::strlen(token);
    const char* p = csv;
    while (*p)
    {
        const char* q = p;
        while (*q && *q != ':' && *q != ',' && *q != ';') ++q;
        if (static_cast<size_t>(q - p) == n && std::memcmp(p, token, n) == 0) return true;
        p = *q ? q + 1 : q;
    }
    return false;
}

// Fail-closed CUDA target recognition: requires exact native cubin match (binary_version == major * 10 + minor)
// AND exact compiled cubin inventory membership (distinguishing e.g. sm_121a vs plain sm_121, and rejecting PTX-JIT
// fallback where the runtime reports binaryVersion == device CC without a compiled native cubin).
static inline const char* utq_cuda_target_name(int major, int minor, int binary_version, const char* compiled_cubins)
{
    if (major < 0 || minor < 0 || minor > 9) return "";
    const int cc = major * 10 + minor;
    if (binary_version != cc) return "";
    const char* name = "";
    switch (cc)
    {
        case 80:  name = "sm_80";   break;
        case 86:  name = "sm_86";   break;
        case 89:  name = "sm_89";   break;
        case 90:  name = "sm_90";   break;
        case 120: name = "sm_120";  break;
        case 121: name = "sm_121a"; break;
        default:  return "";
    }
    return utq_csv_contains(compiled_cubins, name) ? name : "";
}

static inline int utq_target_code(const char* t)
{
    if (!t) return kUtqTargetNone;
    if (std::strcmp(t, "sm_121a") == 0) return kUtqTargetSm121a;
    if (std::strcmp(t, "gfx1201") == 0) return kUtqTargetGfx1201;
    if (std::strcmp(t, "sm_80") == 0)   return kUtqTargetSm80;
    if (std::strcmp(t, "sm_86") == 0)   return kUtqTargetSm86;
    if (std::strcmp(t, "sm_89") == 0)   return kUtqTargetSm89;
    if (std::strcmp(t, "sm_90") == 0)   return kUtqTargetSm90;
    if (std::strcmp(t, "sm_120") == 0)  return kUtqTargetSm120;
    if (std::strcmp(t, "gfx1151") == 0) return kUtqTargetGfx1151;
    if (std::strcmp(t, "gfx1100") == 0) return kUtqTargetGfx1100;
    return kUtqTargetNone;
}

static inline bool utq_target_is_hip(int target)
{
    return target == kUtqTargetGfx1201 || target == kUtqTargetGfx1151 || target == kUtqTargetGfx1100;
}

// The fused mode H16 tiles: utq_tile_x scales x * su in the kernel (no a16), utq_tile_s, _m and _l read the a16 rows of
// utq_row_exp. bm: rows per block. Split-K: a wave is `wave` blocks per SM, and a split fills at most `waves` waves.
struct UtqTileSpec { int bm, wave, waves; };
constexpr int kUtqTiles = 4;
constexpr UtqTileSpec kUtqTilesSm121a[kUtqTiles] = {{32, 2, 1}, {32, 2, 1}, {128, 1, 1}, {256, 1, 1}};
constexpr UtqTileSpec kUtqTilesGfx1201[kUtqTiles] = {{32, 1, 5}, {64, 1, 5}, {128, 1, 5}, {256, 1, 3}};
static inline const UtqTileSpec* utq_tiles(int target) { return utq_target_is_hip(target) ? kUtqTilesGfx1201 : kUtqTilesSm121a; }

// The tile of M rows: the first bound >= M, else the 256-row tile. Measured per target on the four stacked Qwen3-4B shapes
// at M = 12 .. 8192: a larger tile decodes less often, a smaller one leaves fewer rows of the last tile empty
struct UtqTileBound { int m, tile; };
constexpr UtqTileBound kUtqBoundsSm121a[] = {{32, 0}, {64, 1}, {128, 2}, {192, 1}, {384, 2}, {512, 3}, {640, 2}, {768, 3}, {896, 2}};
constexpr UtqTileBound kUtqBoundsGfx1201[] = {{32, 0}, {64, 1}, {128, 2}, {256, 3}, {384, 2}};
static inline int utq_tile_of(int target, int64_t M)
{
    if (utq_target_is_hip(target)) { for (const UtqTileBound& b : kUtqBoundsGfx1201) if (M <= b.m) return b.tile; }
    else for (const UtqTileBound& b : kUtqBoundsSm121a) if (M <= b.m) return b.tile;
    return 3;
}

// The last row count of the fused tiles; more rows decode W_f16 once. CUDA: a tile decodes each weight M / 256 times
// and its blocks do not overlap their epilogues, so deep K stays on the tiles longer. HIP: hipBLASLt wins above 512
// (a WMMA kernel with the epilogue fused in won cold launches at 4,096 rows and lost sustained at the power cap).
static inline int64_t utq_tile_last_m(int target, int64_t K)
{
    if (K > kUtqDenseMaxK) return kUtqI32Max;
    if (utq_target_is_hip(target)) return 512;
    return K > kUtqMDense ? K : kUtqMDense;
}

// k2 = 2 * bits: 2..14 and 16 (1 to 8 bits; 7.5 is not a rate), the rates of UTQ and of the legacy codecs
static inline bool utq_valid_k2(int64_t k2) { return k2 >= 2 && k2 <= 16 && k2 != 15; }

// Row stride of a16 and W_f16 in elements: a stride of whole 4 KiB pages puts the rows of a tile on the same memory
// channels and cache sets (K = 4096: 9 to 13 % of the dense GEMM on both targets), so such rows get 256 B more
static inline int64_t utq_lda(int64_t K) { return K % 2048 ? K : K + 128; }

static inline int64_t utq_align(int64_t b) { return (b + kUtqWorkAlign - 1) / kUtqWorkAlign * kUtqWorkAlign; }
static inline int64_t utq_cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Row element offset inside the MMA FP16 operand buffer [num_su, M, K]: widen before multiplying so r * K cannot wrap
// signed int32 (e.g. M = 9, K = 268,435,456, r = 8 -> 2^31 halves).
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
static inline
#endif
int64_t utq_a16_row_offset(int r, int k)
{
    return static_cast<int64_t>(r) * k;
}

struct UtqShape
{
    int64_t K = 0, n[kUtqMaxLeaves] = {}, k2[kUtqMaxLeaves] = {};
    int num_leaves = 0, num_su = 1;
};

// One plan's shapes: 1..4 leaves, K and every N positive multiples of 16, valid rates; words, columns, groups in int32
static inline const char* utq_check_shape(const UtqShape& s)
{
    if (s.num_leaves < 1 || s.num_leaves > kUtqMaxLeaves) return "give 1 to 4 leaves";
    if (s.K <= 0 || s.K % 16 != 0 || s.K > kUtqI32Max - 15) return "K must be a positive multiple of 16 that fits int32";
    if (s.num_su < 1 || s.num_su > s.num_leaves) return "num_su must be in [1, num_leaves]";
    int64_t total = 0;
    for (int i = 0; i < s.num_leaves; ++i)
    {
        if (!utq_valid_k2(s.k2[i])) return "k2 must be in 2..14 or 16 (1 to 8 bits; 7.5 is not a rate)";
        if (s.n[i] <= 0 || s.n[i] % 16 != 0 || s.n[i] > kUtqI32Max - 15) return "every N must be a positive multiple of 16";
        if (s.K / 16 > kUtqI32Max / (s.n[i] / 16) / (4 * s.k2[i])) return "a trellis word count must fit int32";
        total += s.n[i];
    }
    if (total > kUtqI32Max - kUtqGroupCols) return "the sum of N must fit int32";
    int64_t groups = 0;
    for (int i = 0; i < s.num_leaves; ++i) groups += (s.n[i] + kUtqGroupCols - 1) / kUtqGroupCols;
    return groups > kUtqGrid1D ? "the 64-column groups of N exceed one launch" : nullptr;
}

static inline int64_t utq_groups(const UtqShape& s)
{
    int64_t g = 0;
    for (int i = 0; i < s.num_leaves; ++i) g += utq_cdiv(s.n[i], kUtqGroupCols);
    return g;
}

static inline int64_t utq_tile_cols(const UtqShape& s)       // 128-column tiles, each of one leaf
{
    int64_t g = 0;
    for (int i = 0; i < s.num_leaves; ++i) g += utq_cdiv(s.n[i], kUtqTileBN);
    return g;
}

static inline int64_t utq_total_n(const UtqShape& s)
{
    int64_t t = 0;
    for (int i = 0; i < s.num_leaves; ++i) t += s.n[i];
    return t;
}

// Concurrent blocks of each route on the device: SMs (CUs) times the occupancy of the kernel, queried by the plan
struct UtqSlots
{
    int64_t gemv[4] = {1, 1, 1, 1};                 // r1, r2, r4, r8
    int64_t small = 1;                              // utq_mma_small
    int64_t sms = 1;                                // SMs (CUs) of the device
    int target = kUtqTargetSm121a;
};

static inline UtqSlots utq_slots_uniform(int64_t sms, int64_t per_sm, int target = kUtqTargetSm121a)
{
    UtqSlots s;
    for (int64_t& v : s.gemv) v = sms * per_sm;
    s.small = sms * per_sm;
    s.sms = sms;
    s.target = target;
    return s;
}

// Per-target hardware-calibrated split-K cost model parameters (in units of one 8-warp K-tile iteration T / (8 * ks)):
//   n = B * ks; f = floor(n / S); x = n / S - f; waves = f + (x > 0 ? theta + (1 - theta) * x : 0)
//   J(ks) = waves * (T / (8 * ks) + beta) + (ks > 1 ? lambda + mu * ks : 0)
// Prevents pathological oversplitting when queried occupancy is high (e.g. 8 blk/WGP on gfx1201 or 68 SMs on sm_86).
struct UtqSplitModel
{
    double theta;
    double beta;
    double lambda;
    double mu;
    int occ_cap;
};

static inline UtqSplitModel utq_split_model(int target)
{
    if (utq_target_is_hip(target))
        return {0.60, 3.0, 4.0, 0.40, 8};   // RDNA WGPs (2 CUs/WGP): full 8 blk/WGP keeps down_proj at ks=2
    return {0.80, 2.5, 2.5, 0.25, 4};       // CUDA SMs: up to 4 blk/SM for lo_r1, 2-3 for multi-row
}

// Split-K slices of a pass of `blocks` blocks over `slots` concurrent blocks, minimizing the calibrated wave + reducer
// cost J(ks) over ks in [1, min(kUtqMaxSplit, tiles_k / slice_tiles)]. None at two or more full waves (blocks >= 2 * slots).
static inline int utq_choose_split(int64_t blocks, int64_t tiles_k, int64_t slots, int64_t slice_tiles,
                                   int target = kUtqTargetSm121a)
{
    if (blocks <= 0 || slots <= 0 || slice_tiles <= 0 || blocks >= 2 * slots) return 1;
    int64_t cap = tiles_k / slice_tiles;
    cap = cap < kUtqMaxSplit ? cap : kUtqMaxSplit;
    if (cap < 2) return 1;
    const UtqSplitModel m = utq_split_model(target);
    const double inv_s = 1.0 / static_cast<double>(slots);
    const double t8 = static_cast<double>(tiles_k) * 0.125;
    const auto cost = [&](int64_t ks) -> double
    {
        const int64_t n = blocks * ks;
        const int64_t f = n / slots;
        const int64_t rem = n - f * slots;
        const double x = static_cast<double>(rem) * inv_s;
        const double waves = static_cast<double>(f) + (rem > 0 ? m.theta + (1.0 - m.theta) * x : 0.0);
        return waves * (t8 / static_cast<double>(ks) + m.beta)
             + (ks > 1 ? m.lambda + m.mu * static_cast<double>(ks) : 0.0);
    };
    int64_t best = 1;
    double best_j = cost(1);
    for (int64_t ks = 2; ks <= cap; ++ks)
    {
        const double j = cost(ks);
        if (j < best_j * (1.0 - 1e-9)) { best = ks; best_j = j; }
    }
    return static_cast<int>(best);
}

// Split-K slices of a fused tile grid: the fewest waves of `wave` blocks per unit of work (the smallest of equal ones)
// among the counts whose blocks fit in `fill` blocks. Partials cost M N 8 bytes per slice, so a grid past `fill` splits
// only a very deep K (slices of kUtqSliceTilesDeep), and one of two or more fills never.
static inline int utq_tile_split(int64_t blocks, int64_t tiles_k, int64_t wave, int64_t fill)
{
    if (blocks >= 2 * fill) return 1;
    int64_t best = 1, best_w = utq_cdiv(blocks, wave);
    for (int64_t ks = 2; ks <= kUtqMaxSplit && ks * kUtqSliceTilesMma <= tiles_k; ++ks)
    {
        if (blocks * ks > fill && ks * kUtqSliceTilesDeep > tiles_k) break;
        const int64_t w = utq_cdiv(blocks * ks, wave);
        if (w * best < best_w * ks) { best = ks; best_w = w; }
    }
    return static_cast<int>(best);
}

// Maximum legal N-strip width across any contiguous su_idx span n_span <= n_total.
// Balanced splitting decreases n_strip when n_span crosses max_n, so workspace sizing MUST use this upper bound
// rather than utq_dense_strips(..., n_total).
static inline int64_t utq_dense_max_n_strip(int64_t K, int64_t n_total)
{
    int64_t max_n = (kUtqDenseWCapBytes / (2 * K)) & ~15LL;
    if (max_n < 16) max_n = 16;
    return n_total < max_n ? n_total : max_n;
}

// Strip geometry of the dequant-once routes (K <= kUtqDenseMaxK).
// n_strip is a positive multiple of 16 bounding W_f16 [n_strip, K] to <= kUtqDenseWCapBytes (or 16 * K * 2 if K is huge).
// m_strip balances M into equal strips so C_f32 [m_strip, n_strip] of the BLAS route stays bounded while preserving occupancy.
static inline void utq_dense_strips(int64_t M, int64_t K, int64_t n_span, int64_t& n_strip, int64_t& m_strip)
{
    int64_t max_n = (kUtqDenseWCapBytes / (2 * K)) & ~15LL;
    if (max_n < 16) max_n = 16;
    if (n_span <= max_n)
    {
        n_strip = n_span;
    }
    else
    {
        const int64_t num_n = utq_cdiv(n_span, max_n);
        n_strip = utq_cdiv(utq_cdiv(n_span, num_n), 16) * 16;
        if (n_strip > n_span) n_strip = n_span;
    }
    int64_t max_m = (kUtqBlasCCapBytes / (4 * n_strip)) & ~255LL;
    if (max_m < kUtqBlasMinMStrip) max_m = kUtqBlasMinMStrip;
    if (M <= max_m)
    {
        m_strip = M;
    }
    else
    {
        const int64_t num_m = utq_cdiv(M, max_m);
        m_strip = utq_cdiv(utq_cdiv(M, num_m), 256) * 256;
        if (m_strip > max_m) m_strip = max_m;
        if (m_strip > M) m_strip = M;
    }
}

// Monotone workspace byte bound for C_f32 across all contiguous leaf spans n_span <= n_total at row count M.
static inline int64_t utq_blas_c32_bytes(int64_t M, int64_t n_strip_max)
{
    const int64_t full_c = M * n_strip_max * 4;
    if (full_c <= kUtqBlasCCapBytes) return utq_align(full_c);
    const int64_t floor_c = kUtqBlasMinMStrip * n_strip_max * 4;
    return utq_align(floor_c > kUtqBlasCCapBytes ? floor_c : kUtqBlasCCapBytes);
}

// The route, grid and workspace of one call with M rows. Workspace: 256 B aligned parts.
enum UtqRoute : int
{
    kUtqRouteGemv,                  // mode F32, M <= kUtqMGemv
    kUtqRouteSmall,                 // utq_mma_small
    kUtqRouteTile,                  // a fused trellis tile (UtqLayout::tile)
    kUtqRouteDense,                 // CUDA: W_f16 once, then utq_prefill_gemm with the fused epilogue
    kUtqRouteBlas                   // HIP: W_f16 once, then hipBLASLt and utq_h16_epilogue
};
struct UtqLayout
{
    int route = kUtqRouteGemv, tile = 0;
    int rows = 0;                   // GEMV rows per block (1, 2, 4, 8), or 0 for the mode H16 routes
    int bm = 0;                     // rows per block of utq_mma_small or the tile
    int ksplit = 1;
    int64_t row_blocks = 0, row_exp = 0, a16 = 0, partials = 0, w16 = 0, c32 = 0, blas_ws = 0, total = 0;   // byte offsets and total
};

static inline const char* utq_layout(const UtqShape& s, int64_t M, const UtqSlots& slots, UtqLayout& l, int64_t split_cols = 0)
{
    l = UtqLayout{};
    if (M < 0 || M > kUtqI32Max) return "M must be in [0, 2^31)";
    if (M == 0) return nullptr;
    const int64_t groups = utq_groups(s), n_total = utq_total_n(s), tiles_k = s.K / 16, lda = utq_lda(s.K);
    if (M <= kUtqMGemv)
    {
        l.rows = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8;
        l.row_blocks = 1;
        const int64_t gslots = slots.gemv[l.rows == 1 ? 0 : l.rows == 2 ? 1 : l.rows == 4 ? 2 : 3];
        l.ksplit = utq_choose_split(groups, tiles_k, gslots,
                                     groups >= gslots ? kUtqSliceTilesSat : kUtqSliceTilesGemv, slots.target);
    }
    else
    {
        if (s.num_su * M > kUtqI32Max) return "num_su * M must fit int32 (row exponent blocks)";
        l.tile = utq_tile_of(slots.target, M);
        l.route = M <= kUtqMSmall ? kUtqRouteSmall
                : M <= utq_tile_last_m(slots.target, s.K) ? kUtqRouteTile
                : utq_target_is_hip(slots.target) ? kUtqRouteBlas : kUtqRouteDense;
        l.row_exp = 0;
        l.total = utq_align(s.num_su * M * 4);                     // int32 exponent of each (distinct su, row)
        if (M > std::numeric_limits<int64_t>::max() / 4 / s.num_su / lda) return "the FP16 operands do not fit int64 bytes";
        if (l.route != kUtqRouteTile || l.tile != 0)
        {
            l.a16 = l.total;
            l.total += utq_align(s.num_su * M * lda * 2);          // FP16 operands of each (distinct su, row)
        }
        if (l.route == kUtqRouteSmall)
        {
            l.bm = kUtqMSmall;
            l.row_blocks = 1;
            l.ksplit = utq_choose_split(groups, tiles_k, slots.small,
                                        groups >= 2 * slots.sms ? kUtqSliceTilesSat : kUtqSliceTilesMma, slots.target);
        }
        else if (l.route == kUtqRouteTile)
        {
            const UtqTileSpec& t = utq_tiles(slots.target)[l.tile];
            const int64_t cols = utq_tile_cols(s), scols = split_cols > 0 ? split_cols : cols;
            l.bm = t.bm;
            l.row_blocks = utq_cdiv(M, t.bm);
            if (cols > kUtqI32Max / l.row_blocks) return "the MMA grid does not fit int32 blocks";
            l.ksplit = utq_tile_split(scols * l.row_blocks, tiles_k, t.wave * slots.sms, t.wave * t.waves * slots.sms);
        }
        else
        {
            const int64_t n_strip_max = utq_dense_max_n_strip(s.K, n_total);
            l.w16 = l.total;
            l.total += utq_align(n_strip_max * lda * 2);
            if (l.route == kUtqRouteBlas)
            {
                l.c32 = l.total;
                l.total += utq_blas_c32_bytes(M, n_strip_max);
                l.blas_ws = l.total;
                l.total += utq_align(kUtqBlasWsBytes);
            }
        }
    }
    if (l.ksplit > 1)
    {
        if (M * n_total > std::numeric_limits<int64_t>::max() / 4 / l.ksplit) return "the split-K partials do not fit int64";
        l.partials = l.total;
        l.total += utq_align(static_cast<int64_t>(l.ksplit) * M * n_total * 4);
    }
    if (M * n_total > kUtqI32Max * static_cast<int64_t>(256)) return "M * N is too large for the reduce launch";
    return nullptr;
}

// Worst case over every M <= rows (monotone in rows): every M up to the point where no larger M splits; then each route
// grows with M, so its last row count bounds it
static inline int64_t utq_workspace_bytes(const UtqShape& s, int64_t rows, const UtqSlots& slots, const char** why, int64_t split_cols = 0)
{
    const UtqTileSpec& t = utq_tiles(slots.target)[kUtqTiles - 1];
    const int64_t last = utq_tile_last_m(slots.target, s.K);
    const int64_t scols = split_cols > 0 ? split_cols : utq_tile_cols(s);
    int64_t stop = t.bm * (2 * t.wave * t.waves * slots.sms / scols + 1), best = 0;
    if (stop < 1024) stop = 1024;                                     // past every tile change
    if (stop > last) stop = last;
    UtqLayout l;
    *why = nullptr;
    const auto grow = [&](int64_t M)
    {
        if (*why || (*why = utq_layout(s, M, slots, l, split_cols)) != nullptr) return;
        best = l.total > best ? l.total : best;
    };
    for (int64_t M = 1; M <= rows && M <= stop; ++M) grow(M);
    for (const int64_t edge : {last, rows})
        if (edge > stop && edge <= rows) grow(edge);
    return *why ? -1 : best;
}
