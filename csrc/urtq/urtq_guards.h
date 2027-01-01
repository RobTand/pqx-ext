#pragma once

// SPDX-License-Identifier: MIT
// Torch-free host rules of the URTQ plans (csrc/urtq/urtq_host.cu): rates, shapes, the route of a row count, the split-K
// choice and the one checked workspace and launch layout that both workspace_bytes() and run_into() use. Every size is
// computed in int64 and checked before any narrowing; a call that does not fit is refused before its first launch.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <initializer_list>
#include <limits>
#include <vector>
#include "urtq/urtq_leaf.h"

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

constexpr int64_t kUrtq1AbiVersion = 1;
constexpr int kUrtqMaxLeaves = 4;
constexpr int kUrtqMGemv = 8;                       // rows served by the F32 GEMV (r1, r2, r4, r8); more rows use H16 MMA
constexpr int kUrtqMSmall = 16;                     // rows up to this: urtq_mma_small; more rows: the fused tiles
constexpr int kUrtqMBlas = 256;                     // rows <= 256 always stay A16 (low-bit activation modes engage above this)
constexpr int64_t kUrtqMDense = 256;                // rows up to this never decode W_f16 once
constexpr int64_t kUrtqDenseMaxK = 262144;          // synthetic huge-K guard of the dequant-once and low-bit routes
constexpr int64_t kUrtqDenseWCapBytes = 48LL << 20; // 48 MiB cap on decoded W_f16 [N_strip, K]
constexpr int64_t kUrtqBlasCCapBytes = 40LL << 20;  // 40 MiB cap on C_f32 [M_strip, N_strip] (keeps C_f32 L3-hot on gfx1201: gate/up M=1024, q M=2048)
constexpr int64_t kUrtqBlasMinMStrip = 256;         // keep BLAS M-strips large enough for WMMA wave occupancy
constexpr int64_t kUrtqBlasWsBytes = 32LL << 20;    // 32 MiB caller-owned BLAS scratch slice inside work
constexpr int kUrtqGroupCols = 64;                  // output columns of one GEMV or urtq_mma_small block (4 tiles)
constexpr int kUrtqTileBN = 128;                    // output columns of one fused tile (8 tiles)
constexpr int kUrtqMaxSplit = 64;                   // split-K slices of one call
constexpr int kUrtqSliceTilesGemv = 32;             // k tiles per GEMV slice at least (4 per warp; measured, see below)
constexpr int kUrtqSliceTilesSat = 256;            // k tiles per slice on a saturated grid, both routes (2 or more blocks per SM)
constexpr int kUrtqSliceTilesMma = 8;               // k tiles per MMA slice at least (two k steps of 64)
constexpr int kUrtqSliceTilesDeep = 512;            // k tiles per slice of a fused tile grid that already fills its waves
constexpr int64_t kUrtqWorkAlign = 256;
constexpr int64_t kUrtqI32Max = std::numeric_limits<int32_t>::max();
// Blocks of one 1-D launch: grid x block threads stay below 2^32 (the HIP limit; CUDA allows more); grid-stride kernels
// cover the rest of their range
constexpr int64_t kUrtqGrid1D = (int64_t(1) << 24) - 1;
static inline int64_t urtq_grid1d(int64_t blocks) { return blocks < kUrtqGrid1D ? blocks : kUrtqGrid1D; }
constexpr int64_t kUrtqGridY = 65535;               // CUDA and HIP grid.y and grid.z limit
enum UrtqOutFmt : int { kUrtqOutF16 = 0, kUrtqOutBF16 = 1, kUrtqOutF32 = 2 };
enum UrtqTarget : int
{
    kUrtqTargetNone = 0,
    kUrtqTargetSm121a = 1,
    kUrtqTargetGfx1201 = 2,
    kUrtqTargetSm80 = 3,
    kUrtqTargetSm86 = 4,
    kUrtqTargetSm89 = 5,
    kUrtqTargetSm90 = 6,
    kUrtqTargetSm120 = 7,
    kUrtqTargetGfx1151 = 8,
    kUrtqTargetGfx1100 = 9,
};

static inline bool urtq_csv_contains(const char* csv, const char* token)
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
static inline const char* urtq_cuda_target_name(int major, int minor, int binary_version, const char* compiled_cubins)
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
    return urtq_csv_contains(compiled_cubins, name) ? name : "";
}

static inline int urtq_target_code(const char* t)
{
    if (!t) return kUrtqTargetNone;
    if (std::strcmp(t, "sm_121a") == 0) return kUrtqTargetSm121a;
    if (std::strcmp(t, "gfx1201") == 0) return kUrtqTargetGfx1201;
    if (std::strcmp(t, "sm_80") == 0)   return kUrtqTargetSm80;
    if (std::strcmp(t, "sm_86") == 0)   return kUrtqTargetSm86;
    if (std::strcmp(t, "sm_89") == 0)   return kUrtqTargetSm89;
    if (std::strcmp(t, "sm_90") == 0)   return kUrtqTargetSm90;
    if (std::strcmp(t, "sm_120") == 0)  return kUrtqTargetSm120;
    if (std::strcmp(t, "gfx1151") == 0) return kUrtqTargetGfx1151;
    if (std::strcmp(t, "gfx1100") == 0) return kUrtqTargetGfx1100;
    return kUrtqTargetNone;
}

static inline bool urtq_target_is_hip(int target)
{
    return target == kUrtqTargetGfx1201 || target == kUrtqTargetGfx1151 || target == kUrtqTargetGfx1100;
}

// The fused mode H16 tiles: urtq_tile_x scales x * su in the kernel (no a16), urtq_tile_s, _m and _l read the a16 rows of
// urtq_row_exp. bm: rows per block. Split-K: a wave is `wave` blocks per SM, and a split fills at most `waves` waves.
struct UrtqTileSpec { int bm, wave, waves; };
constexpr int kUrtqTiles = 4;
constexpr UrtqTileSpec kUrtqTilesSm121a[kUrtqTiles] = {{32, 2, 1}, {32, 2, 1}, {128, 1, 1}, {256, 1, 1}};
constexpr UrtqTileSpec kUrtqTilesGfx1201[kUrtqTiles] = {{32, 1, 5}, {64, 1, 5}, {128, 1, 5}, {256, 1, 3}};
static inline const UrtqTileSpec* urtq_tiles(int target) { return urtq_target_is_hip(target) ? kUrtqTilesGfx1201 : kUrtqTilesSm121a; }

// The tile of M rows: the first bound >= M, else the 256-row tile. Measured per target on the four stacked Qwen3-4B shapes
// at M = 12 .. 8192: a larger tile decodes less often, a smaller one leaves fewer rows of the last tile empty
struct UrtqTileBound { int m, tile; };
constexpr UrtqTileBound kUrtqBoundsSm121a[] = {{32, 0}, {64, 1}, {128, 2}, {192, 1}, {384, 2}, {512, 3}, {640, 2}, {768, 3}, {896, 2}};
constexpr UrtqTileBound kUrtqBoundsGfx1201[] = {{32, 0}, {64, 1}, {128, 2}, {256, 3}, {384, 2}};
static inline int urtq_tile_of(int target, int64_t M)
{
    if (urtq_target_is_hip(target)) { for (const UrtqTileBound& b : kUrtqBoundsGfx1201) if (M <= b.m) return b.tile; }
    else for (const UrtqTileBound& b : kUrtqBoundsSm121a) if (M <= b.m) return b.tile;
    return 3;
}

// The last row count of the fused tiles; more rows decode W_f16 once. CUDA: a tile decodes each weight M / 256 times
// and its blocks do not overlap their epilogues, so deep K stays on the tiles longer. HIP: hipBLASLt wins above 512
// (a WMMA kernel with the epilogue fused in won cold launches at 4,096 rows and lost sustained at the power cap).
static inline int64_t urtq_tile_last_m(int target, int64_t K)
{
    if (K > kUrtqDenseMaxK) return kUrtqI32Max;
    if (urtq_target_is_hip(target)) return 512;
    return K > kUrtqMDense ? K : kUrtqMDense;
}

// k2 = 2 * bits: 2..14 and 16 (1 to 8 bits; 7.5 is not a rate), the rates of URTQ and of the legacy codecs
static inline bool urtq_valid_k2(int64_t k2) { return k2 >= 2 && k2 <= 16 && k2 != 15; }

static inline bool urtq_old_k4(int64_t q) { return !(q & 1) && urtq_valid_k2(q / 2); }
static inline bool urtq_valid_k4(int64_t q) { return (q >= 2 && q <= 7) || urtq_old_k4(q); }

// Validate before multiplication or narrowing. A legacy codec has no new rates.
static inline int urtq_leaf_k4(int64_t rate, bool v2, int64_t codec, int64_t words16)
{
    if (v2 ? !urtq_valid_k4(rate) : !urtq_valid_k2(rate)) return 0;
    const int q = static_cast<int>(v2 ? rate : 2 * rate);
    return (codec == 1 || (codec == 0 && urtq_old_k4(q))) && words16 == 4 * q ? q : 0;
}


// Row stride of a16 and W_f16 in elements: a stride of whole 4 KiB pages puts the rows of a tile on the same memory
// channels and cache sets (K = 4096: 9 to 13 % of the dense GEMM on both targets), so such rows get 256 B more
static inline int64_t urtq_lda(int64_t K) { return K % 2048 ? K : K + 128; }

static inline int64_t urtq_align(int64_t b) { return (b + kUrtqWorkAlign - 1) / kUrtqWorkAlign * kUrtqWorkAlign; }
static inline int64_t urtq_cdiv(int64_t a, int64_t b) { return (a + b - 1) / b; }

// Row element offset inside the MMA FP16 operand buffer [num_su, M, K]: widen before multiplying so r * K cannot wrap
// signed int32 (e.g. M = 9, K = 268,435,456, r = 8 -> 2^31 halves).
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
static inline
#endif
int64_t urtq_a16_row_offset(int r, int k)
{
    return static_cast<int64_t>(r) * k;
}

struct UrtqShape
{
    int64_t K = 0, n[kUrtqMaxLeaves] = {}, k4[kUrtqMaxLeaves] = {};
    int num_leaves = 0, num_su = 1;
};

// One plan's shapes: 1..4 leaves, K and every N positive multiples of 16, valid rates; words, columns, groups in int32
static inline const char* urtq_check_shape(const UrtqShape& s)
{
    if (s.num_leaves < 1 || s.num_leaves > kUrtqMaxLeaves) return "give 1 to 4 leaves";
    if (s.K <= 0 || s.K % 16 != 0 || s.K > kUrtqI32Max - 15) return "K must be a positive multiple of 16 that fits int32";
    if (s.num_su < 1 || s.num_su > s.num_leaves) return "num_su must be in [1, num_leaves]";
    int64_t total = 0;
    for (int i = 0; i < s.num_leaves; ++i)
    {
        if (!urtq_valid_k4(s.k4[i])) return "invalid k4";
        if (s.n[i] <= 0 || s.n[i] % 16 != 0 || s.n[i] > kUrtqI32Max - 15) return "every N must be a positive multiple of 16";
        if (s.K / 16 > kUrtqI32Max / (s.n[i] / 16) / (2 * s.k4[i])) return "a trellis word count must fit int32";
        total += s.n[i];
    }
    if (total > kUrtqI32Max - kUrtqGroupCols) return "the sum of N must fit int32";
    int64_t groups = 0;
    for (int i = 0; i < s.num_leaves; ++i) groups += (s.n[i] + kUrtqGroupCols - 1) / kUrtqGroupCols;
    return groups > kUrtqGrid1D ? "the 64-column groups of N exceed one launch" : nullptr;
}

// The BF16 boundaries of a routed plan. kUrtqMoeWeighted: none, and the sum adds w y. The others round gate and up to BF16, and down
// reads RN_BF16(w act). kUrtqMoeExpertBf16 adds RN_BF16(y) of each expert, so a rank must hold complete experts. kUrtqMoePartialF32 adds
// the FP32 y: a rank with a part of the hidden width reduces FP32 sums over the ranks, and no partial value is cast to BF16
enum UrtqMoeReference : int { kUrtqMoeWeighted = 0, kUrtqMoeExpertBf16 = 1, kUrtqMoePartialF32 = 2 };
static inline const char* urtq_moe_reference(bool reference, bool round_expert_bf16, bool silu, int& mode)
{
    if (reference && !silu) return "reference boundaries need silu";
    if (!reference && !round_expert_bf16) return "round_expert_bf16=False needs reference=True";
    mode = !reference ? kUrtqMoeWeighted : round_expert_bf16 ? kUrtqMoeExpertBf16 : kUrtqMoePartialF32;
    return nullptr;
}

// Mode of a routed call: F32 (decode kernels, 4 slots per chunk) up to 8 rows and while the slots are sparse, H16 (32-slot MMA chunks)
// beyond. The mode changes the values, so a plan without reference boundaries keeps the rule of 0.4.0: at most 4 slots per LOCAL expert.
// With them: at most 3 per GLOBAL expert, because a rank with a part of the experts gets the same part of the slots. Measured on sm_121a
// and gfx1201 at 384 experts, topk = 6 and uniform routes: equal times at 176 to 192 rows for whole, TP2 and EP2 ranks
static inline bool urtq_moe_h16(int64_t rows, int64_t topk, int64_t local, int64_t global, bool reference)
{
    // A checked call has at most INT32_MAX slots. Compare by division to avoid multiplying a large global count.
    const int64_t slots = rows * topk;
    return rows > kUrtqMGemv && (reference ? global <= (slots - 1) / 3 : slots > 4 * local);
}

static inline int64_t urtq_groups(const UrtqShape& s)
{
    int64_t g = 0;
    for (int i = 0; i < s.num_leaves; ++i) g += urtq_cdiv(s.n[i], kUrtqGroupCols);
    return g;
}

static inline int64_t urtq_tile_cols(const UrtqShape& s)       // 128-column tiles, each of one leaf
{
    int64_t g = 0;
    for (int i = 0; i < s.num_leaves; ++i) g += urtq_cdiv(s.n[i], kUrtqTileBN);
    return g;
}

static inline int64_t urtq_total_n(const UrtqShape& s)
{
    int64_t t = 0;
    for (int i = 0; i < s.num_leaves; ++i) t += s.n[i];
    return t;
}

// Concurrent blocks of each route on the device: SMs (CUs) times the occupancy of the kernel, queried by the plan
struct UrtqSlots
{
    int64_t gemv[4] = {1, 1, 1, 1};                 // r1, r2, r4, r8
    int64_t small = 1;                              // urtq_mma_small
    int64_t sms = 1;                                // SMs (CUs) of the device
    int target = kUrtqTargetSm121a;
};

static inline UrtqSlots urtq_slots_uniform(int64_t sms, int64_t per_sm, int target = kUrtqTargetSm121a)
{
    UrtqSlots s;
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
struct UrtqSplitModel
{
    double theta;
    double beta;
    double lambda;
    double mu;
    int occ_cap;
};

static inline UrtqSplitModel urtq_split_model(int target)
{
    if (urtq_target_is_hip(target))
        return {0.60, 3.0, 4.0, 0.40, 8};   // RDNA WGPs (2 CUs/WGP): full 8 blk/WGP keeps down_proj at ks=2
    return {0.80, 2.5, 2.5, 0.25, 4};       // CUDA SMs: up to 4 blk/SM for lo_r1, 2-3 for multi-row
}

// Split-K slices of a pass of `blocks` blocks over `slots` concurrent blocks, minimizing the calibrated wave + reducer
// cost J(ks) over ks in [1, min(kUrtqMaxSplit, tiles_k / slice_tiles)]. None at two or more full waves (blocks >= 2 * slots).
static inline int urtq_choose_split(int64_t blocks, int64_t tiles_k, int64_t slots, int64_t slice_tiles,
                                   int target = kUrtqTargetSm121a)
{
    if (blocks <= 0 || slots <= 0 || slice_tiles <= 0 || blocks >= 2 * slots) return 1;
    int64_t cap = tiles_k / slice_tiles;
    cap = cap < kUrtqMaxSplit ? cap : kUrtqMaxSplit;
    if (cap < 2) return 1;
    const UrtqSplitModel m = urtq_split_model(target);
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
// only a very deep K (slices of kUrtqSliceTilesDeep), and one of two or more fills never.
static inline int urtq_tile_split(int64_t blocks, int64_t tiles_k, int64_t wave, int64_t fill)
{
    if (blocks >= 2 * fill) return 1;
    int64_t best = 1, best_w = urtq_cdiv(blocks, wave);
    for (int64_t ks = 2; ks <= kUrtqMaxSplit && ks * kUrtqSliceTilesMma <= tiles_k; ++ks)
    {
        if (blocks * ks > fill && ks * kUrtqSliceTilesDeep > tiles_k) break;
        const int64_t w = urtq_cdiv(blocks * ks, wave);
        if (w * best < best_w * ks) { best = ks; best_w = w; }
    }
    return static_cast<int>(best);
}

// Maximum legal N-strip width across any contiguous su_idx span n_span <= n_total.
// Balanced splitting decreases n_strip when n_span crosses max_n, so workspace sizing MUST use this upper bound
// rather than urtq_dense_strips(..., n_total).
static inline int64_t urtq_dense_max_n_strip(int64_t K, int64_t n_total)
{
    int64_t max_n = (kUrtqDenseWCapBytes / (2 * K)) & ~15LL;
    if (max_n < 16) max_n = 16;
    return n_total < max_n ? n_total : max_n;
}

// Strip geometry of the dequant-once routes (K <= kUrtqDenseMaxK).
// n_strip is a positive multiple of 16 bounding W_f16 [n_strip, K] to <= kUrtqDenseWCapBytes (or 16 * K * 2 if K is huge).
// m_strip balances M into equal strips so C_f32 [m_strip, n_strip] of the BLAS route stays bounded while preserving occupancy.
static inline void urtq_dense_strips(int64_t M, int64_t K, int64_t n_span, int64_t& n_strip, int64_t& m_strip)
{
    int64_t max_n = (kUrtqDenseWCapBytes / (2 * K)) & ~15LL;
    if (max_n < 16) max_n = 16;
    if (n_span <= max_n)
    {
        n_strip = n_span;
    }
    else
    {
        const int64_t num_n = urtq_cdiv(n_span, max_n);
        n_strip = urtq_cdiv(urtq_cdiv(n_span, num_n), 16) * 16;
        if (n_strip > n_span) n_strip = n_span;
    }
    int64_t max_m = (kUrtqBlasCCapBytes / (4 * n_strip)) & ~255LL;
    if (max_m < kUrtqBlasMinMStrip) max_m = kUrtqBlasMinMStrip;
    if (M <= max_m)
    {
        m_strip = M;
    }
    else
    {
        const int64_t num_m = urtq_cdiv(M, max_m);
        m_strip = urtq_cdiv(urtq_cdiv(M, num_m), 256) * 256;
        if (m_strip > max_m) m_strip = max_m;
        if (m_strip > M) m_strip = M;
    }
}

// Monotone workspace byte bound for C_f32 across all contiguous leaf spans n_span <= n_total at row count M.
static inline int64_t urtq_blas_c32_bytes(int64_t M, int64_t n_strip_max)
{
    const int64_t full_c = M * n_strip_max * 4;
    if (full_c <= kUrtqBlasCCapBytes) return urtq_align(full_c);
    const int64_t floor_c = kUrtqBlasMinMStrip * n_strip_max * 4;
    return urtq_align(floor_c > kUrtqBlasCCapBytes ? floor_c : kUrtqBlasCCapBytes);
}

// The route, grid and workspace of one call with M rows. Workspace: 256 B aligned parts.
enum UrtqRoute : int
{
    kUrtqRouteGemv,                  // mode F32, M <= kUrtqMGemv
    kUrtqRouteSmall,                 // urtq_mma_small
    kUrtqRouteTile,                  // a fused trellis tile (UrtqLayout::tile)
    kUrtqRouteDense,                 // CUDA: W_f16 once, then urtq_prefill_gemm with the fused epilogue
    kUrtqRouteBlas                   // HIP: W_f16 once, then hipBLASLt and urtq_h16_epilogue
};
struct UrtqLayout
{
    int route = kUrtqRouteGemv, tile = 0;
    int rows = 0;                   // GEMV rows per block (1, 2, 4, 8), or 0 for the mode H16 routes
    int bm = 0;                     // rows per block of urtq_mma_small or the tile
    int ksplit = 1;
    int64_t row_blocks = 0, row_exp = 0, a16 = 0, partials = 0, w16 = 0, c32 = 0, blas_ws = 0, total = 0;   // byte offsets and total
};

static inline const char* urtq_layout(const UrtqShape& s, int64_t M, const UrtqSlots& slots, UrtqLayout& l, int64_t split_cols = 0)
{
    l = UrtqLayout{};
    if (M < 0 || M > kUrtqI32Max) return "M must be in [0, 2^31)";
    if (M == 0) return nullptr;
    const int64_t groups = urtq_groups(s), n_total = urtq_total_n(s), tiles_k = s.K / 16, lda = urtq_lda(s.K);
    if (M <= kUrtqMGemv)
    {
        l.rows = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8;
        l.row_blocks = 1;
        const int64_t gslots = slots.gemv[l.rows == 1 ? 0 : l.rows == 2 ? 1 : l.rows == 4 ? 2 : 3];
        l.ksplit = urtq_choose_split(groups, tiles_k, gslots,
                                     groups >= gslots ? kUrtqSliceTilesSat : kUrtqSliceTilesGemv, slots.target);
    }
    else
    {
        if (s.num_su * M > kUrtqI32Max) return "num_su * M must fit int32 (row exponent blocks)";
        l.tile = urtq_tile_of(slots.target, M);
        l.route = M <= kUrtqMSmall ? kUrtqRouteSmall
                : M <= urtq_tile_last_m(slots.target, s.K) ? kUrtqRouteTile
                : urtq_target_is_hip(slots.target) ? kUrtqRouteBlas : kUrtqRouteDense;
        l.row_exp = 0;
        l.total = urtq_align(s.num_su * M * 4);                     // int32 exponent of each (distinct su, row)
        if (M > std::numeric_limits<int64_t>::max() / 4 / s.num_su / lda) return "the FP16 operands do not fit int64 bytes";
        if (l.route != kUrtqRouteTile || l.tile != 0)
        {
            l.a16 = l.total;
            l.total += urtq_align(s.num_su * M * lda * 2);          // FP16 operands of each (distinct su, row)
        }
        if (l.route == kUrtqRouteSmall)
        {
            l.bm = kUrtqMSmall;
            l.row_blocks = 1;
            l.ksplit = urtq_choose_split(groups, tiles_k, slots.small,
                                        groups >= 2 * slots.sms ? kUrtqSliceTilesSat : kUrtqSliceTilesMma, slots.target);
        }
        else if (l.route == kUrtqRouteTile)
        {
            const UrtqTileSpec& t = urtq_tiles(slots.target)[l.tile];
            const int64_t cols = urtq_tile_cols(s), scols = split_cols > 0 ? split_cols : cols;
            l.bm = t.bm;
            l.row_blocks = urtq_cdiv(M, t.bm);
            if (cols > kUrtqI32Max / l.row_blocks) return "the MMA grid does not fit int32 blocks";
            l.ksplit = urtq_tile_split(scols * l.row_blocks, tiles_k, t.wave * slots.sms, t.wave * t.waves * slots.sms);
        }
        else
        {
            const int64_t n_strip_max = urtq_dense_max_n_strip(s.K, n_total);
            l.w16 = l.total;
            l.total += urtq_align(n_strip_max * lda * 2);
            if (l.route == kUrtqRouteBlas)
            {
                l.c32 = l.total;
                l.total += urtq_blas_c32_bytes(M, n_strip_max);
                l.blas_ws = l.total;
                l.total += urtq_align(kUrtqBlasWsBytes);
            }
        }
    }
    if (l.ksplit > 1)
    {
        if (M * n_total > std::numeric_limits<int64_t>::max() / 4 / l.ksplit) return "the split-K partials do not fit int64";
        l.partials = l.total;
        l.total += urtq_align(static_cast<int64_t>(l.ksplit) * M * n_total * 4);
    }
    if (M * n_total > kUrtqI32Max * static_cast<int64_t>(256)) return "M * N is too large for the reduce launch";
    return nullptr;
}

// Worst case over every M <= rows (monotone in rows): every M up to the point where no larger M splits; then each route
// grows with M, so its last row count bounds it
static inline int64_t urtq_workspace_bytes(const UrtqShape& s, int64_t rows, const UrtqSlots& slots, const char** why, int64_t split_cols = 0)
{
    const UrtqTileSpec& t = urtq_tiles(slots.target)[kUrtqTiles - 1];
    const int64_t last = urtq_tile_last_m(slots.target, s.K);
    const int64_t scols = split_cols > 0 ? split_cols : urtq_tile_cols(s);
    int64_t stop = t.bm * (2 * t.wave * t.waves * slots.sms / scols + 1), best = 0;
    if (stop < 1024) stop = 1024;                                     // past every tile change
    if (stop > last) stop = last;
    UrtqLayout l;
    *why = nullptr;
    const auto grow = [&](int64_t M)
    {
        if (*why || (*why = urtq_layout(s, M, slots, l, split_cols)) != nullptr) return;
        best = l.total > best ? l.total : best;
    };
    for (int64_t M = 1; M <= rows && M <= stop; ++M) grow(M);
    for (const int64_t edge : {last, rows})
        if (edge > stop && edge <= rows) grow(edge);
    return *why ? -1 : best;
}

constexpr int64_t kUrtqMoeMinPassRows = 512;   // smallest buffer run_into accepts for a long call
constexpr int64_t kUrtqMoePassRows = 2048;     // capacity that workspace_bytes requests
constexpr int64_t kUrtqMoeMaxPassRows = 4096;  // largest pass in a larger buffer

struct UrtqMoeShape
{
    int64_t H, I, topk, E, global_E, R;
    int shared_su_mode;
    bool reference;
};

struct UrtqMoeLayout
{
    int64_t pass = 0, S = 0, off = 0, sorted = 0, ex = 0, act = 0, y = 0, a16 = 0, total = 0;
    bool h16 = false;
};

static inline int64_t urtq_moe_pad(int64_t n) { return urtq_cdiv(n, 128) * 128; }

// A route map holds -1 or a local expert id for each global id, and no local id twice. complete: each local expert occurs.
static inline const char* urtq_moe_map(const int64_t* g2l, int64_t n, int64_t experts, bool complete)
{
    std::vector<char> seen(static_cast<size_t>(experts));
    int64_t mapped = 0;
    for (int64_t i = 0; i < n; ++i)
    {
        if (g2l[i] == -1) continue;
        if (g2l[i] < 0 || g2l[i] >= experts) return "g2l has a value that is not -1 or a local expert id";
        if (seen[g2l[i]]++) return "a local expert appears twice in g2l";
        ++mapped;
    }
    return complete && mapped != experts ? "g2l leaves out a local expert" : nullptr;
}

static inline const char* urtq_moe_dimensions(const UrtqMoeShape& s)
{
    if (s.E < 1 || s.E > 1024) return "need at least 1 and at most 1024 local experts";
    if (s.topk < 1 || s.topk > 32) return "topk must be in [1, 32]";
    if (s.H <= 0 || s.I <= 0 || s.H > kUrtqI32Max - 255 || s.I > kUrtqI32Max - 255)
        return "H and I must be positive and fit int32 after 128 padding";
    if (s.global_E < 0 || (s.R != 2 && s.R != 3) || s.shared_su_mode < 0 || s.shared_su_mode > 2)
        return "invalid expert count, role count or su sharing mode";
    return nullptr;
}

// The call selects F32 or H16. Only the pass determines the slot count. The bounds below give at most
// 2^17 slots and padded widths below 2^31, so even the sum of all byte counts fits int64.
static inline const char* urtq_moe_layout(const UrtqMoeShape& s, int64_t rows, int64_t max_pass, UrtqMoeLayout& l)
{
    l = {};
    if (const char* why = urtq_moe_dimensions(s)) return why;
    if (rows < 0 || rows > kUrtqI32Max / s.topk) return "M * topk must fit int32";
    if (max_pass < 1 || max_pass > kUrtqMoeMaxPassRows) return "invalid MoE pass capacity";
    if (!rows) return nullptr;
    l.pass = rows < max_pass ? rows : max_pass;
    l.S = l.pass * s.topk;
    l.h16 = urtq_moe_h16(rows, s.topk, s.E, s.global_E, s.reference);
    const int64_t ia = urtq_moe_pad(s.I);
    l.sorted = urtq_align((s.E + 1) * 4);
    l.ex = l.sorted + urtq_align(l.S * 4);
    l.act = l.ex + urtq_align(l.S * 8);
    l.y = l.act + urtq_align(l.S * ia * 4);
    l.a16 = l.y + urtq_align(l.S * s.H * 4);
    l.total = l.a16;
    if (l.h16)
    {
        // Gate and up use y until down writes it. Down needs a separate operand after y.
        const int64_t gu_rows = s.shared_su_mode == 2 ? l.pass : s.shared_su_mode == 1 ? l.S : l.S * (s.R - 1);
        const int64_t gu_end = l.y + urtq_align(gu_rows * urtq_moe_pad(s.H) * 2);
        const int64_t dn_end = l.a16 + urtq_align(l.S * ia * 2);
        l.total = gu_end > dn_end ? gu_end : dn_end;
    }
    return nullptr;
}

// Monotone in rows. After the pass fills, a switch to H16 can still increase the size.
static inline int64_t urtq_moe_workspace_bytes(const UrtqMoeShape& s, int64_t rows, const char** why)
{
    UrtqMoeLayout l;
    *why = urtq_moe_layout(s, rows, kUrtqMoePassRows, l);
    return *why ? -1 : l.total;
}

// Require the minimum capacity, find the largest pass that fits, then balance the passes.
static inline const char* urtq_moe_choose_pass(const UrtqMoeShape& s, int64_t rows, int64_t bytes, UrtqMoeLayout& l)
{
    if (const char* why = urtq_moe_layout(s, rows, kUrtqMoeMinPassRows, l)) return why;
    if (bytes < l.total) return "work is too small";
    if (rows <= kUrtqMoeMinPassRows) return nullptr;
    int64_t lo = l.pass, hi = rows < kUrtqMoeMaxPassRows ? rows : kUrtqMoeMaxPassRows;
    while (lo < hi)
    {
        const int64_t mid = (lo + hi + 1) / 2;
        if (const char* why = urtq_moe_layout(s, rows, mid, l)) return why;
        if (l.total <= bytes) lo = mid; else hi = mid - 1;
    }
    return urtq_moe_layout(s, rows, urtq_cdiv(rows, urtq_cdiv(rows, lo)), l);
}

// Both kernel rosters use slot 3 for the platform's 4-bit mode.
enum UrtqActMode : int { kActA16, kActFp8, kActInt8, kActNvfp4, kActInt4, kActModes };
static_assert(kActFp8 == 1 && kActInt8 == 2 && kActNvfp4 == 3 && kActInt4 == 4, "URTQ activation mode numbers changed");
constexpr int urtq_act_kernel_mode(int slot, bool hip) { return slot == 3 && hip ? kActInt4 : slot; }
constexpr const char* kActNames[kActModes] = {"bf16", "fp8_e4m3", "int8", "nvfp4", "iu4"};
constexpr int kUrtqActTile = 128, kUrtqActGroup = 128;
constexpr bool urtq_act_is4(int mode) { return mode == kActNvfp4 || mode == kActInt4; }
constexpr bool urtq_act_is_int(int mode) { return mode == kActInt8 || mode == kActInt4; }
constexpr bool urtq_has_act(int target, int mode)
{
    return mode == kActA16 || ((target == kUrtqTargetSm121a || target == kUrtqTargetGfx1201) &&
        (mode == kActFp8 || mode == kActInt8 || mode == urtq_act_kernel_mode(3, target == kUrtqTargetGfx1201)));
}

#ifndef URTQ_ACT_INT8_BN
#define URTQ_ACT_INT8_BN 64
#endif
constexpr int urtq_act_bn(int mode, bool hip)
{
    return hip ? (urtq_act_is_int(mode) ? 128 : 256) : mode == kActInt8 ? URTQ_ACT_INT8_BN : kUrtqActTile;
}

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int urtq_act_groups(int ld) { return (ld + kUrtqActGroup - 1) / kUrtqActGroup; }

#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__)
__host__ __device__
#endif
constexpr int64_t urtq_act_rows_pad(int64_t m) { return (m + kUrtqActTile - 1) / kUrtqActTile * kUrtqActTile; }

// A view of one prepared run. A16 spans have their own shape and occupancy. A low-bit run lists
// the leaves of one format in the whole plan, in output order.
struct UrtqLinearRun
{
    int mode;
    const int* leaves;
    int count;
    const UrtqShape* a16 = nullptr;
    const UrtqSlots* slots = nullptr;
};

struct UrtqActLayout
{
    int64_t a = 0, w = 0, sa = 0, sw = 0, sa_exp = 0, wide_flag = 0, total = 0, grid = 0;
    int ld = 0, tiles_n = 0, num_a = 0, tile[kUrtqMaxLeaves] = {}, su[kUrtqMaxLeaves] = {};
};

// The plan has passed urtq_check_shape. K <= 2^18, M < 2^24, at most four operands and
// fewer than 2^31 padded columns keep every byte product and the aligned sum in int64.
static inline const char* urtq_act_layout(const UrtqShape& s, const UrtqLeaf* leaf, const UrtqLinearRun& r,
                                         int target, int64_t M, UrtqActLayout& l)
{
    l = {};
    if (M < 0 || M > kUrtqI32Max / kUrtqActTile) return "too many rows for one low-bit launch";
    if (s.K <= 0 || s.K > kUrtqDenseMaxK || r.mode == kActA16 || !urtq_has_act(target, r.mode)) return "invalid low-bit run";
    if (!leaf || !r.leaves || r.count < 1 || r.count > s.num_leaves || s.num_leaves > kUrtqMaxLeaves) return "invalid low-bit leaves";
    if (!M) return nullptr;
    const bool hip = urtq_target_is_hip(target), nv = r.mode == kActNvfp4, is_int = urtq_act_is_int(r.mode);
    const int step = hip ? 2 : 1;  // gfx1201 pairs 128-column tiles within each leaf
    int row[kUrtqMaxLeaves] = {-1, -1, -1, -1};
    for (int j = 0; j < r.count; ++j)
    {
        const int i = r.leaves[j];
        if (i < 0 || i >= s.num_leaves || s.n[i] <= 0 || s.n[i] > kUrtqI32Max) return "invalid low-bit leaf";
        const int su = leaf[i].su_idx;
        if (su < 0 || su >= kUrtqMaxLeaves) return "invalid low-bit su";
        if (row[su] < 0) row[su] = l.num_a++;
        l.su[j] = nv ? 0 : row[su];
        l.tile[j] = l.tiles_n;
        l.tiles_n += static_cast<int>(step * urtq_cdiv(s.n[i], step * kUrtqActTile));
    }
    if (nv) l.num_a = 1;
    const int64_t cols = static_cast<int64_t>(l.tiles_n) * kUrtqActTile;
    l.grid = urtq_cdiv(M, kUrtqActTile) * (cols / urtq_act_bn(r.mode, hip));
    if (cols > kUrtqI32Max || l.grid > kUrtqGrid1D) return "the low-bit grid does not fit one launch";
    l.ld = static_cast<int>(urtq_act_rows_pad(s.K));
    const int64_t div = urtq_act_is4(r.mode) ? 2 : 1, padded = urtq_act_rows_pad(M);
    const int64_t scales = l.num_a * padded * urtq_act_groups(l.ld);
    l.a = urtq_align(r.count * M * 4);
    l.w = l.a + urtq_align(l.num_a * M * l.ld / div);
    l.sa = l.w + urtq_align(cols * l.ld / div);
    l.sw = l.sa + (nv ? urtq_align(padded * l.ld / 16) : is_int ? urtq_align(scales * 4) : 0);
    l.sa_exp = l.sw + (nv ? urtq_align(cols * l.ld / 16) : 0);
    l.wide_flag = l.sa_exp + (is_int ? urtq_align(scales * 2) : 0);
    l.total = l.wide_flag + (is_int ? urtq_align(sizeof(uint32_t)) : 0);
    return nullptr;
}

// The runs reuse one buffer. Every short call runs the whole A16 plan. Longer calls use
// A16 spans with the original split width and low-bit layouts that grow monotonically.
static inline const char* urtq_linear_workspace_bytes(const UrtqShape& s, const UrtqSlots& slots, const UrtqLeaf* leaf,
                                                     const UrtqLinearRun* runs, int count, int64_t rows, int64_t selected, int64_t& bytes,
                                                     bool grouped = false, int64_t split_cols = 0)
{
    bytes = 0;
    if (rows < 0 || rows > kUrtqI32Max) return "rows must be in [0, 2^31)";
    if (selected < -1) return "selected must be -1 (full plan) or >= 0";
    if (selected > kUrtqI32Max) return "S must fit int32";
    if (selected >= 0)
    {
        if (grouped) return "selected columns are not supported on a grouped plan";
        return s.num_leaves == 1 ? nullptr : "selected columns need a single-leaf plan";
    }
    if (count < 0 || count > s.num_leaves || (count && !runs)) return "invalid linear runs";
    const char* why;
    const bool mixed = count && rows > kUrtqMBlas;
    bytes = urtq_workspace_bytes(s, mixed ? kUrtqMBlas : rows, slots, &why, split_cols);
    if (why || !mixed) return why;
    for (int i = 0; i < count; ++i)
    {
        const UrtqLinearRun& r = runs[i];
        int64_t need;
        if (r.mode == kActA16)
        {
            if (!r.a16 || !r.slots) return "missing A16 span";
            need = urtq_workspace_bytes(*r.a16, rows, *r.slots, &why, urtq_tile_cols(s));
        }
        else
        {
            UrtqActLayout l;
            why = urtq_act_layout(s, leaf, r, slots.target, rows, l);
            need = l.total;
        }
        if (why) return why;
        if (need > bytes) bytes = need;
    }
    return nullptr;
}
