#pragma once

// SPDX-License-Identifier: MIT
// Torch-free host rules of the UTQ plans (csrc/utq/utq_host.cu): rates, shapes, the route threshold, the split-K
// choice and the one checked workspace and launch layout that both workspace_bytes() and run_into() use. Every size is
// computed in int64 and checked before any narrowing; a call that does not fit is refused before its first launch.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include "pqx_gemv_bf16_epilogue.cuh"   // PqxEpiSpan, pqx_epi_span, pqx_epi_check_spans

constexpr int64_t kUtq1AbiVersion = 1;
constexpr int kUtqMaxLeaves = 4;
constexpr int kUtqMGemv = 8;                       // rows served by the F32 GEMV (r1, r2, r4, r8); more rows use H16 MMA
constexpr int kUtqMBlas = 256;                     // rows > 256 use dequant-once + TN BLAS + exact Mode H16 epilogue
constexpr int64_t kUtqBlasMaxK = 262144;           // synthetic huge-K guard; normal projections always stay well below
constexpr int64_t kUtqBlasWCapBytes = 48LL << 20;  // 48 MiB cap on decoded W_f16 [N_strip, K]
constexpr int64_t kUtqBlasCCapBytes = 40LL << 20;  // 40 MiB cap on C_f32 [M_strip, N_strip] (keeps C_f32 L3-hot on gfx1201: gate/up M=1024, q M=2048, o/down M=4096)
constexpr int64_t kUtqBlasMinMStrip = 256;         // keep BLAS M-strips large enough for TensorCore/WMMA wave occupancy
constexpr int64_t kUtqBlasWsBytes = 32LL << 20;    // 32 MiB caller-owned BLAS scratch slice inside work
constexpr int kUtqGroupCols = 64;                  // output columns of one GEMV or MMA block (4 tiles)
constexpr int kUtqMaxSplit = 64;                   // split-K slices of one call
constexpr int kUtqSliceTilesGemv = 32;             // k tiles per GEMV slice at least (4 per warp; measured, see below)
constexpr int kUtqSliceTilesSat = 256;            // k tiles per slice on a saturated grid, both routes (2 or more blocks per SM)
constexpr int kUtqSliceTilesMma = 8;               // k tiles per MMA slice at least (two k steps of 64)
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

// k2 = 2 * bits: 2..14 and 16 (1 to 8 bits; 7.5 is not a rate), the rates of UTQ and of the legacy codecs
static inline bool utq_valid_k2(int64_t k2) { return k2 >= 2 && k2 <= 16 && k2 != 15; }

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
    int64_t mma[3] = {1, 1, 1};                     // BM 16, 64, 128
    int64_t sms = 1;                                // SMs (CUs) of the device
};

static inline UtqSlots utq_slots_uniform(int64_t sms, int64_t per_sm)
{
    UtqSlots s;
    for (int64_t& v : s.gemv) v = sms * per_sm;
    for (int64_t& v : s.mma) v = sms * per_sm;
    s.sms = sms;
    return s;
}

// Split-K slices of a pass of `blocks` blocks over `slots` concurrent blocks. None at two or more waves. A saturated grid
// (two or more blocks per SM) splits only a deep K, in slices of kUtqSliceTilesSat: split into short slices, 2560x9728
// (152 groups, 160 k tiles) ran 0.69 to 0.79x in the MMA route (A/B f9bF1DdXScX) and 0.87x in the GEMV route (A/B
// f9bm4dD4q4T), while the 70B down projection (128 groups over 1,792 k tiles: two waves of 96 slots, the second one third
// full) ran 1.19x faster split in 3 (GEMV, M = 1, b17 against b23 receipts). Below, the
// count with the fewest waves per unit of work, ceil(blocks * ks / slots) / ks (the smallest of equal ones), so an
// underfilled grid fills the device and a wave tail is not left a quarter full. Each slice keeps at least `slice_tiles`
// k tiles; at most kUtqMaxSplit slices. No byte floor (an underfilled narrow projection splits). GEMV slices of 8 to 13
// k tiles ran 5 to 30 % slower than 1 or 2 slices on gfx1201, slices of 43 or more 8 to 32 % faster (A/B f9bF1DdXScX):
// a GEMV slice keeps 32 k tiles.
static inline int utq_choose_split(int64_t blocks, int64_t tiles_k, int64_t slots, int64_t slice_tiles)
{
    if (blocks <= 0 || slots <= 0 || blocks >= 2 * slots) return 1;
    int64_t cap = tiles_k / slice_tiles;
    cap = cap < kUtqMaxSplit ? cap : kUtqMaxSplit;
    int64_t best = 1, best_w = utq_cdiv(blocks, slots);
    for (int64_t ks = 2; ks <= cap; ++ks)
    {
        const int64_t w = utq_cdiv(blocks * ks, slots);
        if (w * best < best_w * ks) { best = ks; best_w = w; }       // strictly fewer waves per unit of work
    }
    return static_cast<int>(best);
}

// Maximum legal N-strip width across any contiguous su_idx span n_span <= n_total.
// Balanced splitting decreases n_strip when n_span crosses max_n, so workspace sizing MUST use this upper bound
// rather than utq_blas_strips(..., n_total).
static inline int64_t utq_blas_max_n_strip(int64_t K, int64_t n_total)
{
    int64_t max_n = (kUtqBlasWCapBytes / (2 * K)) & ~15LL;
    if (max_n < 16) max_n = 16;
    return n_total < max_n ? n_total : max_n;
}

// Strip geometry for the high-M BLAS prefill path (M > kUtqMBlas, K <= kUtqBlasMaxK).
// n_strip is a positive multiple of 16 bounding W_f16 [n_strip, K] to <= kUtqBlasWCapBytes (or 16 * K * 2 if K is huge).
// m_strip balances M into equal strips so C_f32 [m_strip, n_strip] stays bounded while preserving BLAS occupancy.
static inline void utq_blas_strips(int64_t M, int64_t K, int64_t n_span, int64_t& n_strip, int64_t& m_strip)
{
    int64_t max_n = (kUtqBlasWCapBytes / (2 * K)) & ~15LL;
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
struct UtqLayout
{
    int rows = 0;                   // GEMV rows per block (1, 2, 4, 8), or 0 for the H16 MMA / BLAS route
    int bm = 0;                     // MMA rows per block (16, 64, 128)
    int ksplit = 1;
    int blas = 0;                   // 1: high-M dequant-once + TN BLAS + exact Mode H16 epilogue
    int64_t row_blocks = 0, row_exp = 0, a16 = 0, partials = 0, w16 = 0, c32 = 0, blas_ws = 0, total = 0;   // byte offsets and total
};

static inline const char* utq_layout(const UtqShape& s, int64_t M, const UtqSlots& slots, UtqLayout& l)
{
    l = UtqLayout{};
    if (M < 0 || M > kUtqI32Max) return "M must be in [0, 2^31)";
    if (M == 0) return nullptr;
    const int64_t groups = utq_groups(s), n_total = utq_total_n(s), tiles_k = s.K / 16;
    if (M <= kUtqMGemv)
    {
        l.rows = M <= 1 ? 1 : M <= 2 ? 2 : M <= 4 ? 4 : 8;
        l.row_blocks = 1;
        l.ksplit = utq_choose_split(groups, tiles_k, slots.gemv[l.rows == 1 ? 0 : l.rows == 2 ? 1 : l.rows == 4 ? 2 : 3],
                                     groups >= 2 * slots.sms ? kUtqSliceTilesSat : kUtqSliceTilesGemv);
    }
    else
    {
        if (s.num_su * M > kUtqI32Max) return "num_su * M must fit int32 (row exponent blocks)";
        l.bm = M <= 16 ? 16 : M <= 256 ? 64 : 128;
        l.row_blocks = utq_cdiv(M, l.bm);
        if (groups > kUtqI32Max / l.row_blocks) return "the MMA grid does not fit int32 blocks";
        l.row_exp = 0;
        l.total = utq_align(s.num_su * M * 4);                     // int32 exponent of each (distinct su, row)
        if (M > std::numeric_limits<int64_t>::max() / 4 / s.num_su / s.K) return "the FP16 operands do not fit int64 bytes";
        l.a16 = l.total;
        l.total += utq_align(s.num_su * M * s.K * 2);              // FP16 operands of each (distinct su, row)
        if (M > kUtqMBlas && s.K <= kUtqBlasMaxK)
        {
            l.blas = 1;
            l.ksplit = 1;
            const int64_t n_strip_max = utq_blas_max_n_strip(s.K, n_total);
            const int64_t w_bytes = utq_align(n_strip_max * s.K * 2);
            const int64_t c_bytes = utq_blas_c32_bytes(M, n_strip_max);
            const int64_t ws_bytes = utq_align(kUtqBlasWsBytes);
            if (l.total > std::numeric_limits<int64_t>::max() - w_bytes ||
                l.total + w_bytes > std::numeric_limits<int64_t>::max() - c_bytes ||
                l.total + w_bytes + c_bytes > std::numeric_limits<int64_t>::max() - ws_bytes)
                return "the BLAS prefill workspace does not fit int64";
            l.w16 = l.total;
            l.total += w_bytes;
            l.c32 = l.total;
            l.total += c_bytes;
            l.blas_ws = l.total;
            l.total += ws_bytes;
        }
        else
        {
            const int64_t blocks = groups * l.row_blocks;
            l.ksplit = utq_choose_split(blocks, tiles_k, slots.mma[l.bm == 16 ? 0 : l.bm == 64 ? 1 : 2],
                                         blocks >= 2 * slots.sms ? kUtqSliceTilesSat : kUtqSliceTilesMma);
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

// Worst case over every M <= rows (monotone in rows): every M up to the point where no larger M splits, then M = rows
static inline int64_t utq_workspace_bytes(const UtqShape& s, int64_t rows, const UtqSlots& slots, const char** why)
{
    int64_t best = 0;
    UtqLayout l;
    *why = nullptr;
    const int64_t most = slots.mma[2] > slots.mma[1] ? slots.mma[2] : slots.mma[1];
    const int64_t stop = s.K <= kUtqBlasMaxK
                             ? static_cast<int64_t>(kUtqMBlas)
                             : 256 + 128 * (utq_cdiv(2 * most, utq_groups(s)) + 1);
    for (int64_t M = 1; M <= rows && M <= stop; ++M)
    {
        if ((*why = utq_layout(s, M, slots, l)) != nullptr) return -1;
        best = l.total > best ? l.total : best;
    }
    if (rows > stop)
    {
        if ((*why = utq_layout(s, rows, slots, l)) != nullptr) return -1;
        best = l.total > best ? l.total : best;
    }
    return best;
}
