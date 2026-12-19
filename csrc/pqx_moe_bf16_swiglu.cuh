#pragma once

// SPDX-License-Identifier: MIT
// Fused BF16 MoE activation and reduce of pqx_ext._C: three graph-capture-safe kernels around the routed-expert GEMVs
// (csrc/pqx_moe_bf16_swiglu.cu), on CUDA and ROCm.
//
//   pqx_moe_bf16_prep             x (M, H) bf16 | f16 -> x16 (M, Hi) f16, zero tail [H, Hi);
//                                 topk_ids (M, topk) i32 | i64 -> sel (M, topk) i64 local expert or -1;
//                                 topk_weights (M, topk) f32 | bf16 | f16 -> rw (M, topk) f16. One launch.
//   pqx_moe_swiglu_clamp          gate, up (rows, I) f32 | f16 | bf16 -> out (rows, I_pad) f16 | bf16:
//                                 w * (silu(clamp_max(g, L)) * clamp(u, -L, L)); L == 0: no clamp.
//                                 Optional fused down input: had128(v * f32(down_suh[sel[row]])).
//   pqx_moe_weighted_reduce_bf16  expert_out (eo_rows, >= H) f32 | f16 -> out (M, H) bf16:
//                                 bf16(unscale(sum_k w_k * y_k) + shared), slots in order 0 .. topk - 1.
//
// Contract of one element (tools/test_csrc_guards.py proves it on the host build; the kernels call the same bodies):
//   prep    x16 = fp16(clamp(f32(x), -65504, 65504)); an f16 x is copied.
//           sel = 0 <= id < global_E and 0 <= g2l[id] < local_E ? g2l[id] : -1.   rw = fp16(f32(w)).
//   swiglu  g' = L ? clamp_max(g, L) : g,  u' = L ? clamp(u, -L, L) : u   (a NaN is kept: the clamps compare bits)
//           core = w * (silu(g') * u'),  silu(g') = g' / (1 + exp(-g')),  a NaN core is stored as the canonical NaN.
//           The clamp is BEFORE silu, and a NaN gate stays NaN (fminf would make it L).
//   reduce  acc = +0; for k in 0 .. topk - 1: active(k) = sel >= 0 and (pre_weighted or rw != 0):
//           acc += pre_weighted ? y_k : rw_k * y_k;   y = scale ? clamp((acc * first) * second, -BF16_MAX, BF16_MAX) : acc;
//           out = bf16(y + f32(shared)) with one rounding. An active slot whose expert_out row is out of range gives NaN.
//
// Denormal contract. prep is integer only. reduce and the final products of swiglu use the flush-proof fp32 operations
// of csrc/pqx_bf16_math.cuh, so their bits are the IEEE-754 bits on every denormal mode. The exp of swiglu runs on
// normal values only. The fused had128 follows the device denormal mode; the host test bounds it against fp64 with the
// FTZ and DAZ bits off and on. No fp32 product is contracted into an add.
// Three parts: the host guards (torch-free, always), the entrypoint declarations (torch), and the device helpers
// (device code, and host code with -DPQX_BF16_HOST_TEST -DPQX_COMPAT_HOST_TEST in tools/test_csrc_guards.py).

#include <cstddef>
#include <cstdint>

// ---- moe swiglu guards: host only and torch-free; each check returns null when the call is valid, else the reason
constexpr int kPqxMoeThreads = 256;               // 8 warps of 32 lanes
constexpr int kPqxMoeMaxTopk = 32;
constexpr int32_t kPqxMoeMaxCols = 1 << 20;       // H, Hi, I, I_pad
constexpr int64_t kPqxMoeMaxRows = (1 << 24) - 1; // bsz, rows of B, rows of expert_out (grid.x * 256 <= UINT32_MAX)
constexpr int64_t kPqxMoeMaxStride = INT64_C(1) << 31;

enum PqxMoeDtype : int32_t { kPqxMoeF32 = 0, kPqxMoeF16 = 1, kPqxMoeBF16 = 2, kPqxMoeI32 = 3, kPqxMoeI64 = 4 };
enum PqxMoeLayout : int32_t { kPqxMoeSeparate = 0, kPqxMoeConcat = 1, kPqxMoeInterleave = 2 };

// ---- descriptors. Strides in elements. Every pointer is device memory; the launchers check the descriptors.
struct PqxMoePrepParams
{
    const void* x;  int32_t x_dtype;  int64_t x_stride;     // (bsz, H) bf16 | f16
    const void* ids; int32_t ids_dtype; int64_t ids_stride; // (bsz, topk) i32 | i64 global expert ids
    const void* w;  int32_t w_dtype;  int64_t w_stride;     // (bsz, topk) f32 | bf16 | f16 routing weights
    const int64_t* g2l; int64_t global_E; int64_t local_E;  // (global_E,) local expert id or -1
    uint16_t* x16;                                          // (bsz, Hi) f16, contiguous, 16 B aligned
    int64_t* sel;                                           // (bsz, topk) i64, contiguous
    uint16_t* rw;                                           // (bsz, topk) f16, contiguous
    int64_t bsz; int32_t H; int32_t Hi; int32_t topk;
};

struct PqxMoeSwigluParams
{
    const void* gate; const void* up; int32_t in_dtype; int32_t layout; // f32 | f16 | bf16; Separate | Concat | Interleave
    int64_t g_stride; int64_t u_stride; int32_t es;         // row strides; column step 1, or 2 when interleaved
    const void* slot_w; int32_t w_dtype;                    // nullable (rows,) f32 | f16 | bf16 pre-down weight
    float limit;                                            // swiglu_limit, finite and >= 0; 0 = no clamp
    void* out; int32_t out_dtype; int64_t out_stride;       // (rows, I_pad) f16 | bf16, 8 B aligned, stride % 4 == 0
    const int64_t* sel; const uint16_t* down_suh; int64_t local_E; // fused down input: (rows,) local id and
                                                            // (local_E, I_pad) f16 suh, contiguous
    int64_t rows; int32_t I; int32_t I_pad;
};

struct PqxMoeReduceParams
{
    const void* eo; int32_t eo_dtype; int64_t eo_stride; int64_t eo_rows; int64_t eo_cols;  // (eo_rows, eo_cols >= H) f32 | f16
    const int64_t* slot_map;                                // nullable (bsz * topk,) expert_out row of each slot
    const int64_t* sel;                                     // (bsz, topk) local expert or -1, contiguous
    const void* rw; int32_t rw_dtype; int32_t pre_weighted; // (bsz, topk) f16 | f32, contiguous; nullable if pre
    const float* scale;                                     // nullable (bsz, 2) first, second
    const void* shared; int32_t shared_dtype; int64_t shared_stride;  // nullable (bsz, H) bf16 | f32
    uint16_t* out; int64_t out_stride;                      // (bsz, H) bf16
    int64_t bsz; int32_t H; int32_t topk;
};

// ---- host descriptor guards (fail closed, named field, no device access)
struct PqxMoeSpan { uintptr_t lo; uintptr_t hi; const char* overlap; };

// Byte span of a (rows, cols) operand with a row stride; an error names the field
static inline const char* pqx_moe_span(PqxMoeSpan& s, const void* p, int64_t rows, int64_t stride, int64_t cols,
                                       int64_t esize, int64_t align, const char* null_msg, const char* align_msg,
                                       const char* overlap_msg)
{
    s.overlap = overlap_msg;
    s.lo = s.hi = reinterpret_cast<uintptr_t>(p);
    if (rows == 0 || cols == 0)
        return nullptr;
    if (p == nullptr)
        return null_msg;
    if (s.lo % static_cast<uintptr_t>(align) != 0u)
        return align_msg;
    const uint64_t bytes = (static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(stride) + static_cast<uint64_t>(cols)) *
                           static_cast<uint64_t>(esize);   // rows <= 2^29, stride <= 2^31, esize <= 8: < 2^64
    if (bytes > UINTPTR_MAX - s.lo)
        return overlap_msg;
    s.hi = s.lo + static_cast<uintptr_t>(bytes);
    return nullptr;
}

// Every written span is disjoint from every other span
static inline const char* pqx_moe_disjoint(const PqxMoeSpan* w, int nw, const PqxMoeSpan* r, int nr)
{
    for (int i = 0; i < nw; ++i)
    {
        if (w[i].lo == w[i].hi)
            continue;
        for (int j = 0; j < nw + nr; ++j)
        {
            const PqxMoeSpan& o = j < nw ? w[j] : r[j - nw];
            if (j != i && o.lo != o.hi && w[i].lo < o.hi && o.lo < w[i].hi)
                return w[i].overlap;
        }
    }
    return nullptr;
}

static inline int64_t pqx_moe_esize(int32_t dtype)
{
    return dtype == kPqxMoeF32 || dtype == kPqxMoeI32 ? 4 : dtype == kPqxMoeI64 ? 8 : 2;
}

static inline const char* pqx_moe_bf16_prep_check(const PqxMoePrepParams& p)
{
    if (p.bsz < 0 || p.bsz > kPqxMoeMaxRows) return "bsz must be in [0, 2^24 - 1]";
    if (p.H <= 0 || p.H > kPqxMoeMaxCols) return "H must be in [1, 2^20]";
    if (p.Hi < p.H || p.Hi % 128 != 0 || p.Hi > kPqxMoeMaxCols) return "Hi must be a multiple of 128 in [H, 2^20]";
    if (p.topk < 1 || p.topk > kPqxMoeMaxTopk) return "topk must be in [1, 32]";
    if (p.global_E <= 0 || p.global_E > kPqxMoeMaxRows) return "global_E must be in [1, 2^24 - 1]";
    if (p.local_E <= 0 || p.local_E > p.global_E) return "local_E must be in [1, global_E]";
    if (p.x_dtype != kPqxMoeBF16 && p.x_dtype != kPqxMoeF16) return "x_dtype must be bf16 or f16";
    if (p.ids_dtype != kPqxMoeI32 && p.ids_dtype != kPqxMoeI64) return "ids_dtype must be i32 or i64";
    if (p.w_dtype != kPqxMoeF32 && p.w_dtype != kPqxMoeBF16 && p.w_dtype != kPqxMoeF16) return "w_dtype must be f32, bf16 or f16";
    if (p.x_stride < p.H || p.x_stride > kPqxMoeMaxStride) return "x_stride must be in [H, 2^31]";
    if (p.ids_stride < p.topk || p.ids_stride > kPqxMoeMaxStride) return "ids_stride must be in [topk, 2^31]";
    if (p.w_stride < p.topk || p.w_stride > kPqxMoeMaxStride) return "w_stride must be in [topk, 2^31]";
    PqxMoeSpan w[3], r[4];
    const char* e = nullptr;
    if ((e = pqx_moe_span(w[0], p.x16, p.bsz, p.Hi, p.Hi, 2, 16, "x16 is null", "x16 must be 16 B aligned", "x16 overlaps another operand")) ||
        (e = pqx_moe_span(w[1], p.sel, p.bsz, p.topk, p.topk, 8, 8, "sel is null", "sel must be 8 B aligned", "sel overlaps another operand")) ||
        (e = pqx_moe_span(w[2], p.rw, p.bsz, p.topk, p.topk, 2, 2, "rw is null", "rw must be 2 B aligned", "rw overlaps another operand")) ||
        (e = pqx_moe_span(r[0], p.x, p.bsz, p.x_stride, p.H, 2, 2, "x is null", "x must be 2 B aligned", "x")) ||
        (e = pqx_moe_span(r[1], p.ids, p.bsz, p.ids_stride, p.topk, pqx_moe_esize(p.ids_dtype), pqx_moe_esize(p.ids_dtype),
                          "ids is null", "ids must be aligned to its dtype", "ids")) ||
        (e = pqx_moe_span(r[2], p.w, p.bsz, p.w_stride, p.topk, pqx_moe_esize(p.w_dtype), pqx_moe_esize(p.w_dtype),
                          "w is null", "w must be aligned to its dtype", "w")) ||
        (e = pqx_moe_span(r[3], p.g2l, 1, p.global_E, p.global_E, 8, 8, "g2l is null", "g2l must be 8 B aligned", "g2l")))
        return e;
    return pqx_moe_disjoint(w, 3, r, 4);
}

// Fills layout, gate, up, strides and es of B from one input layout. Returns nullptr on valid setup or a named
// refusal string. Separate: gate and up are two (rows, I) operands with row stride >= I; concat: [gate | up] in one
// (rows, 2 I) operand with row stride >= 2 I; interleave: g0 u0 g1 u1 ... in (rows, 2 I) with row stride >= 2 I.
// Never performs pointer arithmetic on a null base (empty rows == 0 leaves gate = up = nullptr).
static inline const char* pqx_moe_swiglu_set_input(PqxMoeSwigluParams& p, int32_t layout, const void* base,
                                                   const void* up, int64_t stride)
{
    p.layout = layout;
    p.gate = base;
    p.up = nullptr;
    p.g_stride = p.u_stride = stride;
    p.es = layout == kPqxMoeInterleave ? 2 : 1;
    if (layout != kPqxMoeSeparate && layout != kPqxMoeConcat && layout != kPqxMoeInterleave)
        return "layout must be separate, concat or interleave";
    if (p.I <= 0 || p.I > kPqxMoeMaxCols)
        return "I must be in [1, 2^20]";
    if (p.in_dtype != kPqxMoeF32 && p.in_dtype != kPqxMoeF16 && p.in_dtype != kPqxMoeBF16)
        return "in_dtype must be f32, f16 or bf16";
    const int64_t min_stride = layout == kPqxMoeSeparate ? static_cast<int64_t>(p.I) : static_cast<int64_t>(p.I) * 2;
    if (stride < min_stride || stride > kPqxMoeMaxStride)
        return "stride must cover layout width and be at most 2^31";
    if (layout == kPqxMoeSeparate)
    {
        p.up = up;
        return nullptr;
    }
    if (up != nullptr)
        return "up must be null for packed layout";
    if (base == nullptr)
        return nullptr;
    const uint64_t es = static_cast<uint64_t>(pqx_moe_esize(p.in_dtype));
    const uint64_t off = (layout == kPqxMoeConcat ? static_cast<uint64_t>(p.I) : 1ull) * es;
    if (off > UINTPTR_MAX - reinterpret_cast<uintptr_t>(base))
        return "up address overflows pointer range";
    p.up = static_cast<const char*>(base) + off;
    return nullptr;
}

static inline const char* pqx_moe_swiglu_clamp_check(const PqxMoeSwigluParams& p)
{
    if (p.rows < 0 || p.rows > kPqxMoeMaxRows) return "rows must be in [0, 2^24 - 1]";
    if (p.I <= 0 || p.I > kPqxMoeMaxCols) return "I must be in [1, 2^20]";
    if (p.I_pad < p.I || p.I_pad % 128 != 0 || p.I_pad > kPqxMoeMaxCols) return "I_pad must be a multiple of 128 in [I, 2^20]";
    if (p.in_dtype != kPqxMoeF32 && p.in_dtype != kPqxMoeF16 && p.in_dtype != kPqxMoeBF16) return "in_dtype must be f32, f16 or bf16";
    if (p.layout != kPqxMoeSeparate && p.layout != kPqxMoeConcat && p.layout != kPqxMoeInterleave)
        return "layout must be separate, concat or interleave";
    if (p.out_dtype != kPqxMoeF16 && p.out_dtype != kPqxMoeBF16) return "out_dtype must be f16 or bf16";
    if (p.slot_w != nullptr && p.w_dtype != kPqxMoeF32 && p.w_dtype != kPqxMoeF16 && p.w_dtype != kPqxMoeBF16)
        return "w_dtype must be f32, f16 or bf16";
    uint32_t lb;
    __builtin_memcpy(&lb, &p.limit, sizeof(lb));
    if ((lb & 0x7F800000u) == 0x7F800000u || (lb > 0x80000000u)) return "limit must be finite and >= 0";
    const int32_t want_es = p.layout == kPqxMoeInterleave ? 2 : 1;
    if (p.es != want_es) return "es must match layout";
    const int64_t min_stride = p.layout == kPqxMoeSeparate ? static_cast<int64_t>(p.I) : static_cast<int64_t>(p.I) * 2;
    if (p.g_stride < min_stride || p.g_stride > kPqxMoeMaxStride) return "g_stride must cover layout width and be at most 2^31";
    if (p.u_stride < min_stride || p.u_stride > kPqxMoeMaxStride) return "u_stride must cover layout width and be at most 2^31";
    if (p.layout != kPqxMoeSeparate && p.g_stride != p.u_stride) return "packed layout requires g_stride == u_stride";
    if (p.out_stride < p.I_pad || p.out_stride % 4 != 0 || p.out_stride > kPqxMoeMaxStride)
        return "out_stride must be a multiple of 4 in [I_pad, 2^31]";
    const bool had = p.down_suh != nullptr;
    if (!had && p.sel != nullptr) return "sel is given without down_suh";
    if (had && (p.local_E <= 0 || p.local_E > kPqxMoeMaxRows)) return "local_E must be in [1, 2^24 - 1] with down_suh";
    const int64_t ie = pqx_moe_esize(p.in_dtype), we = pqx_moe_esize(p.w_dtype);
    const int64_t span = static_cast<int64_t>(p.I - 1) * p.es + 1;
    PqxMoeSpan w[1], r[5];
    const char* e = nullptr;
    if ((e = pqx_moe_span(w[0], p.out, p.rows, p.out_stride, p.I_pad, 2, 8, "out is null", "out must be 8 B aligned", "out overlaps another operand")) ||
        (e = pqx_moe_span(r[0], p.gate, p.rows, p.g_stride, span, ie, ie, "gate is null", "gate must be aligned to its dtype", "gate")) ||
        (e = pqx_moe_span(r[1], p.up, p.rows, p.u_stride, span, ie, ie, "up is null", "up must be aligned to its dtype", "up")) ||
        (e = pqx_moe_span(r[2], p.slot_w, p.slot_w ? p.rows : 0, 1, 1, we, we, "slot_w is null", "slot_w must be aligned to its dtype", "slot_w")) ||
        (e = pqx_moe_span(r[3], p.sel, had ? p.rows : 0, 1, 1, 8, 8, "sel is null", "sel must be 8 B aligned", "sel")) ||
        (e = pqx_moe_span(r[4], p.down_suh, had ? p.local_E : 0, p.I_pad, p.I_pad, 2, 8, "down_suh is null", "down_suh must be 8 B aligned", "down_suh")))
        return e;
    if (p.layout != kPqxMoeSeparate && p.rows > 0)
    {
        const uint64_t off = (p.layout == kPqxMoeConcat ? static_cast<uint64_t>(p.I) : 1ull) * static_cast<uint64_t>(ie);
        if (off > UINTPTR_MAX - r[0].lo || r[1].lo != r[0].lo + static_cast<uintptr_t>(off))
            return "up pointer does not match packed layout";
    }
    return pqx_moe_disjoint(w, 1, r, 5);
}

static inline const char* pqx_moe_weighted_reduce_bf16_check(const PqxMoeReduceParams& p)
{
    if (p.bsz < 0 || p.bsz > kPqxMoeMaxRows) return "bsz must be in [0, 2^24 - 1]";
    if (p.H <= 0 || p.H > kPqxMoeMaxCols) return "H must be in [1, 2^20]";
    if (p.topk < 1 || p.topk > kPqxMoeMaxTopk) return "topk must be in [1, 32]";
    if (p.eo_dtype != kPqxMoeF32 && p.eo_dtype != kPqxMoeF16) return "eo_dtype must be f32 or f16";
    if (p.eo_rows < 0 || p.eo_rows > kPqxMoeMaxRows * kPqxMoeMaxTopk) return "eo_rows must be in [0, (2^24 - 1) * 32]";
    if (p.slot_map == nullptr && p.eo_rows < p.bsz * p.topk) return "eo_rows must be at least bsz * topk without slot_map";
    if (p.eo_stride < p.H || p.eo_stride > kPqxMoeMaxStride) return "eo_stride must be in [H, 2^31]";
    if (p.eo_cols < p.H || p.eo_cols > p.eo_stride) return "eo_cols must be in [H, eo_stride]";
    if (p.pre_weighted != 0 && p.pre_weighted != 1) return "pre_weighted must be 0 or 1";
    if (!p.pre_weighted && p.rw == nullptr && p.bsz > 0) return "rw is required unless pre_weighted";
    if (p.rw != nullptr && p.rw_dtype != kPqxMoeF16 && p.rw_dtype != kPqxMoeF32) return "rw_dtype must be f16 or f32";
    if (p.shared != nullptr && p.shared_dtype != kPqxMoeBF16 && p.shared_dtype != kPqxMoeF32) return "shared_dtype must be bf16 or f32";
    if (p.shared != nullptr && (p.shared_stride < p.H || p.shared_stride > kPqxMoeMaxStride)) return "shared_stride must be in [H, 2^31]";
    if (p.out_stride < p.H || p.out_stride > kPqxMoeMaxStride) return "out_stride must be in [H, 2^31]";
    const int64_t slots = p.bsz * p.topk, ee = pqx_moe_esize(p.eo_dtype), re = pqx_moe_esize(p.rw_dtype);
    const int64_t se = pqx_moe_esize(p.shared_dtype);
    PqxMoeSpan w[1], r[6];
    const char* e = nullptr;
    if ((e = pqx_moe_span(w[0], p.out, p.bsz, p.out_stride, p.H, 2, 2, "out is null", "out must be 2 B aligned", "out overlaps another operand")) ||
        (e = pqx_moe_span(r[0], p.eo, p.bsz ? p.eo_rows : 0, p.eo_stride, p.eo_cols, ee, ee, "eo is null", "eo must be aligned to its dtype", "eo")) ||
        (e = pqx_moe_span(r[1], p.slot_map, p.slot_map ? slots : 0, 1, 1, 8, 8, "slot_map is null", "slot_map must be 8 B aligned", "slot_map")) ||
        (e = pqx_moe_span(r[2], p.sel, slots, 1, 1, 8, 8, "sel is null", "sel must be 8 B aligned", "sel")) ||
        (e = pqx_moe_span(r[3], p.rw, p.rw ? slots : 0, 1, 1, re, re, "rw is null", "rw must be aligned to its dtype", "rw")) ||
        (e = pqx_moe_span(r[4], p.scale, p.scale ? p.bsz : 0, 2, 2, 4, 4, "scale is null", "scale must be 4 B aligned", "scale")) ||
        (e = pqx_moe_span(r[5], p.shared, p.shared ? p.bsz : 0, p.shared_stride, p.H, se, se, "shared is null", "shared must be aligned to its dtype", "shared")))
        return e;
    return pqx_moe_disjoint(w, 1, r, 6);
}

// An omitted output is allocated only outside graph capture: the refusal when it would be allocated while capturing
static inline const char* pqx_moe_capture_check(bool given, bool capturing, const char* refusal)
{
    return !given && capturing ? refusal : nullptr;
}

// I_pad of a call: the given value, or I rounded up to 128; -1 when it does not fit 2^20
static inline int64_t pqx_moe_pad128(int64_t n) { return n > 0 && n <= kPqxMoeMaxCols ? (n + 127) / 128 * 128 : -1; }
// ---- end of moe swiglu guards

#if !defined(PQX_BF16_HOST_TEST)
#include <string>
#include <tuple>
#include <ATen/Tensor.h>

// Entrypoints (csrc/pqx_moe_bf16_swiglu.cu). None synchronizes. Each allocates only the outputs that the caller does not
// give, and refuses to allocate under graph capture. Every tensor is checked before a launch.
std::tuple<at::Tensor, at::Tensor, at::Tensor> pqx_moe_bf16_prep(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& g2l,
    int64_t local_E,
    int64_t Hi,
    const c10::optional<at::Tensor>& out_x16,
    const c10::optional<at::Tensor>& out_sel,
    const c10::optional<at::Tensor>& out_rw);

at::Tensor pqx_moe_swiglu_clamp(
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& up,
    const std::string& layout,
    double limit,
    const c10::optional<at::Tensor>& slot_w,
    const c10::optional<at::Tensor>& sel,
    const c10::optional<at::Tensor>& down_suh,
    int64_t I_pad,
    const std::string& out_dtype,
    const c10::optional<at::Tensor>& out);

at::Tensor pqx_moe_weighted_reduce_bf16(
    const at::Tensor& expert_out,
    const at::Tensor& sel,
    const c10::optional<at::Tensor>& rw,
    const c10::optional<at::Tensor>& slot_map,
    bool pre_weighted,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& shared,
    int64_t H,
    const c10::optional<at::Tensor>& out);
#endif

// ---- moe swiglu device helpers: device code, and host code in the test
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__) || defined(PQX_BF16_HOST_TEST)
#include "pqx_bf16_math.cuh"

#if defined(PQX_BF16_HOST_TEST)
    #define PQX_MOE_UNROLL
#else
    #define PQX_MOE_UNROLL _Pragma("unroll")
#endif

#if defined(__clang__) && defined(__HIP__)
#pragma clang fp contract(off)
#endif

struct alignas(16) PqxMoeU4 { uint32_t w[4]; };
struct alignas(8) PqxMoeU2 { uint32_t w[2]; };

// The scalar operations that csrc/pqx_bf16_math.cuh does not have: a - b, and torch.clamp(v, max=hi)
PQX_BF16_FN float pqx_moe_fsub_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

// torch.clamp(v, max=hi) that keeps a NaN v (never fminf, which returns hi for a NaN v)
PQX_BF16_FN float pqx_moe_fclamp_max_nan(float v, float hi)
{
    const uint32_t u = pqx_bf16_fbits(v);
    return !pqx_bf16_fnan(u) && pqx_bf16_flt(pqx_bf16_fbits(hi), u) ? hi : v;
}

// pqx_bf16_unscale_one before its bf16 store: clamp((y * first) * second, -BF16_MAX, BF16_MAX)
PQX_BF16_FN float pqx_moe_unscale(float y, float first, float second)
{
    return pqx_fclamp_nan(pqx_bf16_fmul(pqx_bf16_fmul(y, first), second), pqx_bf16_ffrom(0xFF7F0000u),
                              pqx_bf16_ffrom(0x7F7F0000u));
}

// ---- SwiGLU core (B). exp(t) for t >= -24 ln 2: Cody-Waite reduction t = n ln2 + r, |r| <= ln2 / 2, Taylor degree 7
// of exp(r) in Horner form, then the exact product by 2^n in two halves. Every operand and result is a normal number
// (t >= -16.64 gives exp(t) >= 2^-24), so a flushing build gives the IEEE bits.
constexpr uint32_t kPqxMoeExpMaxBits = 0x42B17217u;    // largest fp32 t whose exp(t) rounds below FLT_MAX: 88.72283
constexpr uint32_t kPqxMoeSigOneBits = 0x41851592u;    // first fp32 >= 24 ln 2 = 16.6355323: fp32(1 + exp(-g)) == 1
constexpr float kPqxMoeLog2e = 1.44269502162933349609375f;   // 0x3FB8AA3B
constexpr float kPqxMoeLn2Hi = 0.693359375f;                 // 355 / 512: n * kPqxMoeLn2Hi is exact for |n| <= 2^15
constexpr float kPqxMoeLn2Lo = -2.12194440e-4f;              // fp32(ln 2 - kPqxMoeLn2Hi)
constexpr float kPqxMoeShifter = 12582912.0f;                // 1.5 * 2^23: x + shifter rounds x to an integer
constexpr uint32_t kPqxMoeQNaN = 0x7FC00000u;

PQX_BF16_FN float pqx_moe_exp(float t)   // t >= -24 ln 2, not NaN
{
    if (pqx_bf16_flt(kPqxMoeExpMaxBits, pqx_bf16_fbits(t)))
        return pqx_bf16_ffrom(0x7F800000u);
    const float kf = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(t, kPqxMoeLog2e), kPqxMoeShifter);
    const int32_t n = static_cast<int32_t>(pqx_bf16_fbits(kf)) - static_cast<int32_t>(pqx_bf16_fbits(kPqxMoeShifter));
    const float nf = pqx_moe_fsub_hw(kf, kPqxMoeShifter);
    const float r = pqx_moe_fsub_hw(pqx_moe_fsub_hw(t, pqx_bf16_fmul_hw(nf, kPqxMoeLn2Hi)), pqx_bf16_fmul_hw(nf, kPqxMoeLn2Lo));
    float p = 1.98412701e-4f;                                   // 1 / 7!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.38888892e-3f); // 1 / 6!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 8.33333377e-3f); // 1 / 5!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 4.16666679e-2f); // 1 / 4!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.66666672e-1f); // 1 / 3!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 0.5f);
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.0f);
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.0f);
    const int32_t n1 = n >> 1, n2 = n - n1;                     // n in [-24, 128]: both halves in [-12, 64]
    return pqx_bf16_fmul_hw(pqx_bf16_fmul_hw(p, pqx_bf16_ffrom(static_cast<uint32_t>(n1 + 127) << 23)),
                           pqx_bf16_ffrom(static_cast<uint32_t>(n2 + 127) << 23));
}

// silu(g) = g / (1 + exp(-g)) as torch writes it; g not NaN. g >= 24 ln 2 gives g (fp32(1 + exp(-g)) == 1);
// g = -Inf gives -Inf / Inf = NaN as torch does; exp(-g) = Inf (g < -88.72) gives -0.
PQX_BF16_FN float pqx_moe_silu(float g)
{
    if (!pqx_bf16_flt(pqx_bf16_fbits(g), kPqxMoeSigOneBits))
        return g;
    return pqx_bf16_fdiv(g, pqx_bf16_fadd_hw(1.0f, pqx_moe_exp(-g)));
}

// One element of B: w * (silu(g') * u'), limit finite and >= 0 (0: no clamp), a NaN result made canonical
PQX_BF16_FN float pqx_moe_swiglu_one(float g, float u, float limit, float w)
{
    if (!pqx_bf16_fzero(pqx_bf16_fbits(limit)))
    {
        g = pqx_moe_fclamp_max_nan(g, limit);
        u = pqx_fclamp_nan(u, -limit, limit);
    }
    const float s = pqx_bf16_fnan(pqx_bf16_fbits(g)) ? g : pqx_moe_silu(g);
    const float v = pqx_bf16_fmul(w, pqx_bf16_fmul(s, u));
    return pqx_bf16_fnan(pqx_bf16_fbits(v)) ? pqx_bf16_ffrom(kPqxMoeQNaN) : v;
}

// ---- per-thread bodies (the kernels and the host emulation call these)
PQX_BF16_FN float pqx_moe_load(const void* p, int64_t i, int32_t dtype)
{
    if (dtype == kPqxMoeF32)
        return static_cast<const float*>(p)[i];
    const uint16_t h = static_cast<const uint16_t*>(p)[i];
    return dtype == kPqxMoeF16 ? pqx_f16_to_f32(h) : pqx_bf16_to_f32(h);
}

// A: the slot k of one row
PQX_BF16_FN void pqx_moe_prep_slot(const PqxMoePrepParams& p, int64_t row, int32_t k)
{
    const int64_t i = row * p.ids_stride + k;
    const int64_t id = p.ids_dtype == kPqxMoeI64 ? static_cast<const int64_t*>(p.ids)[i]
                                                 : static_cast<int64_t>(static_cast<const int32_t*>(p.ids)[i]);
    int64_t local = -1;
    if (id >= 0 && id < p.global_E)
    {
        const int64_t l = p.g2l[id];
        local = l >= 0 && l < p.local_E ? l : -1;
    }
    p.sel[row * p.topk + k] = local;
    p.rw[row * p.topk + k] = pqx_f32_to_f16(pqx_moe_load(p.w, row * p.w_stride + k, p.w_dtype));
}

// A: columns 8 c .. 8 c + 7 of one row; zero from H on
PQX_BF16_FN void pqx_moe_prep_chunk(const PqxMoePrepParams& p, int64_t row, int32_t c)
{
    const int32_t col = c * 8;
    const uint16_t* xr = static_cast<const uint16_t*>(p.x) + row * p.x_stride;
    const bool bf16 = p.x_dtype == kPqxMoeBF16;
    uint16_t h[8];
    if (col + 8 <= p.H && (reinterpret_cast<uintptr_t>(xr + col) & 15u) == 0u)
    {
        const PqxMoeU4 v = *reinterpret_cast<const PqxMoeU4*>(xr + col);
        PQX_MOE_UNROLL
        for (int j = 0; j < 8; ++j)
            h[j] = static_cast<uint16_t>(v.w[j >> 1] >> (16 * (j & 1)));
    }
    else
    {
        PQX_MOE_UNROLL
        for (int j = 0; j < 8; ++j)
            h[j] = col + j < p.H ? xr[col + j] : static_cast<uint16_t>(0);
    }
    PqxMoeU4 o;
    PQX_MOE_UNROLL
    for (int j = 0; j < 8; j += 2)
    {
        const uint32_t lo = col + j < p.H ? (bf16 ? pqx_bf16_to_f16_clamp(h[j]) : h[j]) : 0u;
        const uint32_t hi = col + j + 1 < p.H ? (bf16 ? pqx_bf16_to_f16_clamp(h[j + 1]) : h[j + 1]) : 0u;
        o.w[j >> 1] = lo | (hi << 16);
    }
    *reinterpret_cast<PqxMoeU4*>(p.x16 + row * p.Hi + col) = o;
}

// B: core values of columns col .. col + 3 of one row (0 from I on)
PQX_BF16_FN void pqx_moe_swiglu_core4(const PqxMoeSwigluParams& p, int64_t row, int32_t col, float (&a)[4])
{
    const float w = p.slot_w == nullptr ? 1.0f : pqx_moe_load(p.slot_w, row, p.w_dtype);
    PQX_MOE_UNROLL
    for (int j = 0; j < 4; ++j)
    {
        a[j] = 0.0f;
        if (col + j < p.I)
        {
            const int64_t i = static_cast<int64_t>(col + j) * p.es;
            a[j] = pqx_moe_swiglu_one(pqx_moe_load(p.gate, row * p.g_stride + i, p.in_dtype),
                                      pqx_moe_load(p.up, row * p.u_stride + i, p.in_dtype), p.limit, w);
        }
    }
}

// B fused down input: a *= f32(suh[col .. col + 3])
PQX_BF16_FN void pqx_moe_suh4(const PqxMoeSwigluParams& p, int64_t local, int32_t col, float (&a)[4])
{
    const uint16_t* suh = p.down_suh + local * static_cast<int64_t>(p.I_pad);
    PQX_MOE_UNROLL
    for (int j = 0; j < 4; ++j)
        a[j] = pqx_bf16_fmul_hw(a[j], pqx_f16_to_f32(suh[col + j]));
}

PQX_BF16_FN void pqx_moe_store4(const PqxMoeSwigluParams& p, int64_t row, int32_t col, const float (&a)[4])
{
    const bool f16 = p.out_dtype == kPqxMoeF16;
    PqxMoeU2 o;
    PQX_MOE_UNROLL
    for (int j = 0; j < 4; j += 2)
    {
        const uint32_t lo = f16 ? pqx_f32_to_f16(a[j]) : pqx_f32_to_bf16(a[j]);
        const uint32_t hi = f16 ? pqx_f32_to_f16(a[j + 1]) : pqx_f32_to_bf16(a[j + 1]);
        o.w[j >> 1] = lo | (hi << 16);
    }
    *reinterpret_cast<PqxMoeU2*>(static_cast<uint16_t*>(p.out) + row * p.out_stride + col) = o;
}

// had128 of one lane after its local stage: the lower lane of each xor pair takes a + b, the upper b - a
// (exl3_gemv_fp32.cu shuffle_had_f4x32), then one fp32 product by fp32(1 / sqrt(128))
constexpr float kPqxMoeRScale = 0.088388347648f;

PQX_BF16_FN void pqx_moe_had_local(float (&v)[4])
{
    const float s0 = pqx_bf16_fadd_hw(v[0], v[1]), d0 = pqx_moe_fsub_hw(v[0], v[1]);
    const float s1 = pqx_bf16_fadd_hw(v[2], v[3]), d1 = pqx_moe_fsub_hw(v[2], v[3]);
    v[0] = pqx_bf16_fadd_hw(s0, s1); v[1] = pqx_bf16_fadd_hw(d0, d1);
    v[2] = pqx_moe_fsub_hw(s0, s1); v[3] = pqx_moe_fsub_hw(d0, d1);
}

PQX_BF16_FN float pqx_moe_had_pair(float mine, float other, bool upper)
{
    return upper ? pqx_moe_fsub_hw(other, mine) : pqx_bf16_fadd_hw(mine, other);
}

// C: row of expert_out and weight of the slot k of one row. -1: inactive; -2: active with an out-of-range row
// (the output column is the canonical NaN, never an out-of-bounds read).
PQX_BF16_FN void pqx_moe_reduce_stage(const PqxMoeReduceParams& p, int64_t row, int32_t k, int64_t& r, float& w)
{
    const int64_t s = row * p.topk + k;
    w = p.pre_weighted ? 1.0f : pqx_moe_load(p.rw, s, p.rw_dtype);
    const bool active = p.sel[s] >= 0 && (p.pre_weighted || !pqx_bf16_fzero(pqx_bf16_fbits(w)));
    const int64_t m = p.slot_map == nullptr ? s : p.slot_map[s];
    r = !active ? -1 : m >= 0 && m < p.eo_rows ? m : -2;
}

PQX_BF16_FN uint16_t pqx_moe_reduce_elem(const PqxMoeReduceParams& p, int64_t row, int32_t col, const int64_t* r,
                                        const float* w)
{
    float acc = 0.0f;
    bool poison = false;
    for (int k = 0; k < p.topk; ++k)
    {
        if (r[k] == -1)
            continue;
        if (r[k] < 0)
        {
            poison = true;
            continue;
        }
        const float y = pqx_moe_load(p.eo, r[k] * p.eo_stride + col, p.eo_dtype);
        acc = pqx_bf16_fadd(acc, p.pre_weighted ? y : pqx_bf16_fmul(w[k], y));
    }
    float v = p.scale == nullptr ? acc : pqx_moe_unscale(acc, p.scale[2 * row], p.scale[2 * row + 1]);
    if (p.shared != nullptr)
        v = pqx_bf16_fadd(v, pqx_moe_load(p.shared, row * p.shared_stride + col, p.shared_dtype));
    return pqx_f32_to_bf16(poison ? pqx_bf16_ffrom(kPqxMoeQNaN) : v);
}

#if defined(PQX_BF16_HOST_TEST)
// ---- host emulation of the three grids: the same bodies in the kernels' block and lane order
static inline const char* pqx_moe_bf16_prep_host(const PqxMoePrepParams& p)
{
    if (const char* why = pqx_moe_bf16_prep_check(p))
        return why;
    for (int64_t row = 0; row < p.bsz; ++row)
        for (int t = 0; t < kPqxMoeThreads; ++t)
        {
            if (t < p.topk)
                pqx_moe_prep_slot(p, row, t);
            for (int32_t c = t; c < p.Hi / 8; c += kPqxMoeThreads)
                pqx_moe_prep_chunk(p, row, c);
        }
    return nullptr;
}

static inline const char* pqx_moe_swiglu_clamp_host(const PqxMoeSwigluParams& p)
{
    if (const char* why = pqx_moe_swiglu_clamp_check(p))
        return why;
    for (int64_t row = 0; row < p.rows; ++row)
        for (int32_t chunk = 0; chunk < p.I_pad / 128; ++chunk)
        {
            float v[32][4];
            const int64_t local = p.down_suh ? p.sel[row] : 0;
            const bool active = local >= 0 && local < p.local_E;
            for (int lane = 0; lane < 32; ++lane)
            {
                const int32_t col = chunk * 128 + lane * 4;
                if (p.down_suh && !active)
                {
                    v[lane][0] = v[lane][1] = v[lane][2] = v[lane][3] = 0.0f;
                    continue;
                }
                pqx_moe_swiglu_core4(p, row, col, v[lane]);
                if (p.down_suh)
                {
                    pqx_moe_suh4(p, local, col, v[lane]);
                    pqx_moe_had_local(v[lane]);
                }
            }
            if (p.down_suh && active)
            {
                for (int i = 1; i < 32; i <<= 1)
                {
                    float o[32][4];
                    __builtin_memcpy(o, v, sizeof(o));
                    for (int lane = 0; lane < 32; ++lane)
                        for (int j = 0; j < 4; ++j)
                            v[lane][j] = pqx_moe_had_pair(o[lane][j], o[lane ^ i][j], (lane & i) != 0);
                }
                for (int lane = 0; lane < 32; ++lane)
                    for (int j = 0; j < 4; ++j)
                        v[lane][j] = pqx_bf16_fmul_hw(v[lane][j], kPqxMoeRScale);
            }
            for (int lane = 0; lane < 32; ++lane)
                pqx_moe_store4(p, row, chunk * 128 + lane * 4, v[lane]);
        }
    return nullptr;
}

static inline const char* pqx_moe_weighted_reduce_bf16_host(const PqxMoeReduceParams& p)
{
    if (const char* why = pqx_moe_weighted_reduce_bf16_check(p))
        return why;
    for (int64_t row = 0; row < p.bsz; ++row)
    {
        int64_t r[kPqxMoeMaxTopk];
        float w[kPqxMoeMaxTopk];
        for (int k = 0; k < p.topk; ++k)
            pqx_moe_reduce_stage(p, row, k, r[k], w[k]);
        for (int32_t col = 0; col < p.H; ++col)
            p.out[row * p.out_stride + col] = pqx_moe_reduce_elem(p, row, col, r, w);
    }
    return nullptr;
}
#else
// Launchers in csrc/pqx_moe_bf16_swiglu.cu. Each checks its descriptor, launches on stream, never synchronizes and
// returns null, or the reason it refused, or the launch error string.
const char* pqx_moe_bf16_prep_launch(const PqxMoePrepParams& p, cudaStream_t stream);
const char* pqx_moe_swiglu_clamp_launch(const PqxMoeSwigluParams& p, cudaStream_t stream);
const char* pqx_moe_weighted_reduce_bf16_launch(const PqxMoeReduceParams& p, cudaStream_t stream);
#endif
#endif
