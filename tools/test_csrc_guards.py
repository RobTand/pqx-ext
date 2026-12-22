#!/usr/bin/env python3
"""Host tests of the csrc/ guards of issues #1, #6, #7, #8, #9, #11 and #12 (not part of the package; needs g++ and
setuptools).
Each harness compiles a slice of the real source, so the test tracks the code it guards:
  #6  the weight_ranges_ merge and the out-overlap check of OptionBMoePlan, after hipify's literal std max/min
      rewrite, against HIP's int-only host max/min, at 64-bit addresses;
  #1  the reconstruct_slice index-count checks of csrc/bindings.cpp at 2^31 - 1, 2^31 and 2^31 + 1, and the two
      signed 32-bit index expressions of the vendored reconstruct_tile at the largest admitted coordinates;
  #7  the OptionBMoePlan act_limit guards and every float argument of the eight _C entrypoints bound through
      finite_args<>, whose stubs are made from the real vendored declarations; -O3 must refuse each non-finite
      value, and an -Ofast control of finite_args<> must not;
  #9  the ExtRatesPlan max_rows range (0 is reconstruct-only), and the serving scratch block of ext_rates_host.cu with
      a stub buffer: layout, sharing and growth per (device, stream), isolation, release with the last plan, capture
      refusals, a failed growth, and 8 threads;
  #8  the rdna_moe guards of csrc/bindings.cpp (ROCm only): the shape and rate bounds against the vendored
      exl3_rocm_moe_decode_fits (a positive control) and the vendored int32 trellis index of the dot core, the scalar
      arguments (with an -Ofast control), the overlap of written and read tensors at 64-bit addresses, checked
      prewarm publication (with an allocation-failure control), and the USE_ROCM scope of the three bindings;
  #11 the build_tasks run grouping of the vendored ngram.cu as setup.py stages it for ROCm, after hipify, against
      HIP's int-only host min, at 1 to SIZE_MAX / 16 runs; the unstaged source is the control;
  #12 the OptionBMoePlan swiglu_softcap limits, checked after the fp32 cast against FLT_MIN;
  bf16 the fused BF16 helpers (csrc/pqx_bf16_fused.cuh, compiled whole): the host guards of the three entrypoints,
      including 64-bit overflow and overlap, and the int offsets of the vendored exl3_gemm trellis index at the
      largest admitted shapes; the suh and svh that every leaf needs; the exl3_gemm device bound; the per-device
      order of the ROCm calls (cold, eager, capture, a launch that throws); the scalar math against IEEE-754 oracles
      of the compiler, with the x86 FTZ and DAZ bits off and on (a positive control proves the second arm flushes);
      and the USE_ROCM-free scope of their bindings;
  bf16_epi the stacked BF16 kernels (csrc/pqx_gemv_bf16_epilogue.cuh, compiled whole): the host guards, the split-K
      chooser and workspace size, the split-K store coverage; the MAGIC_U / MAGIC_F weight decode on every 16-bit window,
      the trellis windows of k2 = 3..12 against a bit ring and the exl3_dq.cuh formulas, and the kernels' block schedule
      (direct and split-K) emulated with the header's device helpers against an fp64 pipeline, with the FTZ and DAZ bits
      off and on; each with a RED control that must fail.
  moe_swiglu the fused BF16 MoE activation and reduce (csrc/pqx_moe_bf16_swiglu.cuh, compiled whole, with the test
      tools/test_moe_bf16_swiglu.cpp): the descriptor guards by name, the three grids emulated with the header's device
      helpers against fp64 and IEEE oracles, the overflow bound of the fused had128, the deterministic subnormal had128
      case, and the entrypoint policy, with the FTZ and DAZ bits off and on; each with a RED control that must fail.
Usage: python -I -B tools/test_csrc_guards.py [--root REPO]. Exit 0 when every case passes."""
import argparse
import importlib.util
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FINITE_ROSTER = {   # issue #7: entrypoint -> the float arguments the issue names (every float argument is checked)
    "exl3_moe": ("act_limit", "act_limit2"), "exl3_moe_coop": ("act_limit", "act_limit2"), "had_r_128": ("scale",),
    "had_r_128_batch": ("scale",), "had_r_128_quant_int8": ("scale",), "act_mul_had_r_128_quant_int8": ("act_limit", "scale"),
    "had_r_128_dequant_int32": ("w_scale",), "igemm_had_dequant": ("w_scale",)}
HEADERS = ("quant/exl3_moe.cuh", "quant/exl3_moe_coop.cuh", "quant/hadamard.cuh", "hgemm.cuh")
PRE = r'''#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error("reject"); } while (0)
static int fail = 0, cases = 0;
static void expect(bool ok, const char* what, double v) { ++cases; if (!ok) { std::printf("FAIL: %s (%.17g)\n", what, v); ++fail; } }
static int done(const char* tag) { std::printf("%s cases=%d fail=%d\n", tag, cases, fail); return fail == 0 ? 0 : 1; }
'''


class Missing(Exception):
    pass


def lines_between(text: str, first: str, last: str, rel: str) -> str:
    """The lines from the one containing first to the next one containing last, inclusive."""
    src = text.splitlines()
    try:
        a = next(i for i, ln in enumerate(src) if first in ln)
        b = next(i for i in range(a, len(src)) if last in src[i])
    except StopIteration:
        raise Missing(f"{rel}: no slice from {first!r} to {last!r}") from None
    return "\n".join(src[a:b + 1])


def hipify(code: str) -> str:
    """torch.utils.hipify's MATH_TRANSPILATIONS rewrite of a .cu file, for max and min."""
    return code.replace("std::max(", "::max(").replace("std::min(", "::min(")


HARNESS_6 = PRE + r'''
int max(int a, int b) { return a > b ? a : b; }   // HIP's host global max and min take int only
int min(int a, int b) { return a < b ? a : b; }
struct ByteRange { uintptr_t lo, hi; const char* what; };
static std::vector<ByteRange> merge(std::vector<ByteRange> weight_ranges_) {
@MERGE@
    return weight_ranges_;
}
static bool rejects(const std::vector<ByteRange>& weight_ranges_, uintptr_t out_lo, uintptr_t out_hi) {
    try {
@CHECK@
    } catch (const std::runtime_error&) { return true; }
    return false;
}
int main() {
    const uintptr_t G = 0x7f0000000000ull, T = 0x7f0100000000ull;   // T: above 2^32 and in another 4 GiB window
    const std::vector<ByteRange> w = merge({
        { T + 0x1800, T + 0x3000, "e" }, { G + 0x2000, G + 0x3000, "b" }, { T + 0x1000, T + 0x2000, "d" },
        { G + 0x1000, G + 0x2000, "a" }, { T - 0x100, T + 0x100, "c" } });
    expect(w.size() == 3, "merged range count", (double) w.size());
    const struct { uintptr_t lo, hi; bool bad; const char* what; } outs[] = {
        { G + 0x1800, G + 0x1810, true, "out in the first of two adjacent ranges" },
        { G + 0x2800, G + 0x2810, true, "out in the second of two adjacent ranges" },
        { G + 0x1ff8, G + 0x2008, true, "out spanning the adjacent boundary" },
        { G, G + 0x4000, true, "out spanning both adjacent ranges" },
        { T - 0x8, T + 0x8, true, "out across 2^32 multiple inside a range" },
        { T + 0x2800, T + 0x2810, true, "out in the tail of an overlapping pair" },
        { G, T + 0x10000, true, "out spanning every range" },
        { G + 0xff0, G + 0x1000, false, "out ending at the first range" },
        { G + 0x3000, G + 0x3010, false, "out starting at the merged end" },
        { G + 0x5000, G + 0x5010, false, "out in a gap" },
        { T + 0x3000, T + 0x4000, false, "out above every range" } };
    for (const auto& o : outs) expect(rejects(w, o.lo, o.hi) == o.bad, o.what, (double) (o.lo - G));
    return done("ISSUE6");
}
'''
# The 2e6ee36e merge after hipify: the positive control that the harness detects a 32-bit max.
CONTROL_MERGE_6 = r'''
    std::sort(weight_ranges_.begin(), weight_ranges_.end(), [] (const ByteRange& a, const ByteRange& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    size_t wr_n = 0;
    for (const ByteRange& r : weight_ranges_)
    {
        if (wr_n > 0 && r.lo <= weight_ranges_[wr_n - 1].hi)
            weight_ranges_[wr_n - 1].hi = ::max(weight_ranges_[wr_n - 1].hi, r.hi);
        else
            weight_ranges_[wr_n++] = r;
    }
    weight_ranges_.resize(wr_n);'''

HARNESS_11 = PRE + r'''
int max(int a, int b) { return a > b ? a : b; }   // HIP's host global max and min take int only
int min(int a, int b) { return a < b ? a : b; }
struct Runs {   // n_ runs of { 2 i, 1 } without storage; an index past the end throws
    size_t n_;
    size_t size() const { return n_; }
    std::pair<int64_t, int64_t> operator[](size_t i) const {
        if (i >= n_) throw std::out_of_range("runs");
        return { (int64_t) i * 2, 1 };
    }
};
static void build_tasks(const Runs& runs, std::vector<std::pair<int64_t, int64_t>>& tasks, size_t max_tasks) {
@BODY@
}
int main() {
    const size_t M = size_t(1) << 31, G = size_t(1) << 32, max_tasks_list[] = { 2, 16, 512 };
    const size_t ns[] = { 1, 64, 65, 512, 513, 1024, M - 1, M, M + 1, M + 513, G - 1, G, G + 17, (size_t(1) << 40) + 123, SIZE_MAX / 16 };
    for (size_t max_tasks : max_tasks_list)
        for (size_t n : ns) {
            std::vector<std::pair<int64_t, int64_t>> tasks;
            bool oob = false;
            try { build_tasks(Runs{ n }, tasks, max_tasks); } catch (const std::out_of_range&) { oob = true; }
            const size_t group = (n + max_tasks - 1) / max_tasks;
            size_t r = 0;
            bool ok = !oob && tasks.size() <= max_tasks;
            for (const auto& t : tasks) {   // a task covers runs [first / 2, (end + 1) / 2): contiguous, 1 to group runs
                const size_t r0 = (size_t) t.first / 2, r1 = ((size_t) t.second + 1) / 2;
                ok = ok && t.first % 2 == 0 && t.second > t.first && t.second % 2 == 1 && r0 == r && r1 > r0 && r1 - r0 <= group;
                r = r1;
            }
            if (!(ok && r == n)) std::printf("max_tasks=%zu tasks=%zu: ", max_tasks, tasks.size());
            expect(ok && r == n, oob ? "runs[] index past the end" : "tasks partition [0, n_runs)", (double) n);
        }
    return done("ISSUE11");
}
'''

HARNESS_1 = PRE + r'''
struct I32 { int v; };   // signed 32-bit int that refuses to overflow, as the kernel's int arithmetic must not
inline I32 chk(bool o, int r) { if (o) throw std::overflow_error("int32"); return I32{ r }; }
inline I32 operator+(I32 a, I32 b) { int r = 0; const bool o = __builtin_add_overflow(a.v, b.v, &r); return chk(o, r); }
inline I32 operator*(I32 a, I32 b) { int r = 0; const bool o = __builtin_mul_overflow(a.v, b.v, &r); return chk(o, r); }
inline I32 operator+(I32 a, int b) { return a + I32{ b }; }
inline I32 operator*(I32 a, int b) { return a * I32{ b }; }
inline I32 operator+(int a, I32 b) { return I32{ a } + b; }
inline I32 operator*(int a, I32 b) { return I32{ a } * b; }
inline int64_t val(I32 x) { return x.v; }
template <class I> static I packed_index(I k, I packed_blocks_n, I packed_n_offset, I n, I packed_size) { return @PACKED@; }
template <class I> static I out_index(I k, I r, I out_blocks_n, I n, I c) { return @OUT@; }
static bool accepts(int64_t rows, int64_t packed_cols, int64_t packed_size, int64_t unpacked_cols) {
    try {
@KINTMAX@
@CHECKS@
    } catch (const std::runtime_error&) { return false; }
    return true;
}
// Largest packed and output offsets of the reconstruct_kernel grid for rows R, packed_cols P, packed_size S, slice U
// at the largest n_offset: (int64 value, whether the int32 evaluation stays defined and equal).
static void tile_max(int64_t R, int64_t P, int64_t S, int64_t U, int64_t& pmax, int64_t& omax, bool& ok32) {
    const int64_t cols = U / 16, pno = P - cols, k = R - 1, n = cols - 8;
    pmax = packed_index<int64_t>(k, P, pno, n, S);
    omax = out_index<int64_t>(k, 15, cols, n, 15);
    try {
        ok32 = val(packed_index<I32>({ (int) k }, { (int) P }, { (int) pno }, { (int) n }, { (int) S })) == pmax &&
               val(out_index<I32>({ (int) k }, { 15 }, { (int) cols }, { (int) n }, { 15 })) == omax;
    } catch (const std::overflow_error&) { ok32 = false; }
}
int main() {
    const int64_t M = int64_t(1) << 31;
    for (int64_t d : { -1, 0 }) {   // the count checks accept 2^31 - 1 and 2^31
        expect(accepts(1, M + d, 1, 0), "packed count accepted", (double) (M + d));
        expect(accepts(1, 0, 1, (M + 2 * d) / 2), "unpacked count accepted", (double) (M + 2 * d));
    }
    expect(!accepts(1, M + 1, 1, 0), "packed count 2^31 + 1 refused", (double) (M + 1));
    expect(!accepts(1, 0, 1, M / 2 + 1), "unpacked count 2^31 + 2 refused", (double) (M + 2));
    // Shapes that reach exactly 2^31: (R, P, S, U) with R*P*S and 2*R*U at most 2^31 and U <= 16 P
    const int64_t shapes[][4] = { { 16, 1 << 22, 32, 1 << 26 }, { 1, 1 << 26, 32, 1 << 30 }, { 16, 1 << 20, 128, 1 << 24 },
                                  { 65535, 1024, 32, 128 }, { 2, 1 << 23, 128, 128 } };
    for (const auto& s : shapes) {
        const bool admitted = accepts(s[0], s[1], s[2], s[3]);
        expect(admitted, "2^31 shape admitted", (double) (s[0] * s[1] * s[2]));
        int64_t pmax, omax; bool ok32;
        tile_max(s[0], s[1], s[2], s[3], pmax, omax, ok32);
        expect(ok32 && pmax >= 0 && omax >= 0 && pmax <= M - 1 && omax <= M - 1, "int32 offsets of an admitted shape", (double) omax);
    }
    int64_t pmax, omax; bool ok32;
    tile_max(16, 1 << 22, 32, 1 << 26, pmax, omax, ok32);
    expect(omax == M - 1 && pmax == M - 8 * 32, "largest offsets at 2^31 are 2^31 - 1 and 2^31 - 8 S", (double) omax);
    expect(!accepts(17, 1 << 22, 32, 1 << 26), "2^31 + 2^27 shape refused", 0);
    tile_max(17, 1 << 22, 32, 1 << 26, pmax, omax, ok32);   // control: a shape past the bound overflows int32
    expect(!ok32 && omax > M - 1, "int32 overflow past the bound is detected", (double) omax);
    return done("ISSUE1");
}
'''

HARNESS_7_PLAN = PRE + r'''
static bool accepts(double act_limit, double act_limit2) {
    try {
@GUARD@
    } catch (const std::runtime_error&) { return false; }
    return true;
}
int main() {
    const double q = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    const double bad[] = { q, -q, std::numeric_limits<double>::signaling_NaN(), inf, -inf, 1e308, -1e308,
                           std::nextafter((double) FLT_MAX, inf), -std::nextafter((double) FLT_MAX, inf) };
    const double good[] = { 0.0, -0.0, (double) FLT_MIN, (double) FLT_MAX, -(double) FLT_MAX,
                            std::numeric_limits<double>::denorm_min(), 1.0, -1.0, 7.0 };
    for (double v : bad) { expect(!accepts(v, 0.0), "act_limit refused", v); expect(!accepts(0.0, v), "act_limit2 refused", v); }
    for (double v : good) { expect(accepts(v, 0.0), "act_limit accepted", v); expect(accepts(0.0, v), "act_limit2 accepted", v); }
    return done("ISSUE7_PLAN");
}
'''

HARNESS_12 = PRE + r'''
enum { MOE_COOP_ACT_SILU = 0, MOE_COOP_ACT_RELU2 = 2, MOE_COOP_ACT_SOFTCAP = 4 };
static int act_;
static const bool gated = true;
static float act_limit_, act_limit2_;
static bool accepts(int act, double act_limit, double act_limit2) {
    act_ = act;
    try {
@GUARD@
    } catch (const std::runtime_error&) { return false; }
    return true;
}
int main() {
    const double q = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    const double below = std::nextafter((double) FLT_MIN, 0.0);   // rounds to FLT_MIN in fp32
    expect((float) below == FLT_MIN, "nextafter((double) FLT_MIN, 0) rounds to FLT_MIN", below);
    const double bad[] = { 0.0, -0.0, -1.0, -(double) FLT_MIN, 1e-50, (double) FLT_TRUE_MIN, 1e-40,
                           (double) std::nextafter(FLT_MIN, 0.0f), q, inf, -inf, 1e308 };
    const double good[] = { (double) FLT_MIN, below, 1.0, 7.0, (double) FLT_MAX };
    for (double v : bad) {
        expect(!accepts(MOE_COOP_ACT_SOFTCAP, v, 1.0), "softcap act_limit refused", v);
        expect(!accepts(MOE_COOP_ACT_SOFTCAP, 1.0, v), "softcap act_limit2 refused", v);
    }
    for (double v : good) {
        expect(accepts(MOE_COOP_ACT_SOFTCAP, v, 1.0), "softcap act_limit accepted", v);
        expect(accepts(MOE_COOP_ACT_SOFTCAP, 1.0, v), "softcap act_limit2 accepted", v);
    }
    for (double v : { 0.0, -0.0, 1e-50, -1.0 }) expect(accepts(MOE_COOP_ACT_SILU, v, v), "other act: limit accepted", v);
    return done("ISSUE12");
}
'''

HARNESS_9_MAX_ROWS = PRE + r'''
@CONSTS@
static bool accepts(int64_t max_rows) {
    try {
@CHECK@
    } catch (const std::runtime_error&) { return false; }
    return true;
}
int main() {
    for (int64_t r = 0; r <= XR_MAX_ROWS; ++r) expect(accepts(r), "max_rows accepted (0: reconstruct-only)", (double) r);
    expect(!accepts(-1), "max_rows -1 refused", -1);
    expect(!accepts(XR_MAX_ROWS + 1), "max_rows XR_MAX_ROWS + 1 refused", XR_MAX_ROWS + 1);
    return done("ISSUE9_MAX_ROWS");
}
'''

HARNESS_9 = PRE + r'''#include <atomic>
#include <functional>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <thread>
#if !defined(__CUDACC__)
using cudaStream_t = void*;
#define cudaStreamPerThread reinterpret_cast<cudaStream_t>((uintptr_t) 0x2)
#endif
#ifndef XR_HIP
#define XR_HIP 0
#endif
#if XR_HIP
#define hipStreamPerThread reinterpret_cast<cudaStream_t>((uintptr_t) 0x2)
#endif
@CONSTS@
@SERVING_K2@
static std::atomic<long> allocs{ 0 }, live{ 0 }, frees{ 0 };
static std::atomic<bool> oom{ false };
static std::function<void(size_t)> on_free_hook;
struct Buf {   // stub of the at::Tensor byte buffer: counts allocations, frees and live bytes
    std::shared_ptr<std::vector<uint8_t>> v;
    uint8_t* data() const { return v ? v->data() : nullptr; }
    size_t size() const { return v ? v->size() : 0; }
};
static Buf make(size_t n) {
    if (oom) throw std::bad_alloc();
    ++allocs; live += (long) n;
    return Buf{ std::shared_ptr<std::vector<uint8_t>>(new std::vector<uint8_t>(n), [n] (std::vector<uint8_t>* b) {
        live -= (long) n; ++frees; delete b;
        if (on_free_hook) on_free_hook(n);
    }) };
}
@SCRATCH@
@PER_THREAD@
using Pool = XrScratch<Buf>;
static size_t need(int in, int out) { return scratch_layout(in, out, false).total; }
static auto no_cap = [] () { return false; };
struct Plan {   // mirrors ExtRatesPlan: null scratch_ when reconstruct-only; ctor reserves on its stream outside capture
    std::shared_ptr<Pool> pool; int dev; uintptr_t stream; size_t n; int64_t k2, max_rows;
    Plan(int d, uintptr_t s, size_t bytes, int64_t k2_in = 9, int64_t mr = 8)
        : dev(d), stream(s), n(bytes), k2(k2_in), max_rows(mr) {
        if (needs_serving_scratch(k2, max_rows)) {
            pool = std::make_shared<Pool>();
            pool->with(dev, stream, n, no_cap, make, [] (const Buf&) {});
        }
    }
    bool has_scratch() const { return (bool) pool; }
    std::pair<size_t, Buf> peek(uintptr_t s) const { return pool ? pool->peek(dev, s) : std::pair<size_t, Buf>{}; }
    uint8_t* serve(uintptr_t s, bool capturing = false) {
        TORCH_CHECK(pool, "reconstruct-only plan cannot serve");
        uint8_t* p = nullptr;
        pool->with(dev, s, n, [capturing] () { return capturing; }, make, [&] (const Buf& b) { p = b.size() >= n ? b.data() : nullptr; });
        return p;
    }
    bool poison(uintptr_t s) {   // mirrors ExtRatesPlan::poison_scratch() (0xFF byte memset, no-op when reconstruct-only)
        if (!pool) return false;
        pool->with(dev, s, n, no_cap, make, [] (const Buf& b) { std::memset(b.data(), 0xFF, b.size()); });
        return true;
    }
};
static bool refused(const std::function<void()>& f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; }
int main() {
    const uintptr_t S0 = 0x1000, S1 = 0x2000;
    const int dims[][2] = { { 128, 128 }, { 4096, 14336 }, { 14336, 4096 }, { 32768, 32768 } };
    for (bool hip : { false, true })
        for (const auto& d : dims) {   // 1: disjoint 256 B aligned parts of the sizes the kernels index
            const ScratchLayout l = scratch_layout(d[0], d[1], hip);
            const size_t R = XR_MAX_ROWS, in = d[0], out = d[1];
            const size_t want[5] = { R * in * 4, hip ? 0 : R * in * 2, R * (in / 128) * 4, R * 4, XR_KSPLIT_MAX * R * out * 4 };
            bool ok = l.off[0] == 0 && l.total % 256 == 0 && l.off[4] + l.bytes[4] <= l.total && l.total < l.off[4] + l.bytes[4] + 256;
            for (int i = 0; i < 5; ++i)
                ok = ok && l.bytes[i] == want[i] && l.off[i] % 256 == 0 && (i == 4 || (l.off[i] + l.bytes[i] <= l.off[i + 1] &&
                                                                                       l.off[i + 1] < l.off[i] + l.bytes[i] + 256));
            expect(ok, hip ? "hip layout" : "cuda layout", (double) in * 100000 + out);
            std::printf("layout %s %zux%zu total=%zu\n", hip ? "hip" : "cuda", in, out, l.total);
        }
    {   // 2: two plans on one stream share one buffer of the larger size
        const long a0 = allocs;
        Plan A(0, S0, need(4096, 14336)), B(0, S0, need(14336, 4096));
        expect(allocs - a0 == 1 && live == (long) need(4096, 14336) && A.serve(S0) && A.serve(S0) == B.serve(S0) && Pool::live_slots() == 1,
               "two plans on one stream share one buffer", (double) live);
        std::printf("4096x14336 + 14336x4096 on one stream: separate=%zu shared=%ld\n", need(4096, 14336) + need(14336, 4096), (long) live);
    }
    expect(live == 0 && Pool::live_slots() == 0, "the buffer and the pool entry die with the last plan", (double) live);
    {   // 3: growth to the larger plan, never a shrink
        const long a0 = allocs;
        Plan A(0, S0, need(128, 128)), B(0, S0, need(4096, 14336));
        expect(allocs - a0 == 2 && live == (long) need(4096, 14336) && A.serve(S0) == B.serve(S0), "growth to the larger plan", (double) live);
        Plan C(0, S0, need(256, 256));
        expect(allocs - a0 == 2 && live == (long) need(4096, 14336) && C.serve(S0) == B.serve(S0), "no shrink", (double) live);
    }
    {   // 4: (device, stream) isolation, including inside one Pool object for stream handle 0
        const size_t n = need(128, 128);
        Plan A(0, S0, n), B(0, S1, n), C(1, S0, n);
        uint8_t *a = A.serve(S0), *b = B.serve(S1), *c = C.serve(S0);
        expect(a && b && c && a != b && b != c && a != c && Pool::live_slots() == 3 && live == (long) (3 * n), "per (device, stream) buffers", (double) live);
        Pool shared_pool; uint8_t *g1 = nullptr, *g0 = nullptr;
        shared_pool.with(1, 0, n, no_cap, make, [&] (const Buf& x) { g1 = x.data(); });
        expect(shared_pool.peek(0, 0).first == 0 && shared_pool.peek(1, 0).first == n, "held_ keyed by (device, stream)", (double) shared_pool.peek(0, 0).first);
        shared_pool.with(0, 0, n, no_cap, make, [&] (const Buf& x) { g0 = x.data(); });
        expect(g0 && g1 && g0 != g1 && shared_pool.peek(0, 0).second.data() == g0 && shared_pool.peek(1, 0).second.data() == g1,
               "one Pool separates devices on stream 0", (double) Pool::live_slots());
    }
    {   // 5: release order
        auto A = std::make_unique<Plan>(0, S0, need(128, 128));
        auto B = std::make_unique<Plan>(0, S0, need(4096, 14336));
        A.reset();
        expect(live == (long) need(4096, 14336) && Pool::live_slots() == 1, "a live plan keeps the buffer", (double) live);
        B.reset();
        expect(live == 0 && Pool::live_slots() == 0, "the last plan frees the buffer and the entry", (double) live);
    }
    {   // 6: reconstruct-only plans allocate no scratch, refuse serve, and ignore poison
        const long a0 = allocs;
        const size_t n = need(128, 128);
        const int64_t none[][2] = { { 9, 0 }, { 11, 0 }, { 13, 0 }, { 3, 8 }, { 5, 8 }, { 7, 8 }, { 3, 0 } };
        const int64_t some[][2] = { { 9, 8 }, { 11, 1 }, { 13, XR_MAX_ROWS } };
        for (const auto& c : none) {
            Plan p(0, S0, n, c[0], c[1]);
            expect(!p.has_scratch() && refused([&] { p.serve(S0); }) && !p.poison(S0) && p.peek(S0).first == 0,
                   "reconstruct-only plan: no scratch, serve refused, poison no-op", (double) c[0] * 100 + c[1]);
        }
        expect(allocs == a0 && live == 0 && Pool::live_slots() == 0, "reconstruct-only plans allocate nothing", (double) allocs);
        for (const auto& c : some) {
            Plan p(0, S0, n, c[0], c[1]);
            expect(p.has_scratch() && p.serve(S0) != nullptr, "serving plan: scratch allocated", (double) c[0] * 100 + c[1]);
        }
    }
    {   // 7: capture allocates no device buffer and does not retain an undersized slot
        Plan A(0, S0, need(128, 128));
        const long a0 = allocs; uint8_t* before = A.serve(S0);
        auto cap_on = [] () { return true; };
        expect(refused([&] { A.serve(S1, true); }) && Pool::live_slots() == 1 && allocs == a0 && A.peek(S1).first == 0,
               "capture on a stream without scratch refused", 0);
        Pool big;
        expect(refused([&] { big.with(0, S0, need(4096, 14336), cap_on, make, [] (const Buf&) {}); }) && A.serve(S0) == before &&
               allocs == a0 && live == (long) need(128, 128) && big.peek(0, S0).first == 0,
               "growth under capture refused, slot not retained", 0);
        Pool same; uint8_t* got = nullptr;
        same.with(0, S0, need(128, 128), cap_on, make, [&] (const Buf& b) { got = b.data(); });
        expect(got == before && allocs == a0 && same.peek(0, S0).first == need(128, 128),
               "capture on a reserved stream allocates no device buffer", 0);
    }
    {   // 8: a failed growth leaves the slot unchanged, unlocked, and not retained by the caller
        Plan A(0, S0, need(128, 128));
        uint8_t* before = A.serve(S0); const long l0 = live;
        Pool big; bool threw = false;
        oom = true;
        try { big.with(0, S0, need(4096, 14336), no_cap, make, [] (const Buf&) {}); } catch (const std::bad_alloc&) { threw = true; }
        oom = false;
        expect(threw && A.serve(S0) == before && live == l0 && A.peek(S0).first == need(128, 128) && big.peek(0, S0).first == 0,
               "failed growth: slot unchanged and not retained", 0);
    }
    {   // 9: 8 threads on shared and own streams; the slot lock keeps the users of one stream apart
        std::atomic<int> bad{ 0 };
        std::vector<std::thread> ts;
        for (int t = 0; t < 8; ++t)
            ts.emplace_back([t, &bad, &dims] {
                for (int i = 0; i < 100; ++i) {
                    const auto& d = dims[(t + i) % 3];
                    const uintptr_t s = (t & 1) ? 0x1000 : 0x3000 + (uintptr_t) t;
                    Plan p(0, s, need(d[0], d[1]));
                    p.pool->with(0, s, p.n, no_cap, make, [&] (const Buf& b) {
                        if (b.size() < p.n) ++bad;
                        b.data()[0] = (uint8_t) t;
                        std::this_thread::yield();
                        if (b.data()[0] != (uint8_t) t) ++bad;
                    });
                }
            });
        for (auto& th : ts) th.join();
        expect(bad == 0 && live == 0 && Pool::live_slots() == 0, "8 threads: no interleave, no leak", (double) bad);
    }
    {   // 10: poison writes 0xFF into the shared buffer (NaN in every fp32 and fp16 lane)
        const size_t n = need(128, 128);
        Plan A(0, S0, n);
        uint8_t* ptr = A.serve(S0);
        expect(ptr[0] == 0 && ptr[n - 1] == 0 && A.poison(S0) && ptr[0] == 0xFF && ptr[n - 1] == 0xFF,
               "poison fills shared buffer with 0xFF", ptr[0]);
        float f; uint16_t h;
        std::memcpy(&f, ptr, 4); std::memcpy(&h, ptr, 2);
        expect(std::isnan(f) && ((h >> 10) & 0x1F) == 0x1F && (h & 0x3FF) != 0, "0xFF is NaN in fp32 and fp16", f);
    }
    {   // 11: re-entrant peek during alloc and during old/unused buffer free does not deadlock
        const size_t sm = need(128, 128), md = need(256, 256), lg = need(4096, 14336);
        Plan A(0, S0, sm);
        size_t seen_in_alloc = 0, seen_in_free = 0; int free_calls = 0;
        on_free_hook = [&] (size_t freed_n) {
            if (freed_n == sm || freed_n == md) { seen_in_free = A.peek(S0).first; ++free_calls; }
        };
        Pool B;
        B.with(0, S0, lg, no_cap, [&] (size_t n) {
            seen_in_alloc = A.peek(S0).first;
            expect(B.peek(0, S0).first == 0, "caller not in held_ during alloc", 0);
            return make(n);
        }, [] (const Buf&) {});
        expect(seen_in_alloc == sm && seen_in_free == lg && free_calls == 1 && A.peek(S0).first == lg && B.peek(0, S0).first == lg,
               "re-entrant peek during alloc and old-buffer free succeeds", (double) free_calls);
        on_free_hook = nullptr;
    }
    {   // 12: re-entrant growth race keeps larger buffer and discards smaller spare outside the lock
        const size_t sm = need(128, 128), md = need(256, 256), lg = need(4096, 14336);
        Plan A(0, S0, sm);
        size_t used_n = 0, freed_seen = 0; int free_md = 0;
        on_free_hook = [&] (size_t freed_n) { if (freed_n == md) { freed_seen = A.peek(S0).first; ++free_md; } };
        Pool B, C;
        B.with(0, S0, md, no_cap, [&] (size_t n) {
            C.with(0, S0, lg, no_cap, make, [] (const Buf&) {});
            return make(n);
        }, [&] (const Buf& b) { used_n = b.size(); });
        expect(used_n == lg && A.peek(S0).first == lg && free_md == 1 && freed_seen == lg && live == (long) lg,
               "re-entrant growth race retains larger buffer and frees spare unlocked", (double) free_md);
        on_free_hook = nullptr;
    }
    {   // 13: stream entering capture mid-alloc refuses publish and does not retain or leak
        const size_t sm = need(128, 128), lg = need(4096, 14336);
        Plan A(0, S0, sm);
        bool cap = false; int free_lg = 0;
        on_free_hook = [&] (size_t freed_n) { if (freed_n == lg) { (void) A.peek(S0); ++free_lg; } };
        Pool B;
        const bool threw = refused([&] {
            B.with(0, S0, lg, [&] () { return cap; }, [&] (size_t n) { cap = true; return make(n); }, [] (const Buf&) {});
        });
        expect(threw && A.peek(S0).first == sm && B.peek(0, S0).first == 0 && free_lg == 1 && live == (long) sm,
               "capture transition mid-alloc refused without publish or leak", (double) free_lg);
        on_free_hook = nullptr;
    }
    {   // 14: per-thread default stream sentinel (0x2) is detected
        auto as_s = [] (uintptr_t v) { return reinterpret_cast<cudaStream_t>(v); };
        expect(!is_per_thread_stream(as_s(0x0)) && !is_per_thread_stream(as_s(0x1)) &&
               is_per_thread_stream(as_s(0x2)) && !is_per_thread_stream(as_s(0x1000)),
               "per-thread stream sentinel 0x2 refused", (double) XR_HIP);
    }
    expect(live == 0 && Pool::live_slots() == 0, "all buffers and slots freed at exit", (double) live);
    return done("ISSUE9");
}
'''

HARNESS_7_C = PRE + r'''
namespace at { struct Tensor { int id = 0; }; }
namespace c10 { template <class T> using optional = std::optional<T>; }
static long calls = 0;
#pragma GCC diagnostic ignored "-Wunused-parameter"
@STUBS@
@FINITE@
template <auto Fn> struct probe;
template <class... A, void (*Fn)(A...)>
struct probe<Fn> {
    using T = std::tuple<std::decay_t<A>...>;
    template <size_t I> static void one(const char* name, int& floats) {
        if constexpr (std::is_same_v<std::tuple_element_t<I, T>, float>) {
            ++floats;
            const float q = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
            const float vs[] = { q, -q, std::numeric_limits<float>::signaling_NaN(), inf, -inf, 0.0f, -0.0f, 1.0f, -1.0f, FLT_MAX, -FLT_MAX };
            for (int j = 0; j < 11; ++j) {   // the first five are non-finite; no isfinite here, so -Ofast cannot fold the oracle
                const float v = vs[j]; const bool finite_v = j >= 5;
                T vals{}; std::get<I>(vals) = v;
                const long before = calls; bool refused = false;
                try { std::apply([] (auto&... x) { finite_args<Fn>::call(x...); }, vals); } catch (const std::runtime_error&) { refused = true; }
                const bool ok = finite_v ? (!refused && calls == before + 1) : (refused && calls == before);
                if (!ok) std::printf("%s float argument %zu: ", name, I + 1);
                expect(ok, finite_v ? "finite value passed through" : "non-finite value refused", v);
            }
        }
    }
    template <size_t... I> static int all(const char* name, std::index_sequence<I...>) { int f = 0; (one<I>(name, f), ...); return f; }
    static int run(const char* name) { return all(name, std::index_sequence_for<A...>{}); }
};
int main() {
@PROBES@
    return done("ISSUE7_C");
}
'''

# Issue #8. @DEFINES@: the vendored #defines of the bounds; @GUARDS@: the "rdna_moe guards" lines of csrc/bindings.cpp.
PRE_8 = PRE + "#include <atomic>\n@DEFINES@\n@GUARDS@\n"
HARNESS_8_FITS = PRE_8 + r'''
static_assert(kRdnaMoeSegCounters == EXL3_MGEMV_SEG_COUNTERS && kRdnaMoeRedCounters == EXL3_MGEMV_RED_COUNTERS &&
              kRdnaMoeWidthMax == EXL3_GEMV_SPLITK_MAX_TILES * 16, "rdna_moe bounds differ from the vendored defines");
@WIDTH@
@VENDOR@
struct I32 { int v; };   // signed 32-bit int that refuses to overflow, as the kernel's int arithmetic must not
inline I32 chk(bool o, int r) { if (o) throw std::overflow_error("int32"); return I32{ r }; }
inline I32 operator+(I32 a, I32 b) { int r = 0; const bool o = __builtin_add_overflow(a.v, b.v, &r); return chk(o, r); }
inline I32 operator*(I32 a, I32 b) { int r = 0; const bool o = __builtin_mul_overflow(a.v, b.v, &r); return chk(o, r); }
// The vendored trellis offset of the dot core at its largest (k_tile, tile_n) of a size_k x size_n matrix: false on overflow
template <int bits> static bool index_fits(int64_t size_k, int64_t size_n) {
    const I32 k_tile{ (int) (size_k / 16 - 1) }, n_tiles{ (int) (size_n / 16) }, tile_n{ (int) (size_n / 16 - 1) };
    const I32 tile_elements{ Exl3Width<bits>::tile_u16 };
    try { (void) (@INDEX@); } catch (const std::overflow_error&) { return false; }
    return true;
}
template <int... B> static bool index_fits_k(std::integer_sequence<int, B...>, int64_t K, int64_t size_k, int64_t size_n) {
    bool r = false;
    ((r = r || (K == B && index_fits<B>(size_k, size_n))), ...);
    return r;
}
#define RATES 1, 2, 3, 4, 5, 6, 7, 8, EXL3_HALF_BITS(1), EXL3_HALF_BITS(2), EXL3_HALF_BITS(3)
static bool index_ok(int64_t K, int64_t size_k, int64_t size_n) {
    return index_fits_k(std::integer_sequence<int, RATES>{}, K, size_k, size_n);
}
static bool ours(int64_t S, int64_t Hi, int64_t I, int64_t Ho, int64_t Kg, int64_t cg, int64_t Kd, int64_t cd,
                 bool gated = true, bool half = true) {
    return pqx_rdna_moe_shape_and_rate_ok(S, Hi, I, Ho, Kg, cg, Kd, cd, gated, half);
}
static bool vendor(int64_t S, int64_t Hi, int64_t I, int64_t Ho, int64_t Kg, int64_t cg, int64_t Kd, int64_t cd, bool gated = true) {
    return exl3_rocm_moe_decode_fits((int) S, (int) Hi, (int) I, (int) Ho, (int) Kg, (int) cg, (int) Kd, (int) cd, gated);
}
int main() {
    const int64_t T = int64_t(1) << 32;
    const int64_t a[8] = { 8, 4096, 2048, 4096, 4, 2, 4, 2 };   // S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d of a served shape
    expect(ours(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]) && vendor(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7]),
           "served shape accepted", 0);
    for (int i = 0; i < 8; ++i) {   // an argument + 2^32 narrows to the accepted int
        int64_t b[8];
        std::copy(a, a + 8, b);
        b[i] += T;
        expect(!ours(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]) && vendor(b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]),
               "argument + 2^32 refused (control: the vendored check takes it after the int cast)", i);
    }
    for (int64_t w : { 0, -128, -4096 })
        expect(!ours(8, w, 2048, 4096, 4, 2, 4, 2) && !ours(8, 4096, w, 4096, 4, 2, 4, 2) && !ours(8, 4096, 2048, w, 4, 2, 4, 2),
               "non-positive Hi, I or Ho refused", (double) w);
    expect(vendor(8, 0, 2048, 4096, 4, 2, 4, 2) && vendor(8, 4096, 0, 4096, 4, 2, 4, 2) && vendor(8, 4096, 2048, 0, 4, 2, 4, 2),
           "control: the vendored check takes Hi, I or Ho = 0", 0);
    expect(ours(1, 131072, 32768, 128, 8, 2, 1, 2) && index_ok(8, 131072, 32768), "int32 trellis index: Hi 131072 at I 32768, K 8 fits", 0);
    for (int64_t hi : { 131200, 262144 })
        expect(!ours(1, hi, 32768, 128, 8, 2, 1, 2) && !index_ok(8, hi, 32768) && vendor(1, hi, 32768, 128, 8, 2, 1, 2),
               "int32 trellis index overflow refused (control: the vendored check takes it)", (double) hi);
    long sweep = 0, differ = 0;   // the guard equals the checked kernel index at every rate, for gate|up and down
    for (int64_t K : { RATES }) {
        for (int64_t hi = 128; hi <= kRdnaMoeHiMax; hi += 128)
            for (int64_t i : { 128, 4096, 32768 }) { ++sweep; differ += ours(1, hi, i, 128, K, 2, 1, 2) != index_ok(K, hi, i); }
        for (int64_t i = 128; i <= kRdnaMoeWidthMax; i += 128)
            for (int64_t ho : { 128, 32768 }) { ++sweep; differ += ours(1, 128, i, ho, 1, 2, K, 2) != index_ok(K, i, ho); }
    }
    expect(differ == 0, "guard equals the checked int32 kernel index over the sweep", (double) differ);
    expect(!ours(1, kRdnaMoeHiMax + 128, 128, 128, 1, 2, 1, 2) && vendor(1, kRdnaMoeHiMax + 128, 128, 128, 1, 2, 1, 2),
           "Hi > 2^20 refused (control: the vendored check has no Hi bound)", 0);
    expect(!ours(1, 128, 32896, 128, 1, 2, 1, 2) && !ours(1, 128, 128, 32896, 1, 2, 1, 2), "I or Ho > 32768 refused", 0);
    for (bool g : { true, false })
        expect(ours(64, 128, 32768, 32768, 1, 2, 1, 2, g) && !ours(0, 128, 128, 128, 1, 2, 1, 2, g) &&
               !ours(65, 128, 128, 128, 1, 2, 1, 2, g), "S 64 with the arrival counters full accepted, S 0 and 65 refused", g);
    for (int64_t K = -1; K <= 21; ++K)   // the vendored rates, and the half rates only while EXL3_ROCM_HALF_GEMV is on
        for (int64_t cb = -1; cb <= 3; ++cb)
            for (bool half : { false, true }) {
                const bool want = cb >= 0 && cb <= 2 && exl3_gemv_mr_k_ok((int) K, (int) cb) && (half || K <= 8);
                expect(ours(8, 4096, 2048, 4096, K, cb, 4, 2, true, half) == want &&
                       ours(8, 4096, 2048, 4096, 4, 2, K, cb, true, half) == want, "rate", (double) (K * 100 + cb));
            }
    long grid = 0, looser = 0;   // the guard accepts only what the vendored check accepts
    for (int64_t s : { 0, 1, 32, 64, 65 })
        for (int64_t hi : { -128, 0, 64, 128, 4096, 32768, 32896, 1 << 20 })
            for (int64_t i : { -128, 0, 64, 128, 4096, 32768, 32896 })
                for (int64_t ho : { -128, 0, 64, 128, 4096, 32768, 32896 })
                    for (int64_t k : { 0, 1, 8, 9, 17, 19, 20 })
                        for (int64_t cb : { -1, 0, 2, 3 })
                            for (bool g : { false, true }) {
                                ++grid;
                                looser += ours(s, hi, i, ho, k, cb, k, cb, g) && !vendor(s, hi, i, ho, k, cb, k, cb, g);
                            }
    expect(looser == 0, "no shape or rate accepted that the vendored check refuses", (double) looser);
    std::printf("index sweep %ld shapes, grid %ld shapes\n", sweep, grid);
    return done("ISSUE8_FITS");
}
'''

HARNESS_8_SCALARS = PRE_8 + r'''
__attribute__((noinline)) static bool accepts(int64_t act, double limit, double limit2, int64_t min_e, int64_t max_e, int64_t E) {
    try { pqx_rdna_moe_check_scalars(act, limit, limit2, min_e, max_e, E); } catch (const std::runtime_error&) { return false; }
    return true;
}
int main() {
    const double q = std::numeric_limits<double>::quiet_NaN(), inf = std::numeric_limits<double>::infinity();
    const double below = std::nextafter((double) FLT_MIN, 0.0);   // rounds to FLT_MIN in fp32
    const int64_t T = int64_t(1) << 32, E = 8;
    for (int64_t act = MOE_COOP_ACT_SILU; act <= MOE_COOP_ACT_SOFTCAP; ++act)
        expect(accepts(act, 1.0, 1.0, -1, 0, E), "act accepted", (double) act);
    for (int64_t act : { int64_t(-1), int64_t(MOE_COOP_ACT_SOFTCAP + 1), T, T + MOE_COOP_ACT_SOFTCAP, -T })
        expect(!accepts(act, 1.0, 1.0, -1, 0, E), "act refused (+-2^32: narrows to an accepted int)", (double) act);
    const double bad[] = { q, -q, std::numeric_limits<double>::signaling_NaN(), inf, -inf, 1e308, -1e308,
                           std::nextafter((double) FLT_MAX, inf), -std::nextafter((double) FLT_MAX, inf) };
    for (int64_t act : { MOE_COOP_ACT_SILU, MOE_COOP_ACT_SOFTCAP })
        for (double v : bad) {
            expect(!accepts(act, v, 1.0, -1, 0, E), "act_limit not finite in fp32 refused", v);
            expect(!accepts(act, 1.0, v, -1, 0, E), "act_limit2 not finite in fp32 refused", v);
        }
    for (double v : { 0.0, -0.0, 1.0, -1.0, 1e-50, std::numeric_limits<double>::denorm_min(), (double) FLT_MAX, -(double) FLT_MAX })
        expect(accepts(MOE_COOP_ACT_SILU, v, v, -1, 0, E), "other act: a finite fp32 limit accepted", v);
    expect((float) below == FLT_MIN, "nextafter((double) FLT_MIN, 0) rounds to FLT_MIN", below);
    for (double v : { 0.0, -0.0, -1.0, -(double) FLT_MIN, 1e-50, (double) FLT_TRUE_MIN, 1e-40, (double) std::nextafter(FLT_MIN, 0.0f) }) {
        expect(!accepts(MOE_COOP_ACT_SOFTCAP, v, 1.0, -1, 0, E), "softcap act_limit below FLT_MIN in fp32 refused", v);
        expect(!accepts(MOE_COOP_ACT_SOFTCAP, 1.0, v, -1, 0, E), "softcap act_limit2 below FLT_MIN in fp32 refused", v);
    }
    for (double v : { (double) FLT_MIN, below, 1.0, (double) FLT_MAX })
        expect(accepts(MOE_COOP_ACT_SOFTCAP, v, 1.0, -1, 0, E) && accepts(MOE_COOP_ACT_SOFTCAP, 1.0, v, -1, 0, E),
               "softcap limits of at least FLT_MIN in fp32 accepted", v);
    const int64_t lo = std::numeric_limits<int>::min(), hi = std::numeric_limits<int>::max();
    const int64_t refused[][2] = { { -T, 0 }, { -1, T - 1 }, { T, T + 4 }, { hi + 1, hi + 2 }, { lo - 1, 0 }, { -1, lo - 1 },
                                   { 4, 3 }, { 0, E + 1 }, { 16, 17 + E } };
    const int64_t accepted[][2] = { { 0, 0 }, { 0, E }, { 16, 16 + E }, { -1, -5 }, { lo, hi }, { hi, hi } };
    for (const auto& r : refused) expect(!accepts(MOE_COOP_ACT_SILU, 1.0, 1.0, r[0], r[1], E), "expert range refused", (double) r[0]);
    for (const auto& r : accepted) expect(accepts(MOE_COOP_ACT_SILU, 1.0, 1.0, r[0], r[1], E), "expert range accepted", (double) r[0]);
    return done("ISSUE8_SCALARS");
}
'''

HARNESS_8_DISJOINT = PRE_8 + r'''
static bool accepts(const std::vector<PqxRdnaMoeSpan>& w, const std::vector<PqxRdnaMoeSpan>& r) {
    try { pqx_rdna_moe_check_disjoint(w.data(), w.size(), r.data(), r.size()); } catch (const std::runtime_error&) { return false; }
    return true;
}
int main() {
    const uintptr_t W = 0x7f0000000000ull, R = 0x7f0200000000ull, L = 0x1000, G4 = uintptr_t(1) << 32;   // above 2^32
    const char* wn[] = { "yh", "gu", "a_had", "out", "out_dst" };
    const char* rn[] = { "y", "sel", "weights", "gu_trellis", "gu_suh", "gu_svh", "d_trellis", "d_suh", "d_svh",
                         "g_bias", "u_bias", "d_bias" };
    std::vector<PqxRdnaMoeSpan> w, r;   // a gap of L after each tensor
    for (uintptr_t i = 0; i < 5; ++i) w.push_back({ W + 2 * i * L, W + (2 * i + 1) * L, wn[i] });
    for (uintptr_t j = 0; j < 12; ++j) r.push_back({ R + 2 * j * L, R + (2 * j + 1) * L, rn[j] });
    expect(accepts(w, r) && accepts(w, std::vector<PqxRdnaMoeSpan>(r.begin(), r.begin() + 9)),
           "disjoint tensors accepted, with and without the optional biases", 0);
    int pairs = 0, cross = 0;
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = 0; j < 5; ++j) {
            if (i == j) continue;
            pairs += i < j;
            auto v = w;
            for (const PqxRdnaMoeSpan& o : { w[i], PqxRdnaMoeSpan{ w[i].hi - 1, w[i].hi - 1 + L, wn[j] },
                                             PqxRdnaMoeSpan{ w[i].lo + 1 - L, w[i].lo + 1, wn[j] },
                                             PqxRdnaMoeSpan{ w[i].lo + 8, w[i].lo + 16, wn[j] } }) {
                v[j] = { o.lo, o.hi, wn[j] };
                expect(!accepts(v, r), "two written tensors that overlap refused", (double) (i * 10 + j));
            }
            for (const PqxRdnaMoeSpan& o : { PqxRdnaMoeSpan{ w[i].hi, w[i].hi + L, wn[j] }, PqxRdnaMoeSpan{ w[i].lo - L, w[i].lo, wn[j] } }) {
                v[j] = o;
                expect(accepts(v, r), "two written tensors that only touch accepted", (double) (i * 10 + j));
            }
        }
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = 0; j < 12; ++j) {
            auto v = r;
            for (const PqxRdnaMoeSpan& o : { w[i], PqxRdnaMoeSpan{ w[i].hi - 1, w[i].hi + 7, rn[j] },
                                             PqxRdnaMoeSpan{ w[i].lo - 7, w[i].lo + 1, rn[j] },
                                             PqxRdnaMoeSpan{ w[i].lo + L / 2, w[i].lo + L / 2 + 8, rn[j] } }) {
                v[j] = { o.lo, o.hi, rn[j] };
                ++cross;
                expect(!accepts(w, v), "a written tensor that overlaps an input refused", (double) (i * 100 + j));
            }
            for (const PqxRdnaMoeSpan& o : { PqxRdnaMoeSpan{ w[i].lo - 8, w[i].lo, rn[j] }, PqxRdnaMoeSpan{ w[i].hi, w[i].hi + 8, rn[j] } }) {
                v[j] = o;
                expect(accepts(w, v), "an input that only touches a written tensor accepted", (double) (i * 100 + j));
            }
        }
    auto v = r;
    v[1] = v[0];
    v[8] = v[4];
    expect(accepts(w, v), "inputs that alias each other accepted", 0);
    auto x = w;
    x[4] = { w[0].lo + G4, w[0].hi + G4, "out_dst" };   // the low 32 bits of yh, 4 GiB higher
    v = r;
    v[0] = { w[1].lo + G4, w[1].hi + G4, "y" };
    expect(accepts(x, v), "tensors 4 GiB apart with the same low 32 bits accepted", 0);
    std::printf("written pairs %d, written-input overlaps %d\n", pairs, cross);
    return done("ISSUE8_DISJOINT");
}
'''

HARNESS_8_PREWARM = PRE_8 + r'''
int main() {
    std::atomic<bool> warmed{ false };
    int prewarm_calls = 0, probe_calls = 0;
    bool threw = false;
    try {
        // Allocation-failure control: void prewarm returns after silent OOM, probe detects null slot-1 block and throws
        pqx_rdna_moe_run_prewarm(warmed, [&] () { ++prewarm_calls; }, [&] () {
            ++probe_calls;
            throw std::runtime_error("moe_decode: parameter block allocation failed");
        });
    } catch (const std::runtime_error&) { threw = true; }
    expect(threw && !warmed.load(std::memory_order_acquire) && prewarm_calls == 1 && probe_calls == 1,
           "prewarm allocation failure throws and leaves warmed false", 0);
    bool ok = true;
    try {
        pqx_rdna_moe_run_prewarm(warmed, [&] () { ++prewarm_calls; }, [&] () { ++probe_calls; });
    } catch (...) { ok = false; }
    expect(ok && warmed.load(std::memory_order_acquire) && prewarm_calls == 2 && probe_calls == 2,
           "checked prewarm publishes warmed only after probe succeeds", 0);
    try {
        pqx_rdna_moe_run_prewarm(warmed, [&] () { ++prewarm_calls; }, [&] () { ++probe_calls; });
    } catch (...) { ok = false; }
    expect(ok && warmed.load(std::memory_order_acquire) && prewarm_calls == 3 && probe_calls == 2,
           "repeat prewarm skips probe once warmed", 0);
    return done("ISSUE8_PREWARM");
}
'''

# The fused BF16 helpers: csrc/pqx_bf16_fused.cuh as it is, guards and math, in an IEEE arm and an FTZ/DAZ arm.
PRE_BF16 = r'''#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
template <class... A> [[noreturn]] static void pqx_reject(const A&... a) {
    std::ostringstream o;
    (o << ... << a);
    throw std::runtime_error(o.str());
}
#define TORCH_CHECK(cond, ...) do { if (!(cond)) pqx_reject(__VA_ARGS__); } while (0)
#include "pqx_bf16_fused.cuh"
static long cases = 0, fail = 0;
static void expect(bool ok, const char* what, double v) { ++cases; if (!ok && ++fail <= 40) std::printf("FAIL: %s (%.17g)\n", what, v); }
static int done(const char* tag) { std::printf("%s cases=%ld fail=%ld\n", tag, cases, fail); return fail == 0 ? 0 : 1; }
static inline bool refused(const std::function<void()>& f) { try { f(); } catch (const std::runtime_error&) { return true; } return false; }
static inline std::string reason(const std::function<void()>& f) { try { f(); } catch (const std::runtime_error& e) { return e.what(); } return ""; }
'''

HARNESS_BF16_GUARDS = PRE_BF16 + r'''
static const char* const W = "bf16";
struct I32 { int v; };   // signed 32-bit int that refuses to overflow, as the kernel's int arithmetic must not
inline I32 chk(bool o, int r) { if (o) throw std::overflow_error("int32"); return I32{ r }; }
inline I32 operator+(I32 a, I32 b) { int r = 0; const bool o = __builtin_add_overflow(a.v, b.v, &r); return chk(o, r); }
inline I32 operator+(I32 a, int b) { return a + I32{ b }; }
inline I32 operator*(I32 a, I32 b) { int r = 0; const bool o = __builtin_mul_overflow(a.v, b.v, &r); return chk(o, r); }
// The vendored int offsets of the last tile of a (k_tiles, n_tiles, tile) trellis with num_slices slices, false on
// overflow: the GEMV of exl3_gemv_multirow_rdna.cu, and the coop GEMM of exl3_gemm_inner.cuh and
// exl3_gemm_inner_rdna.cuh (trellis stride/index, slice_end and slot reduction total * (b + 1)) at each tile size.
static bool vendored_fits(int64_t k_tiles, int64_t n_tiles_, int64_t tile, int64_t num_slices = 1) {
    try {
        const I32 k_tile{ (int) (k_tiles - 1) }, n_tiles{ (int) n_tiles_ }, tile_n{ (int) (n_tiles_ - 1) };
        const I32 tile_elements{ (int) tile };
        (void) (@GEMV_INDEX@);
        for (int tk : { 16, 32, 64, 128 })
            for (int tn : { 128, 256, 384, 512 }) {
                if (k_tiles % (tk / 16) || n_tiles_ % (tn / 16)) continue;
                const I32 blocks_n_full{ (int) n_tiles_ }, TILEBLOCKS_K{ tk / 16 }, TILEBLOCKS_N{ tn / 16 }, TILE_U16{ (int) tile };
                const I32 tiles_k{ (int) (k_tiles / (tk / 16)) }, tiles_n{ (int) (n_tiles_ / (tn / 16)) };
                const I32 slice0_k{ tiles_k.v - 1 }, slice0_n{ tiles_n.v - 1 };
                const I32 gl_b_stride_k = @GEMM_STRIDE_K@;
                const I32 gl_b_stride_n = @GEMM_STRIDE_N@;
                (void) (@GEMM_INDEX@);
                const struct { I32 x; } blockIdx{ I32{ (int) (num_slices - 1) } };
                (void) (@GEMM_SLICE_END@);
                const I32 total = tiles_k * tiles_n;
                const I32 b{ (int) (num_slices - 1) };
                (void) (@GEMM_REDUCE_END@);
            }
    } catch (const std::overflow_error&) { return false; }
    return true;
}
static bool leaves(int64_t M, int64_t K, const std::vector<std::array<int64_t, 3>>& sh, const std::vector<int64_t>& w,
                   int64_t out_cols, bool mul1, int64_t* mx = nullptr, int64_t* np_out = nullptr,
                   int64_t max_slices = 1) {
    int64_t shapes[4][3] = {}, np[4] = {};
    for (size_t i = 0; i < sh.size() && i < 4; ++i)
        for (int d = 0; d < 3; ++d) shapes[i][d] = sh[i][d];
    try {
        const int64_t m = pqx_bf16_check_leaves(M, K, shapes, w.data(), sh.size(), out_cols, mul1, max_slices, np, W);
        if (mx) *mx = m;
        if (np_out) for (int i = 0; i < 4; ++i) np_out[i] = np[i];
    } catch (const std::runtime_error&) { return false; }
    return true;
}
int main() {
    const int64_t I64 = std::numeric_limits<int64_t>::max(), IMAX = std::numeric_limits<int>::max();
    for (const char* m : { "auto", "clamp", "off" }) expect(!refused([&] { pqx_bf16_mode(m, W); }), "mode accepted", 0);
    expect(pqx_bf16_mode("auto", W) == PqxBf16Mode::kAuto && pqx_bf16_mode("clamp", W) == PqxBf16Mode::kClamp &&
           pqx_bf16_mode("off", W) == PqxBf16Mode::kOff, "mode parsed", 0);
    for (const std::string& m : { std::string(""), std::string("AUTO"), std::string("auto "), std::string("Off"),
                                  std::string("none"), std::string("clamp\0x", 7) })
        expect(refused([&] { pqx_bf16_mode(m, W); }), "unknown mode refused", (double) m.size());

    // bf16_rescale_to_fp16: K a positive multiple of 128, M >= 0, suh_abs and suh_max for auto, a scale only for auto
    for (PqxBf16Mode md : { PqxBf16Mode::kAuto, PqxBf16Mode::kClamp, PqxBf16Mode::kOff }) {
        const bool a = md == PqxBf16Mode::kAuto;
        for (int64_t K : { 128, 256, 384, 4096, 32768 })
            expect(!refused([&] { pqx_bf16_check_rescale(3, K, md, true, true, a, W); }), "K a multiple of 128 accepted", (double) K);
        for (int64_t K : { int64_t(0), int64_t(-128), int64_t(1), int64_t(64), int64_t(127), int64_t(129), int64_t(4095),
                           int64_t(4097), I64, -I64 - 1 })
            expect(refused([&] { pqx_bf16_check_rescale(3, K, md, true, true, a, W); }), "K == 0 or K % 128 != 0 refused", (double) K);
        expect(!refused([&] { pqx_bf16_check_rescale(0, 128, md, true, true, a, W); }), "M == 0 accepted", 0);
        expect(refused([&] { pqx_bf16_check_rescale(-1, 128, md, true, true, a, W); }), "M < 0 refused", -1);
    }
    expect(refused([&] { pqx_bf16_check_rescale(1, 128, PqxBf16Mode::kAuto, false, true, false, W); }), "auto without suh_abs refused", 0);
    expect(refused([&] { pqx_bf16_check_rescale(1, 128, PqxBf16Mode::kAuto, true, false, false, W); }), "auto without suh_max refused", 0);
    for (PqxBf16Mode md : { PqxBf16Mode::kClamp, PqxBf16Mode::kOff }) {
        expect(refused([&] { pqx_bf16_check_rescale(1, 128, md, true, true, true, W); }), "out_scale with clamp or off refused", 0);
        expect(!refused([&] { pqx_bf16_check_rescale(1, 128, md, false, false, false, W); }), "clamp or off needs no suh", 0);
    }

    // fp32_unscale_to_bf16_into: rows, scale only for fp32 y, width, col_offset (overflow-safe) and bias length
    struct U { int64_t yr, yc; bool yh, sc; int64_t orow, oc, off; bool hw; int64_t w; bool hb; int64_t bl, n; const char* what; };
    const U good[] = {
        { 3, 256, false, true, 3, 512, 0, false, 0, false, 0, 256, "full width at offset 0" },
        { 3, 256, false, true, 3, 512, 256, false, 0, true, 256, 256, "full width at the last offset, with bias" },
        { 5, 512, false, true, 5, 6000, 5800, true, 200, true, 200, 200, "width < n_pad and col_offset + width == out_cols" },
        { 1, 128, true, false, 1, 128, 0, true, 1, false, 0, 1, "fp16 y without scale, width 1" },
        { 0, 128, false, true, 0, 128, 0, false, 0, false, 0, 128, "M == 0" } };
    for (const U& c : good) {
        int64_t n = -1;
        const bool r = refused([&] { n = pqx_bf16_check_unscale(c.yr, c.yc, c.yh, c.sc, c.orow, c.oc, c.off, c.hw, c.w, c.hb, c.bl, W); });
        expect(!r && n == c.n, c.what, (double) n);
    }
    const U bad[] = {
        { 3, 256, false, true, 2, 512, 0, false, 0, false, 0, 0, "row counts differ" },
        { 3, 256, true, true, 3, 512, 0, false, 0, false, 0, 0, "fp16 y with a scale" },
        { 3, 256, false, true, 3, 512, -1, false, 0, false, 0, 0, "col_offset < 0" },
        { 3, 256, false, true, 3, 512, 0, true, 0, false, 0, 0, "width 0" },
        { 3, 256, false, true, 3, 512, 0, true, -1, false, 0, 0, "width < 0" },
        { 3, 256, false, true, 3, 512, 0, true, 257, false, 0, 0, "width > y_cols" },
        { 3, 256, false, true, 3, 512, 257, false, 0, false, 0, 0, "col_offset + width one past out_cols" },
        { 3, 256, false, true, 3, 200, 0, false, 0, false, 0, 0, "out narrower than the width" },
        { 3, 256, false, true, 3, 512, I64, false, 0, false, 0, 0, "col_offset INT64_MAX" },
        { 3, 256, false, true, 3, 512, I64 - 100, true, 200, false, 0, 0, "col_offset + width past INT64_MAX" },
        { 3, 256, false, true, 3, I64, I64 - 100, true, 200, false, 0, 0, "col_offset + width past INT64_MAX, out INT64_MAX wide" },
        { 3, 256, false, true, 3, 512, 0, true, I64, false, 0, 0, "width INT64_MAX" },
        { 3, 256, false, true, 3, 512, 0, true, 200, true, 199, 0, "bias shorter than the width" },
        { 3, 256, false, true, 3, 512, 0, true, 200, true, 256, 0, "bias of y_cols entries, not width" },
        { 3, 256, false, true, 3, 512, 0, false, 0, true, -1, 0, "bias not 1-D" } };
    for (const U& c : bad)
        expect(refused([&] { pqx_bf16_check_unscale(c.yr, c.yc, c.yh, c.sc, c.orow, c.oc, c.off, c.hw, c.w, c.hb, c.bl, W); }), c.what, 0);

    // pqx_multi_gemv_bf16: 1 to 4 leaves, one entry per leaf in every list, mcg and mul1 exclusive
    for (size_t L = 1; L <= 4; ++L)
        expect(!refused([&] { pqx_bf16_check_lists(L, L, L, L, L, false, true, W); }), "1 to 4 leaves accepted", (double) L);
    for (size_t L : { size_t(0), size_t(5), size_t(64) })
        expect(refused([&] { pqx_bf16_check_lists(L, L, L, L, L, false, true, W); }), "0 or more than 4 leaves refused", (double) L);
    for (int i = 0; i < 4; ++i) {
        size_t s[4] = { 2, 2, 2, 2 };
        s[i] = i % 2 ? 1 : 3;
        expect(refused([&] { pqx_bf16_check_lists(2, s[0], s[1], s[2], s[3], false, true, W); }), "a list length differs from the trellis count", i);
    }
    expect(refused([&] { pqx_bf16_check_lists(2, 2, 2, 2, 2, true, true, W); }), "mcg and mul1 refused", 0);
    expect(!refused([&] { pqx_bf16_check_lists(2, 2, 2, 2, 2, true, false, W); }) &&
           !refused([&] { pqx_bf16_check_lists(2, 2, 2, 2, 2, false, false, W); }), "mcg alone or neither accepted", 0);
    for (int64_t t = -16; t <= 160; ++t)
        for (bool mul1 : { false, true }) {
            const double r = t / 16.0;   // bits per weight of a 16x16 tile of t uint16 words
            const bool want = (r == std::floor(r) && r >= 1 && r <= 8) || (mul1 && (r == 1.5 || r == 2.5 || r == 3.5));
            expect(pqx_bf16_tile_u16_ok(t, mul1) == want, "trellis tile: 1 to 8 bits, or 1.5, 2.5, 3.5 bits with mul1", (double) t);
        }

    // leaves: trellis (K / 16, n_pad / 16, tile), n_pad a multiple of 128, 0 < width <= n_pad, widths fill out_bf16
    const int64_t K = 4096;
    const std::vector<std::array<int64_t, 3>> sh = { { 256, 256, 64 }, { 256, 64, 64 }, { 256, 64, 24 } };
    int64_t mx = 0, np[4] = {};
    expect(leaves(8, K, sh, { 4096, 1000, 1024 }, 6120, true, &mx, np) && mx == 4096 && np[0] == 4096 && np[1] == 1024 &&
           np[2] == 1024, "three leaves accepted, n_pad and the largest n_pad returned", (double) mx);
    expect(!leaves(8, K, sh, { 4096, 1000, 1024 }, 6120, false), "a 1.5-bit leaf without mul1 refused", 0);
    for (int64_t oc : { 6119, 6121, 0 })
        expect(!leaves(8, K, sh, { 4096, 1000, 1024 }, oc, true), "out_bf16.size(1) != the sum of the widths refused", (double) oc);
    for (int64_t w1 : { int64_t(1025), int64_t(0), int64_t(-1), I64 })
        expect(!leaves(8, K, sh, { 4096, w1, 1024 }, w1 == I64 ? I64 : 4096 + w1 + 1024, true), "width outside [1, n_pad] refused", (double) w1);
    expect(!leaves(8, K, { { 255, 256, 64 } }, { 4096 }, 4096, true), "trellis.size(0) != K / 16 refused", 0);
    for (int64_t c : { int64_t(4), int64_t(12), int64_t(0), int64_t(-8), int64_t(IMAX / 16 + 1) })
        expect(!leaves(1, K, { { 256, c, 64 } }, { 64 }, 64, true), "n_pad not a positive multiple of 128 that fits int refused", (double) c);
    expect(!leaves(1, K, { { 256, 64, 72 } }, { 1024 }, 1024, true), "a 4.5-bit tile refused", 0);
    expect(leaves(IMAX / 4096, K, { { 256, 256, 64 } }, { 4096 }, 4096, true), "M * K and M * n_pad at INT_MAX accepted", 0);
    expect(!leaves(IMAX / 4096 + 1, K, { { 256, 256, 64 } }, { 4096 }, 4096, true), "M * K past INT_MAX refused", 0);
    expect(!leaves(IMAX / 128, 128, { { 8, 16, 64 } }, { 256 }, 256, true), "M * n_pad past INT_MAX refused", 0);
    expect(leaves(2, K, { { 256, 8, 16 }, { 256, 8, 32 }, { 256, 8, 40 }, { 256, 8, 128 } }, { 128, 100, 128, 1 }, 357, true),
           "four leaves of 1, 2, 2.5 and 8 bits accepted", 0);

    // trellis words, which exl3_gemm indexes in int: K / 16 * n_pad / 16 * tile <= INT_MAX, against the vendored offsets
    expect(!leaves(2, 32768, { { 2048, 16384, 128 } }, { 262144 }, 262144, true) && !vendored_fits(2048, 16384, 128),
           "M 2, K 32768, n_pad 262144, 8 bits refused (control: the vendored GEMV offset overflows)", 0);
    expect(leaves(2, 32768, { { 2048, 8184, 128 } }, { 130944 }, 130944, true) && vendored_fits(2048, 8184, 128),
           "the widest n_pad at K 32768, 8 bits, 2048 * 8184 * 128 <= INT_MAX words, accepted", 0);
    expect(!leaves(2, 32768, { { 2048, 8192, 128 } }, { 131072 }, 131072, true),
           "one more 128-column block, 2048 * 8192 * 128 = 2^31 words, refused", 0);
    expect(!leaves(2, 32768, { { 2048, 8, 128 }, { 2048, 16384, 128 } }, { 128, 262144 }, 262144 + 128, true),
           "an overflowing second leaf refused", 0);
    // the row tiles of the exl3_gemm shapes: TILESIZE_M * K and TILESIZE_M * n_pad fit int
    const int64_t R = @TILE_ROWS_MAX@, KR = IMAX / R / 128 * 128;
    expect(leaves(1, KR, { { KR / 16, 8, 16 } }, { 128 }, 128, true), "K at INT_MAX / TILESIZE_M accepted", (double) KR);
    expect(!leaves(1, KR + 128, { { KR / 16 + 8, 8, 16 } }, { 128 }, 128, true), "K one block past INT_MAX / TILESIZE_M refused", 0);
    expect(leaves(1, 128, { { 8, KR / 16, 16 } }, { KR }, KR, true), "n_pad at INT_MAX / TILESIZE_M accepted", (double) KR);
    expect(!leaves(1, 128, { { 8, KR / 16 + 8, 16 } }, { KR + 128 }, KR + 128, true), "n_pad one block past INT_MAX / TILESIZE_M refused", 0);
    // slice-end / slot-reduction bound: (K / 16) * (n_pad / 128) * max_slices <= INT_MAX
    expect(!leaves(2, 131072, { { 8192, 16376, 16 } }, { 262016 }, 262016, false, nullptr, nullptr, 132) &&
           !vendored_fits(8192, 16376, 16, 132),
           "M 2, K 131072, n_pad 262016, 1-bit refused at 132 slices (control: total * (b + 1) overflows)", 0);
    expect(leaves(2, 131072, { { 8192, 16376, 16 } }, { 262016 }, 262016, false, nullptr, nullptr, 1) &&
           vendored_fits(8192, 16376, 16, 1),
           "M 2, K 131072, n_pad 262016, 1-bit accepted at 1 slice", 0);
    const int64_t n132 = IMAX / 132 / 8192;
    expect(leaves(2, 131072, { { 8192, n132 * 8, 16 } }, { n132 * 128 }, n132 * 128, false, nullptr, nullptr, 132) &&
           vendored_fits(8192, n132 * 8, 16, 132),
           "widest n_pad at K 131072, 1-bit, 132 slices accepted", (double) (n132 * 128));
    expect(!leaves(2, 131072, { { 8192, (n132 + 1) * 8, 16 } }, { (n132 + 1) * 128 }, (n132 + 1) * 128, false, nullptr, nullptr, 132) &&
           !vendored_fits(8192, (n132 + 1) * 8, 16, 132),
           "one more 128-column block past INT_MAX / 132 slices refused", 0);
    for (int64_t bad_s : { int64_t(0), int64_t(-1), IMAX + 1 })
        expect(!leaves(1, 128, { { 8, 8, 64 } }, { 128 }, 128, true, nullptr, nullptr, bad_s),
               "max_slices outside [1, INT_MAX] refused", (double) bad_s);
    long tsweep = 0, tdiffer = 0, tunsafe = 0, tover = 0;   // the guard equals the word, slice and row tile rules, and is safe
    for (int64_t s : { 1, 64, 132, 256 })
        for (int64_t t : { 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128 })
            for (int64_t k : { 8, 64, 2048, 8192, 16384, 131072 }) {
                const int64_t top_w = IMAX / (k * t) / 8 * 8;
                const int64_t top_s = IMAX / (k * s) * 8;
                const int64_t top = top_w < top_s ? top_w : top_s;
                for (int64_t n : { top - 8, top, top + 8, top + 16 }) {
                    if (n <= 0 || n > IMAX / 16) continue;
                    ++tsweep;
                    const bool ok = leaves(1, 16 * k, { { k, n, t } }, { 16 * n }, 16 * n, true, nullptr, nullptr, s);
                    const bool want = k * n * t <= IMAX && k * (n / 8) * s <= IMAX && 16 * k <= IMAX / R && 16 * n <= IMAX / R;
                    tdiffer += ok != want;
                    tunsafe += ok && !vendored_fits(k, n, t, s);
                    tover += !want && !vendored_fits(k, n, t, s);
                }
            }
    expect(tdiffer == 0, "the trellis guard equals the word, slice and row tile bounds", (double) tdiffer);
    expect(tunsafe == 0, "no accepted trellis overflows a vendored int offset", (double) tunsafe);
    expect(tover > 0, "control: the sweep reaches shapes whose vendored offsets overflow", (double) tover);
    std::printf("trellis sweep %ld shapes, %ld past bounds overflow a vendored offset\n", tsweep, tover);

    // c_buf: float32 when a leaf has an fp32 output, and M * max_n_pad elements of the widest output dtype
    const int64_t M = 4, N = 4096;
    expect(refused([&] { pqx_bf16_check_c_buf(false, M * N * 4, true, M, N, W); }), "float16 c_buf with an fp32 leaf refused", 0);
    expect(!refused([&] { pqx_bf16_check_c_buf(true, M * N * 4, true, M, N, W); }), "exact fp32 capacity accepted", 0);
    expect(refused([&] { pqx_bf16_check_c_buf(true, M * N * 4 - 1, true, M, N, W); }), "fp32 capacity one byte short refused", 0);
    expect(!refused([&] { pqx_bf16_check_c_buf(false, M * N * 2, false, M, N, W); }), "fp16 capacity for fp16 leaves accepted", 0);
    expect(refused([&] { pqx_bf16_check_c_buf(false, M * N * 2 - 2, false, M, N, W); }), "fp16 capacity one element short refused", 0);
    expect(!refused([&] { pqx_bf16_check_c_buf(true, M * N * 2, false, M, N, W); }), "a float32 c_buf for fp16 leaves accepted", 0);

    // byte spans: storage bounds, size overflow, alignment, null data and address wrap at 64-bit addresses
    const uintptr_t A = 0x7f0000001000ull, UMAX = std::numeric_limits<uintptr_t>::max();
    const uint64_t CMAX = std::numeric_limits<uint64_t>::max();
    PqxBf16Span sp{};
    expect(!refused([&] { sp = pqx_bf16_bytes(A, 10, 4, 0, 40, 16, W, "t"); }) && sp.lo == A && sp.hi == A + 40, "tensor in its storage", 0);
    expect(!refused([&] { pqx_bf16_bytes(A, 10, 4, 1, 44, 4, W, "t"); }), "offset tensor at the end of its storage accepted", 0);
    expect(refused([&] { pqx_bf16_bytes(A, 10, 4, 1, 43, 4, W, "t"); }), "offset tensor one byte past its storage refused", 0);
    expect(refused([&] { pqx_bf16_bytes(A, 10, 4, 0, 39, 16, W, "t"); }), "tensor past its storage refused", 0);
    expect(refused([&] { pqx_bf16_bytes(A, -1, 4, 0, 40, 16, W, "t"); }) && refused([&] { pqx_bf16_bytes(A, 1, 0, 0, 40, 16, W, "t"); }) &&
           refused([&] { pqx_bf16_bytes(A, 1, 4, -1, 40, 16, W, "t"); }), "negative size, element size or offset refused", 0);
    expect(refused([&] { pqx_bf16_bytes(A, I64, 4, 0, CMAX, 16, W, "t"); }) && refused([&] { pqx_bf16_bytes(A, 1, 4, I64, CMAX, 16, W, "t"); }),
           "byte size or offset past 2^64 refused", 0);
    expect(refused([&] { pqx_bf16_bytes(A + 4, 10, 4, 0, 40, 16, W, "t"); }) && !refused([&] { pqx_bf16_bytes(A + 4, 10, 4, 0, 40, 4, W, "t"); }),
           "alignment: 16 refused at +4, 4 accepted", 0);
    expect(refused([&] { pqx_bf16_bytes(0, 10, 4, 0, 40, 16, W, "t"); }) && !refused([&] { pqx_bf16_bytes(0, 0, 4, 0, 0, 16, W, "t"); }),
           "null data refused, accepted when empty", 0);
    expect(refused([&] { pqx_bf16_bytes(UMAX - 15, 32, 1, 0, 64, 16, W, "t"); }), "address range that wraps refused", 0);

    // disjoint: every written tensor against every other written one and every input, above 2^32
    const uintptr_t WB = 0x7f0000000000ull, RB = 0x7f0200000000ull, L = 0x1000, G4 = uintptr_t(1) << 32;
    const char* wn[] = { "out_bf16", "x_fp16_buf", "scale_buf", "a_had_buf", "c_buf" };
    const char* rn[] = { "x_bf16", "suh_abs", "suh_max", "bias", "trellises[0]", "trellises[1]", "suhs[0]", "svhs[0]", "svhs[1]" };
    std::vector<PqxBf16Span> w, r;   // a gap of L after each tensor
    for (uintptr_t i = 0; i < 5; ++i) w.push_back({ WB + 2 * i * L, WB + (2 * i + 1) * L, wn[i] });
    for (uintptr_t j = 0; j < 9; ++j) r.push_back({ RB + 2 * j * L, RB + (2 * j + 1) * L, rn[j] });
    const auto acc = [] (const std::vector<PqxBf16Span>& a, const std::vector<PqxBf16Span>& b) {
        return !refused([&] { pqx_bf16_check_disjoint(a.data(), a.size(), b.data(), b.size(), W); });
    };
    expect(acc(w, r), "disjoint tensors accepted", 0);
    int pairs = 0, cross = 0;
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = 0; j < 5; ++j) {
            if (i == j) continue;
            auto v = w;
            for (const PqxBf16Span& o : { w[i], PqxBf16Span{ w[i].hi - 1, w[i].hi - 1 + L, wn[j] },
                                          PqxBf16Span{ w[i].lo + 1 - L, w[i].lo + 1, wn[j] }, PqxBf16Span{ w[i].lo + 8, w[i].lo + 16, wn[j] } }) {
                v[j] = { o.lo, o.hi, wn[j] };
                ++pairs;
                expect(!acc(v, r), "two written tensors that overlap refused", (double) (i * 10 + j));
            }
            for (const PqxBf16Span& o : { PqxBf16Span{ w[i].hi, w[i].hi + L, wn[j] }, PqxBf16Span{ w[i].lo - L, w[i].lo, wn[j] },
                                          PqxBf16Span{ w[i].lo + 8, w[i].lo + 8, wn[j] } }) {
                v[j] = o;
                expect(acc(v, r), "two written tensors that only touch, or an empty one, accepted", (double) (i * 10 + j));
            }
        }
    for (size_t i = 0; i < 5; ++i)
        for (size_t j = 0; j < 9; ++j) {
            auto v = r;
            for (const PqxBf16Span& o : { w[i], PqxBf16Span{ w[i].hi - 1, w[i].hi + 7, rn[j] }, PqxBf16Span{ w[i].lo - 7, w[i].lo + 1, rn[j] },
                                          PqxBf16Span{ w[i].lo + L / 2, w[i].lo + L / 2 + 8, rn[j] } }) {
                v[j] = { o.lo, o.hi, rn[j] };
                ++cross;
                expect(!acc(w, v), "a written tensor that overlaps an input refused", (double) (i * 100 + j));
            }
            for (const PqxBf16Span& o : { PqxBf16Span{ w[i].lo - 8, w[i].lo, rn[j] }, PqxBf16Span{ w[i].hi, w[i].hi + 8, rn[j] } }) {
                v[j] = o;
                expect(acc(w, v), "an input that only touches a written tensor accepted", (double) (i * 100 + j));
            }
        }
    auto v = r;
    v[1] = v[0];
    v[8] = v[4];
    expect(acc(w, v), "inputs that alias each other accepted", 0);
    auto x = w;
    x[4] = { w[0].lo + G4, w[0].hi + G4, "c_buf" };   // the low 32 bits of out_bf16, 4 GiB higher
    v = r;
    v[0] = { w[1].lo + G4, w[1].hi + G4, "x_bf16" };
    expect(acc(x, v), "tensors 4 GiB apart with the same low 32 bits accepted", 0);
    std::printf("written pairs %d, written-input overlaps %d\n", pairs, cross);
    return done("BF16_GUARDS");
}
'''

HARNESS_BF16_MATH = PRE_BF16 + r'''
static uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float bf(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static bool f_same(float a, float b) { return (std::isnan(a) && std::isnan(b)) || fb(a) == fb(b); }
static bool h_nan(uint16_t h) { return (h & 0x7FFFu) > 0x7C00u; }
static bool h_same(uint16_t a, uint16_t b) { return (h_nan(a) && h_nan(b)) || a == b; }
// The oracles: the compiler's IEEE-754 conversions (round to nearest even, subnormals kept). A NaN gives sign | 0x7E00
// in fp16 and 0x7FC0 in bf16, as c10::Half and c10::BFloat16 do.
static uint16_t o_f16(float f) {
    if (std::isnan(f)) return static_cast<uint16_t>(((fb(f) >> 16) & 0x8000u) | 0x7E00u);
    const _Float16 h = static_cast<_Float16>(f);
    uint16_t u; std::memcpy(&u, &h, 2); return u;
}
static uint16_t o_bf16(float f) {
    if (std::isnan(f)) return 0x7FC0u;
    const __bf16 h = static_cast<__bf16>(f);
    uint16_t u; std::memcpy(&u, &h, 2); return u;
}
static float o_from_f16(uint16_t h) { _Float16 x; std::memcpy(&x, &h, 2); return static_cast<float>(x); }
static float nmax(float a, float b) { return std::isnan(a) ? a : std::isnan(b) ? b : (a < b ? b : a); }
static float clamp_min(float v, float lo) { return std::isnan(v) || !(v < lo) ? v : lo; }

// Run fn(ctx) with the x86 FTZ and DAZ bits set: subnormal inputs and results of fp32 and fp64 operations become 0,
// as under --use_fast_math (CUDA) and -fgpu-flush-denormals-to-zero (ROCm, fp32 only)
#if defined(__SSE__)
static const bool kFtz = true;
__attribute__((noinline)) static void under_ftz(void (*fn)(void*), void* ctx) {
    const unsigned old = _mm_getcsr();
    _mm_setcsr(old | 0x8040u);
    void (*volatile f)(void*) = fn;
    f(ctx);
    _mm_setcsr(old);
}
#else
static const bool kFtz = false;
static void under_ftz(void (*fn)(void*), void* ctx) { fn(ctx); }
#endif

struct Bin { const std::vector<float>* a; const std::vector<float>* b; float (*fn)(float, float); std::vector<float>* out; };
static void bin_run(void* c) {
    Bin& x = *static_cast<Bin*>(c);
    for (size_t i = 0; i < x.a->size(); ++i) (*x.out)[i] = x.fn((*x.a)[i], (*x.b)[i]);
}
static float r_mul(float a, float b) { return a * b; }
static float r_div(float a, float b) { return a / b; }
static float r_add(float a, float b) { return a + b; }

// One row of mode "auto" as the kernel computes it: the header functions in the kernel's order (including the s == 1 fast path)
static bool emu_auto(const uint16_t* x, const float* sa, float sm, int64_t K, uint16_t* out, float* sc) {
    uint32_t amax = 0;
    for (int64_t k = 0; k < K; ++k) amax = pqx_bf16_umax(amax, x[k] & 0x7FFFu);
    if (pqx_bf16_auto_is_unit_scale(amax, sm)) {
        sc[0] = 1.0f;
        sc[1] = 1.0f;
        for (int64_t k = 0; k < K; ++k) out[k] = pqx_bf16_to_f16_off(x[k]);
        return true;
    }
    const float peak = pqx_bf16_peak(amax);
    float top = bf(0xFF800000u);
    for (int64_t b = 0; b < K / 128; ++b) {
        float lanes[kPqxBf16Lanes];
        for (int l = 0; l < kPqxBf16Lanes; ++l) lanes[l] = pqx_bf16_lane_sum(x, sa, b * 128 + l * kPqxBf16LaneCols, peak, sm, top);
        top = pqx_fmax_nan(top, pqx_bf16_block_bound(lanes));
    }
    pqx_bf16_row_scale(peak, sm, top, sc[0], sc[1]);
    const bool unit = pqx_bf16_fbits(sc[0]) == 0x3F800000u && pqx_bf16_fbits(sc[1]) == 0x3F800000u;
    for (int64_t k = 0; k < K; ++k) out[k] = unit ? pqx_bf16_to_f16_off(x[k]) : pqx_bf16_rescale_one(x[k], sc[0], sc[1]);
    return false;
}
// The same row from the formula, in plain host arithmetic: max over blocks of their means, times sqrt(128)
static void ref_auto(const uint16_t* x, const float* sa, float sm, int64_t K, uint16_t* out, float* sc) {
    std::vector<float> xf(K), norm(K);
    float peak = 0.0f, norm_max = -INFINITY, mean_max = -INFINITY;
    for (int64_t k = 0; k < K; ++k) { xf[k] = bf(static_cast<uint32_t>(x[k]) << 16); peak = nmax(peak, std::fabs(xf[k])); }
    peak = clamp_min(peak, 1.0f);
    for (int64_t k = 0; k < K; ++k) { norm[k] = (std::fabs(xf[k]) / peak) * (sa[k] / sm); norm_max = nmax(norm_max, norm[k]); }
    for (int64_t b = 0; b < K / 128; ++b) {
        float block = 0.0f;
        for (int l = 0; l < 16; ++l) {
            float lane = norm[b * 128 + l * 8];
            for (int i = 1; i < 8; ++i) lane = lane + norm[b * 128 + l * 8 + i];
            block = l ? block + lane : lane;
        }
        mean_max = nmax(mean_max, block / 128.0f);
    }
    const float bound = mean_max * static_cast<float>(std::sqrt(128.0));
    const float ratio = clamp_min(sm * nmax(norm_max, bound), 1.0f) / 49152.0f;
    double s = static_cast<double>(peak) * static_cast<double>(ratio);
    s = std::isnan(s) || !(s < 1.0) ? s : 1.0;
    sc[0] = static_cast<float>(std::sqrt(s));
    sc[1] = static_cast<float>(s / static_cast<double>(sc[0]));
    for (int64_t k = 0; k < K; ++k) out[k] = o_f16((xf[k] / sc[0]) / sc[1]);
}
static uint16_t ref_unscale(float y, bool scaled, float first, float second, bool biased, uint16_t bias) {
    float v = y;
    if (scaled) {
        const float lim = bf(0x7F7F0000u);
        v = (y * first) * second;
        v = std::isnan(v) ? v : v < -lim ? -lim : v > lim ? lim : v;
    }
    uint16_t o = o_bf16(v);
    return biased ? o_bf16(bf(static_cast<uint32_t>(o) << 16) + bf(static_cast<uint32_t>(bias) << 16)) : o;
}
struct Rows { int64_t M, K; const std::vector<uint16_t>* x; const std::vector<float>* sa; float sm; std::vector<uint16_t>* out; std::vector<float>* sc; long* fast; };
static void rows_run(void* c) {
    Rows& r = *static_cast<Rows*>(c);
    for (int64_t m = 0; m < r.M; ++m) {
        const bool fast = emu_auto(r.x->data() + m * r.K, r.sa->data(), r.sm, r.K, r.out->data() + m * r.K, r.sc->data() + 2 * m);
        if (r.fast && fast) ++(*r.fast);
    }
}
struct Elem { const std::vector<std::array<float, 6>>* in; std::vector<uint16_t>* out; };   // y, scaled, first, second, biased, bias
static void unscale_run(void* c) {
    Elem& e = *static_cast<Elem*>(c);
    for (size_t i = 0; i < e.in->size(); ++i) {
        const auto& q = (*e.in)[i];
        (*e.out)[i] = pqx_bf16_unscale_one(q[0], q[1] != 0, q[2], q[3], q[4] != 0, static_cast<uint16_t>(q[5]));
    }
}
struct Resc { const std::vector<std::array<float, 3>>* in; std::vector<uint16_t>* out; };   // x bits, first, second
static void rescale_run(void* c) {
    Resc& e = *static_cast<Resc*>(c);
    for (size_t i = 0; i < e.in->size(); ++i) {
        const auto& q = (*e.in)[i];
        (*e.out)[i] = pqx_bf16_rescale_one(static_cast<uint16_t>(q[0]), q[1], q[2]);
    }
}
static uint16_t bf16_bits(float f) { return static_cast<uint16_t>(fb(f) >> 16); }
static std::vector<uint16_t> make_x(int fam, int64_t n, std::mt19937_64& g) {
    std::vector<uint16_t> x(n);
    std::uniform_real_distribution<float> u(-1.0f, 1.0f);
    for (int64_t k = 0; k < n; ++k) {
        const uint64_t r = g();
        const uint16_t sign = static_cast<uint16_t>((r >> 40 & 1u) << 15);
        switch (fam) {
        case 0: x[k] = bf16_bits(u(g) * 8.0f); break;                                   // |x| < 8: s == 1
        case 1: x[k] = bf16_bits(u(g) * 3.0e5f); break;                                 // up to 3e5, past 65504: s > 1
        case 2: x[k] = static_cast<uint16_t>(sign | (0x7F00u + (r & 0x7Fu))); break;    // up to the bf16 maximum
        case 3: x[k] = static_cast<uint16_t>(sign | (r & 0x01FFu)); break;              // bf16 subnormals and tiny normals
        case 4: x[k] = sign; break;                                                     // +0 and -0
        case 5: x[k] = static_cast<uint16_t>(r); if ((x[k] & 0x7FFFu) > 0x7F80u) x[k] &= 0x807Fu; break;   // any but NaN
        case 6: x[k] = bf16_bits(60000.0f); break;                                      // one value: the block bound wins
        default: x[k] = bf16_bits(u(g) * 100.0f);
        }
    }
    if (fam == 7) x[n / 2] = 0x7FC1u;   // a NaN
    if (fam == 8) x[n - 1] = 0x7F80u;   // +Inf
    if (fam == 9) x[0] = 0xFF80u;       // -Inf
    return x;
}
static std::vector<float> make_suh(int fam, int64_t K, std::mt19937_64& g, float& sm) {
    std::vector<float> s(K);
    std::uniform_real_distribution<float> u(0.5f, 2.0f);
    float mx = 0.0f;
    for (float& v : s) {
        v = fam == 0 ? u(g) : fam == 1 ? 0.0f : fam == 2 ? u(g) * 1e30f : fam == 3 ? bf(static_cast<uint32_t>(g() & 0x7FFFFFu))
          : fam == 4 ? 1.0f : u(g) * 1e-3f;
        mx = v > mx ? v : mx;
    }
    sm = fam == 5 ? 0.0f : mx < 1.0f ? 1.0f : mx;   // the serving value suh_abs.amax().clamp(min=1); fam 5: suh_max 0
    return s;
}
int main() {
    std::mt19937_64 g(20261219);
    // conversions against the IEEE oracles: fp32 -> fp16 and bf16 over every upper 20 bits with the rounding-edge low bits,
    // and 2^24 random patterns; fp16 -> fp32 and bf16 -> fp16 (off, clamp) over every input
    long bad16 = 0, badb = 0, conv = 0;
    const auto one = [&] (uint32_t u) {
        const float f = bf(u);
        ++conv;
        bad16 += pqx_f32_to_f16(f) != o_f16(f);
        badb += pqx_f32_to_bf16(f) != o_bf16(f);
    };
    for (uint32_t hi = 0; hi < (1u << 20); ++hi)
        for (uint32_t lo : { 0x000u, 0x001u, 0x7FFu, 0x800u, 0x801u, 0xFFEu, 0xFFFu }) one((hi << 12) | lo);
    for (int i = 0; i < (1 << 24); ++i) one(static_cast<uint32_t>(g()));
    expect(bad16 == 0, "fp32 -> fp16 equals the IEEE conversion", (double) bad16);
    expect(badb == 0, "fp32 -> bf16 equals the IEEE conversion", (double) badb);
    long bad = 0;
    for (uint32_t h = 0; h < 65536; ++h) bad += !f_same(pqx_f16_to_f32(static_cast<uint16_t>(h)), o_from_f16(static_cast<uint16_t>(h)));
    expect(bad == 0, "fp16 -> fp32 exact", (double) bad);
    bad = 0;
    for (uint32_t x = 0; x < 65536; ++x) {
        const float f = bf(x << 16), c = std::isnan(f) ? f : f < -65504.0f ? -65504.0f : f > 65504.0f ? 65504.0f : f;
        bad += pqx_bf16_to_f16_off(static_cast<uint16_t>(x)) != o_f16(f);
        bad += pqx_bf16_to_f16_clamp(static_cast<uint16_t>(x)) != o_f16(c);
    }
    expect(bad == 0, "bf16 -> fp16, off and clamp, every bf16", (double) bad);
    std::printf("conversions: %ld fp32 patterns, 65536 fp16, 65536 bf16\n", conv);

    // positive control: the FTZ arm flushes
    float pr = -1.0f;
    struct P { float* out; } pc{ &pr };
    under_ftz([] (void* c) { volatile float a = FLT_MIN, b = 0.5f; *static_cast<P*>(c)->out = a * b; }, &pc);
    expect(!kFtz || pr == 0.0f, "control: FLT_MIN * 0.5 is 0 in the FTZ arm", pr);

    // fp32 *, / and + as IEEE gives them, in the IEEE arm and in the FTZ arm
    const uint32_t sp[] = { 0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x00000003u, 0x007FFFFFu, 0x00400000u, 0x00800000u,
                            0x80800000u, 0x00C00000u, 0x01000000u, 0x3F000000u, 0x3F800000u, 0xBF800000u, 0x3FC00000u, 0x40400000u,
                            0x47400000u, 0x477FE000u, 0x477FF000u, 0x7F7F0000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u,
                            0x7FC00000u, 0xFFC00000u, 0x7F800001u };
    std::vector<float> A, B;
    for (uint32_t a : sp) for (uint32_t b : sp) { A.push_back(bf(a)); B.push_back(bf(b)); }
    for (int i = 0; i < (1 << 20); ++i) {   // random: subnormal and small exponents, exponents near 1, any exponent
        uint32_t ab[2];
        for (uint32_t& v : ab) {
            const uint64_t r = g();
            const uint32_t sel = static_cast<uint32_t>(r >> 60), e = sel < 6 ? static_cast<uint32_t>(r >> 32) % 4u
                               : sel < 11 ? 100u + static_cast<uint32_t>(r >> 32) % 60u : static_cast<uint32_t>(r >> 32) % 256u;
            v = (static_cast<uint32_t>(r & 1u) << 31) | (e << 23) | static_cast<uint32_t>((r >> 1) & 0x7FFFFFu);
        }
        A.push_back(bf(ab[0])); B.push_back(bf(ab[1]));
    }
    const size_t n_common = A.size();
    struct Op { const char* name; float (*fn)(float, float); float (*hw)(float, float); float (*ref)(float, float); };
    const Op ops[] = { { "fmul", pqx_bf16_fmul, pqx_bf16_fmul_hw, r_mul }, { "fdiv", pqx_bf16_fdiv, pqx_bf16_fdiv_hw, r_div },
                       { "fadd", pqx_bf16_fadd, pqx_bf16_fadd_hw, r_add } };
    for (const Op& op : ops) {
        std::vector<float> a(A), b(B);
        for (int i = 0; i < (1 << 18); ++i) {   // results near the fp32 subnormal edge
            const uint64_t r = g();
            const uint32_t ea = 1u + static_cast<uint32_t>(r >> 32) % 254u, d = static_cast<uint32_t>(r >> 48) % 28u;
            const uint32_t ma = static_cast<uint32_t>(r & 0x7FFFFFu), mb = static_cast<uint32_t>((r >> 23) & 0x7FFFFFu);
            const int64_t eb = op.ref == r_mul ? 127 - (int64_t) ea + (int64_t) d - 24 : (int64_t) ea + 127 - (int64_t) d + 24;
            uint32_t ua = (ea << 23) | ma | (static_cast<uint32_t>(r >> 47 & 1u) << 31);
            uint32_t ub = (static_cast<uint32_t>(eb < 0 ? 0 : eb > 254 ? 254 : eb) << 23) | mb;
            if (op.ref == r_add) { ua = (static_cast<uint32_t>(r >> 32) % 4u << 23) | ma; ub = (ua ^ 0x80000000u) + static_cast<uint32_t>(d) - 14u; }
            a.push_back(bf(ua)); b.push_back(bf(ub));
        }
        std::vector<float> want(a.size()), ieee(a.size()), ftz(a.size()), hw(a.size());
        for (size_t i = 0; i < a.size(); ++i) want[i] = op.ref(a[i], b[i]);
        Bin c1{ &a, &b, op.fn, &ieee }, c2{ &a, &b, op.fn, &ftz }, c3{ &a, &b, op.hw, &hw };
        bin_run(&c1);
        under_ftz(bin_run, &c2);
        under_ftz(bin_run, &c3);
        long d_ieee = 0, d_ftz = 0, d_hw = 0, sub = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            d_ieee += !f_same(want[i], ieee[i]);
            d_ftz += !f_same(want[i], ftz[i]);
            d_hw += !f_same(want[i], hw[i]);
            sub += std::fpclassify(want[i]) == FP_SUBNORMAL;
        }
        expect(d_ieee == 0, "IEEE arm equals IEEE", (double) d_ieee);
        expect(d_ftz == 0, "FTZ arm equals IEEE", (double) d_ftz);
        expect(!kFtz || d_hw > 0, "control: the bare hardware operation differs in the FTZ arm", (double) d_hw);
        std::printf("%s: %zu pairs (%zu common), %ld subnormal results; FTZ arm differs: bare %ld, checked %ld\n", op.name, a.size(),
                    n_common, sub, d_hw, d_ftz);
    }

    // NaN-keeping max and clamp
    long mb = 0;
    for (uint32_t a : sp)
        for (uint32_t b : sp) {
            const float m = pqx_fmax_nan(bf(a), bf(b)), o = nmax(bf(a), bf(b));
            mb += !(f_same(m, o) || (m == 0.0f && o == 0.0f));   // the sign of max(+0, -0) is not part of the contract
            const float c = pqx_fclamp_nan(bf(a), -65504.0f, 65504.0f), oc = std::isnan(bf(a)) ? bf(a) : std::fmin(std::fmax(bf(a), -65504.0f), 65504.0f);
            mb += !f_same(c, oc);
        }
    expect(mb == 0, "NaN-keeping max and clamp", (double) mb);

    // every bf16 x / first / second to fp16, and every bf16 bias of the unscale, in both arms
    const float pairs[][2] = { { 1.0f, 1.0f }, { 1.5f, 1.25f }, { 3.0f, 7.0f }, { 1e18f, 1e18f }, { 1.8446744e19f, 3.4e19f },
                               { 0.5f, 0.75f }, { NAN, NAN }, { INFINITY, NAN } };
    std::vector<std::array<float, 3>> rin;
    for (const auto& p : pairs) for (uint32_t x = 0; x < 65536; ++x) rin.push_back({ static_cast<float>(x), p[0], p[1] });
    std::vector<uint16_t> r_ieee(rin.size()), r_ftz(rin.size());
    Resc q1{ &rin, &r_ieee }, q2{ &rin, &r_ftz };
    rescale_run(&q1);
    under_ftz(rescale_run, &q2);
    long rb = 0;
    for (size_t i = 0; i < rin.size(); ++i) {
        const uint16_t want = o_f16((bf(static_cast<uint32_t>(rin[i][0]) << 16) / rin[i][1]) / rin[i][2]);
        rb += !h_same(want, r_ieee[i]) + !h_same(want, r_ftz[i]);
    }
    expect(rb == 0, "rescale of every bf16 by (first, second), both arms", (double) rb);
    const float ys[] = { 0.0f, -0.0f, 1.0f, -1.0f, 3.14159f, 1e-40f, -1.4e-45f, 1.2e-38f, 1e38f, -3e38f, FLT_MAX, INFINITY, -INFINITY,
                         NAN, 65504.0f, 0.1f, 6e-39f };
    const float sc[][2] = { { 1.0f, 1.0f }, { 1.5f, 1.25f }, { 1e18f, 1e18f }, { 0.5f, 3.0f }, { NAN, NAN }, { 1.1e-19f, 1.1e-19f } };
    std::vector<std::array<float, 6>> uin;
    for (float y : ys)
        for (const auto& s : sc)
            for (int scaled = 0; scaled < 2; ++scaled) {
                uin.push_back({ y, (float) scaled, s[0], s[1], 0.0f, 0.0f });
                for (uint32_t bias = 0; bias < 65536; bias += 7) uin.push_back({ y, (float) scaled, s[0], s[1], 1.0f, (float) bias });
            }
    for (uint32_t h = 0; h < 65536; ++h)   // fp16 y without a scale, with and without a bias
        for (uint32_t bias : { 0u, 0x8000u, 0x0001u, 0x3F80u, 0x7F7Fu, 0xFF80u, 0x7FC0u })
            uin.push_back({ pqx_f16_to_f32(static_cast<uint16_t>(h)), 0.0f, 1.0f, 1.0f, bias == 0u ? 0.0f : 1.0f, (float) bias });
    std::vector<uint16_t> u_ieee(uin.size()), u_ftz(uin.size());
    Elem e1{ &uin, &u_ieee }, e2{ &uin, &u_ftz };
    unscale_run(&e1);
    under_ftz(unscale_run, &e2);
    long ub = 0;
    for (size_t i = 0; i < uin.size(); ++i) {
        const auto& q = uin[i];
        const uint16_t want = ref_unscale(q[0], q[1] != 0, q[2], q[3], q[4] != 0, static_cast<uint16_t>(q[5]));
        ub += (want != u_ieee[i]) + (want != u_ftz[i]);
    }
    expect(ub == 0, "unscale and bias, fp32 and fp16 y, both arms", (double) ub);
    std::printf("rescale cases %zu, unscale cases %zu\n", rin.size(), uin.size());

    // closed-form s == 1 fast-path predicate: boundaries, special values, and worst-case adversarial rows
    const uint16_t b4344 = bf16_bits(4344.0f);   // 4320 in bf16 (0x4587), exact <= 4344; next bf16 is 4352 (0x4588) > 4344
    expect(pqx_bf16_auto_is_unit_scale(0u, 1.0f) && pqx_bf16_auto_is_unit_scale(0u, FLT_MAX),
           "fast path accepts zero row for finite suh_max >= 1", 0);
    expect(pqx_bf16_auto_is_unit_scale(0x0001u, 1e38f), "fast path accepts subnormal amax with large finite suh_max", 0);
    expect(pqx_bf16_auto_is_unit_scale(b4344, 1.0f) && !pqx_bf16_auto_is_unit_scale(b4344 + 1u, 1.0f),
           "fast path boundary at 4344 (bf16 4320 accepted, 4352 refused)", (double) b4344);
    expect(pqx_bf16_auto_is_unit_scale(bf16_bits(2896.0f), 1.5f) &&
           !pqx_bf16_auto_is_unit_scale(bf16_bits(2896.0f), std::nextafter(1.5f, INFINITY)),
           "fast path exact 1-ULP boundary at 2896 * 1.5 == 4344.0f", 0);
    for (uint32_t bad_a : { 0x7F80u, 0x7F81u, 0x7FC0u, 0x7FFFu })
        expect(!pqx_bf16_auto_is_unit_scale(bad_a, 1.0f), "fast path refuses Inf/NaN amax", (double) bad_a);
    for (float bad_sm : { -1.0f, -0.0f, 0.0f, std::nextafter(1.0f, 0.0f), INFINITY, -INFINITY, NAN })
        expect(!pqx_bf16_auto_is_unit_scale(0u, bad_sm), "fast path refuses suh_max < 1, negative, Inf or NaN", bad_sm);
    for (float sm : { 1.0f, 1.5f, 4344.0f / 4320.0f, 100.0f, 1e10f }) {
        // Worst-case row under contract 0 <= suh_abs[k] <= suh_max: every element at max admissible |x| and suh_abs[k] == sm
        const uint16_t hi_x = bf16_bits(4344.0f / sm);
        if ((hi_x & 0x7FFFu) >= 0x7F80u || !pqx_bf16_auto_is_unit_scale(hi_x, sm)) continue;
        std::vector<uint16_t> ax(256, hi_x), ao1(256), ao2(256), aw(256);
        std::vector<float> asa(256, sm), as1(2), as2(2), aws(2);
        ref_auto(ax.data(), asa.data(), sm, 256, aw.data(), aws.data());
        long f1 = 0, f2 = 0;
        Rows r1{ 1, 256, &ax, &asa, sm, &ao1, &as1, &f1 }, r2{ 1, 256, &ax, &asa, sm, &ao2, &as2, &f2 };
        rows_run(&r1);
        under_ftz(rows_run, &r2);
        long ad = (aws[0] != 1.0f) + (aws[1] != 1.0f) + !f_same(aws[0], as1[0]) + !f_same(aws[1], as1[1]) +
                  !f_same(aws[0], as2[0]) + !f_same(aws[1], as2[1]) + (f1 != 1) + (f2 != 1);
        for (int64_t k = 0; k < 256; ++k) ad += !h_same(aw[k], ao1[k]) + !h_same(aw[k], ao2[k]);
        expect(ad == 0, "worst-case boundary row at amax * suh_max <= 4344 is bit-exact s == 1 in both arms", (double) ad);
    }

    // rows of mode "auto": every value family x suh family x K x M, against the formula, in both arms
    long rows = 0, s1 = 0, sg = 0, sn = 0, fast_ieee = 0, fast_ftz = 0, row_bad = 0;
    for (int64_t K : { 128, 256, 384, 4096 })
        for (int64_t M : { 1, 3, 5 })
            for (int xf = 0; xf < 10; ++xf)
                for (int sf = 0; sf < 6; ++sf) {
                    float sm = 0.0f;
                    const std::vector<uint16_t> x = make_x(xf, M * K, g);
                    const std::vector<float> sa = make_suh(sf, K, g, sm);
                    std::vector<uint16_t> want(M * K), o1(M * K), o2(M * K);
                    std::vector<float> ws(2 * M), s1v(2 * M), s2v(2 * M);
                    for (int64_t m = 0; m < M; ++m) ref_auto(x.data() + m * K, sa.data(), sm, K, want.data() + m * K, ws.data() + 2 * m);
                    Rows c1{ M, K, &x, &sa, sm, &o1, &s1v, &fast_ieee }, c2{ M, K, &x, &sa, sm, &o2, &s2v, &fast_ftz };
                    rows_run(&c1);
                    under_ftz(rows_run, &c2);
                    for (int64_t m = 0; m < M; ++m) {
                        ++rows;
                        long d = 0;
                        for (int i = 0; i < 2; ++i) d += !f_same(ws[2 * m + i], s1v[2 * m + i]) + !f_same(ws[2 * m + i], s2v[2 * m + i]);
                        for (int64_t k = 0; k < K; ++k) d += !h_same(want[m * K + k], o1[m * K + k]) + !h_same(want[m * K + k], o2[m * K + k]);
                        row_bad += d != 0;
                        if (d && row_bad <= 5)
                            std::printf("row K=%lld M=%lld xf=%d sf=%d m=%lld: %ld differences\n", (long long) K, (long long) M, xf, sf, (long long) m, d);
                        const float f = ws[2 * m];
                        (std::isnan(f) ? sn : f == 1.0f && ws[2 * m + 1] == 1.0f ? s1 : sg) += 1;
                    }
                }
    expect(row_bad == 0, "auto rows equal the formula, both arms", (double) row_bad);
    expect(s1 > 0 && sg > 0 && sn > 0 && fast_ieee > 0 && fast_ieee == fast_ftz,
           "rows with s == 1 (including fast path), s > 1 and NaN all occur identically in both arms", (double) fast_ieee);
    std::printf("auto rows %ld: s == 1 %ld (fast %ld), s > 1 %ld, NaN %ld\n", rows, s1, fast_ieee, sg, sn);
    return done("BF16_MATH");
}
'''


HARNESS_BF16_ROTATIONS = PRE_BF16 + r'''
int main() {
    for (size_t i = 0; i < 4; ++i) {
        const std::string s = "suhs[" + std::to_string(i) + "] is required", v = "svhs[" + std::to_string(i) + "] is required";
        expect(!refused([&] { pqx_bf16_check_rotations(i, true, true, "bf16"); }), "suh and svh given: accepted", (double) i);
        expect(reason([&] { pqx_bf16_check_rotations(i, false, true, "bf16"); }).find(s) != std::string::npos,
               "a None suh refused by name", (double) i);
        expect(reason([&] { pqx_bf16_check_rotations(i, true, false, "bf16"); }).find(v) != std::string::npos,
               "a None svh refused by name", (double) i);
        expect(reason([&] { pqx_bf16_check_rotations(i, false, false, "bf16"); }).find(s) != std::string::npos,
               "a None suh and svh refused", (double) i);
    }
    return done("BF16_ROTATIONS");
}
'''

HARNESS_BF16_DEVICE = PRE_BF16 + r'''
static_assert(kPqxBf16MaxGemmDevices == @MAX_DEVICES@, "the device bound differs from MAX_DEVICES of exl3_devctx.cuh");
static_assert(kPqxBf16GemmTileRowsMax == @TILE_ROWS_MAX@, "the row tile bound differs from the exl3_gemm shapes");
int main() {
    for (int64_t d : { 0, 1, 15 })
        expect(!refused([&] { pqx_bf16_check_gemm_device(d, "bf16"); }), "device ordinal in [0, 16) accepted", (double) d);
    for (int64_t d : { int64_t(-1), int64_t(16), int64_t(64), std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max() })
        expect(reason([&] { pqx_bf16_check_gemm_device(d, "bf16"); }).find("(got " + std::to_string(d) + ")") != std::string::npos,
               "device ordinal outside [0, 16) refused with its value", (double) d);
    return done("BF16_DEVICE");
}
'''

# The per-device order of pqx_multi_gemv_bf16 on ROCm, with fake device calls: each call gives its log of device calls
# and launches, then " | " and the refusal or the exception, if any.
HARNESS_BF16_ORDER = PRE_BF16 + r'''
struct Ops {
    int warp = 32, capturing_stream = -1, events = 0, prewarms = 0;
    bool fail_new = false, fail_prewarm = false, fail_wait = false, fail_record = false;
    std::vector<std::string> log;
    int warp_size() { log.push_back("warp"); return warp; }
    bool capturing(int s) const { return s == capturing_stream; }
    void prewarm(int s) { ++prewarms; log.push_back("prewarm " + std::to_string(s)); if (fail_prewarm) throw std::runtime_error("prewarm failed"); }
    int new_event() { log.push_back("new"); if (fail_new) throw std::runtime_error("new_event failed"); return 100 + events++; }
    void wait(int s, int e) { log.push_back("wait " + std::to_string(s) + " " + std::to_string(e)); if (fail_wait) throw std::runtime_error("wait failed"); }
    void record(int e, int s) { log.push_back("record " + std::to_string(e) + " " + std::to_string(s)); if (fail_record) throw std::runtime_error("record failed"); }
};
using Order = PqxBf16DeviceOrder<int, int>;
static std::string call(Order& o, Ops& ops, int s, bool throws = false) {
    ops.log.clear();
    const std::string r = reason([&] {
        pqx_bf16_ordered(o, s, ops, 3, "bf16", [&] { ops.log.push_back("launch"); if (throws) throw std::runtime_error("launch failed"); });
    });
    std::string out;
    for (const std::string& l : ops.log) out += (out.empty() ? "" : ", ") + l;
    return r.empty() ? out : out + " | " + r;
}
static void is(const std::string& got, const std::string& want, const char* what) {
    expect(got == want, what, 0);
    if (got != want) std::printf("  got  [%s]\n  want [%s]\n", got.c_str(), want.c_str());
}
static bool has(const std::string& got, const char* part) { return got.find(part) != std::string::npos; }
int main() {
    Order o;
    Ops ops;
    ops.capturing_stream = 1;
    std::string r = call(o, ops, 1);
    expect(r.rfind("warp | ", 0) == 0 && has(r, "first call on device 3") && has(r, "outside graph capture") && !o.warm &&
           !o.has_event && !o.has_tail && !o.faulted && ops.prewarms == 0, "cold: a capturing stream refused before any launch", 0);
    ops.capturing_stream = -1;
    ops.warp = 64;
    r = call(o, ops, 1);
    expect(r.rfind("warp | ", 0) == 0 && has(r, "32-lane waves") && has(r, "warpSize 64") && !o.warm && !o.has_event && ops.prewarms == 0,
           "cold: warpSize 64 refused before any launch", 0);
    ops.warp = 32;
    ops.fail_new = true;
    is(call(o, ops, 1), "warp, new | new_event failed", "cold: event creation failure happens before prewarm and launch");
    expect(!o.warm && !o.has_event && !o.has_tail && !o.faulted && ops.prewarms == 0, "failed event creation leaves clean state", 0);
    ops.fail_new = false;
    is(call(o, ops, 1), "warp, new, prewarm 1, launch, record 100 1", "cold eager call: event before prewarm and launch, then record");
    expect(o.warm && o.has_event && o.has_tail && !o.faulted && o.tail_stream == 1 && o.tail == 100, "the first completed call warms the device", 0);
    is(call(o, ops, 1), "launch, record 100 1", "same stream: no wait, the tail recorded again");
    is(call(o, ops, 2), "wait 2 100, launch, record 100 2", "another stream: wait for the tail first, then record");
    expect(o.tail_stream == 2, "the tail moves to the stream of the last eager call", 0);
    ops.capturing_stream = 3;
    is(call(o, ops, 3), "launch", "warm capture: no external wait or record");
    expect(o.tail_stream == 2 && o.has_tail, "a capture leaves the tail", 0);
    ops.capturing_stream = -1;
    is(call(o, ops, 2), "launch, record 100 2", "eager call on the tail stream after a capture: no wait");
    is(call(o, ops, 1, true), "wait 1 100, launch, record 100 1 | launch failed", "a launch that throws still records its tail");
    expect(o.tail_stream == 1 && o.warm && !o.faulted, "the tail follows the failed call", 0);
    expect(ops.events == 1 && ops.prewarms == 1, "one event and one prewarm for the device", 0);

    // Cold prewarm failure (e.g. slot 0 allocation failed): never launches, never marks warm, refuses capture
    Order p;
    Ops pops;
    pops.fail_prewarm = true;
    is(call(p, pops, 1), "warp, new, prewarm 1, record 100 1 | prewarm failed", "failed prewarm refuses before launch");
    expect(!p.warm && p.has_event && p.has_tail && !p.faulted && p.tail_stream == 1, "failed prewarm leaves device cold", 0);
    pops.capturing_stream = 2;
    r = call(p, pops, 2);
    expect(r.rfind("warp | ", 0) == 0 && has(r, "outside graph capture"), "capture still refused after failed prewarm", 0);
    pops.capturing_stream = -1;
    pops.fail_prewarm = false;
    is(call(p, pops, 2), "warp, wait 2 100, prewarm 2, launch, record 100 2", "retry waits on previous tail before prewarm");
    expect(p.warm && !p.faulted, "device warms once prewarm and launch succeed", 0);

    // Cold call whose launch throws: retry on another stream waits BEFORE prewarm
    Order c;
    Ops cops;
    is(call(c, cops, 1, true), "warp, new, prewarm 1, launch, record 100 1 | launch failed", "cold call whose launch throws");
    expect(!c.warm && c.has_tail && c.tail_stream == 1, "a failed cold call records its tail but does not warm the device", 0);
    cops.capturing_stream = 2;
    r = call(c, cops, 2);
    expect(r.rfind("warp | ", 0) == 0 && has(r, "outside graph capture"), "capture still refused after a failed cold call", 0);
    cops.capturing_stream = -1;
    is(call(c, cops, 2), "warp, wait 2 100, prewarm 2, launch, record 100 2", "the next eager call orders before prewarm and launch");
    expect(c.warm, "then the device is warm", 0);

    // Record failure after launch: device is faulted; all subsequent eager and capture calls refused without launching
    Order f;
    Ops fops;
    is(call(f, fops, 1), "warp, new, prewarm 1, launch, record 100 1", "warm device before record failure");
    fops.fail_record = true;
    is(call(f, fops, 1), "launch, record 100 1 | record failed", "record failure propagates");
    expect(f.faulted && !f.has_tail, "record failure marks device faulted and clears tail", 0);
    fops.fail_record = false;
    r = call(f, fops, 1);
    expect(r.rfind(" | ", 0) == 0 && has(r, "ordering event record failed on device 3"), "faulted: same-stream eager refused without launch", 0);
    r = call(f, fops, 2);
    expect(r.rfind(" | ", 0) == 0 && has(r, "ordering event record failed on device 3"), "faulted: cross-stream eager refused without launch", 0);
    fops.capturing_stream = 3;
    r = call(f, fops, 3);
    expect(r.rfind(" | ", 0) == 0 && has(r, "ordering event record failed on device 3"), "faulted: capture refused without launch", 0);
    return done("BF16_ORDER");
}
'''


PRE_BF16_EPI = PRE_BF16 + r'''#include "pqx_gemv_bf16_epilogue.cuh"
static inline uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static inline float ff(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static inline bool has(const char* got, const char* want) { return want ? (got && std::strstr(got, want)) : got == nullptr; }
'''

HARNESS_BF16_EPI_GUARDS = PRE_BF16_EPI + r'''
static void want(const char* got, const char* w, const char* what) {
    ++cases;
    if (!has(got, w) && ++fail <= 40) std::printf("FAIL: %s: want [%s] got [%s]\n", what, w ? w : "null", got ? got : "null");
}

static PqxRescaleHadParams base_p() {
    PqxRescaleHadParams p{};
    p.x = reinterpret_cast<const uint16_t*>(0x100000); p.suh_abs = reinterpret_cast<const float*>(0x110000);
    p.suh_max = reinterpret_cast<const float*>(0x120000); p.suh[0] = reinterpret_cast<const uint16_t*>(0x130000);
    p.suh[1] = reinterpret_cast<const uint16_t*>(0x140000); p.scale = reinterpret_cast<float*>(0x150000);
    p.a_had = reinterpret_cast<float*>(0x200000); p.sa_part = reinterpret_cast<float*>(0x300000);
    p.M = 2; p.K = 256; p.num_suh = 2; p.mode = kPqxEpiAuto;
    return p;
}

// M = 4, K = 256 (16 k tiles), two leaves (n_pad 256 and 128), out_cols = 256 + 100
static PqxStackedGemvDesc base_d() {
    PqxStackedGemvDesc d{};
    d.num_leaves = 2; d.M = 4; d.K = 256; d.out_cols = 356; d.num_suh = 2; d.ksplit = 1;
    d.leaf[0] = { reinterpret_cast<const uint32_t*>(0x1000000), reinterpret_cast<const uint16_t*>(0x2000000), nullptr, 256, 256, 0, 4, 0, 0 };
    d.leaf[1] = { reinterpret_cast<const uint32_t*>(0x3000000), reinterpret_cast<const uint16_t*>(0x4000000),
                  reinterpret_cast<const uint16_t*>(0x5000000), 128, 100, 256, 7, 1, 0 };
    d.a_had = reinterpret_cast<const float*>(0x6000000); d.sa_part = reinterpret_cast<const float*>(0x7000000);
    d.scale = reinterpret_cast<const float*>(0x8000000); d.out = reinterpret_cast<uint16_t*>(0x9000000);
    return d;
}

static int ks_of(int64_t groups, int64_t K, int64_t M, int64_t bytes, int64_t sms, int64_t req, const char** why) {
    return pqx_epi_choose_ksplit(groups, K, M, bytes, sms, req, why);
}

int main() {
    struct RCase { const char* w; void (*mut)(PqxRescaleHadParams&); };
    const RCase rc[] = {
        { nullptr, [] (PqxRescaleHadParams&) {} },
        { "M must", [] (PqxRescaleHadParams& p) { p.M = 0; } },
        { "M must", [] (PqxRescaleHadParams& p) { p.M = 9; } },
        { "K must", [] (PqxRescaleHadParams& p) { p.K = 0; } },
        { "K must", [] (PqxRescaleHadParams& p) { p.K = 200; } },
        { "K must", [] (PqxRescaleHadParams& p) { p.K = 16384 + 128; } },
        { "num_suh", [] (PqxRescaleHadParams& p) { p.num_suh = 0; } },
        { "num_suh", [] (PqxRescaleHadParams& p) { p.num_suh = 5; } },
        { "mode", [] (PqxRescaleHadParams& p) { p.mode = 3; } },
        { "mode auto only", [] (PqxRescaleHadParams& p) { p.suh_abs = nullptr; } },
        { "mode auto only", [] (PqxRescaleHadParams& p) { p.mode = kPqxEpiClamp; } },
        { "suh[j] is required", [] (PqxRescaleHadParams& p) { p.suh[1] = nullptr; } },
        { "a_had", [] (PqxRescaleHadParams& p) { p.a_had = reinterpret_cast<float*>(0x200008); } },
        { "suh[j]", [] (PqxRescaleHadParams& p) { p.suh[0] = reinterpret_cast<const uint16_t*>(0x130002); } },
        { "scale", [] (PqxRescaleHadParams& p) { p.scale = reinterpret_cast<float*>(0x150002); } },
        { "overlaps an input", [] (PqxRescaleHadParams& p) { p.a_had = reinterpret_cast<float*>(0x100000); } },
        { "written buffers overlap", [] (PqxRescaleHadParams& p) { p.scale = reinterpret_cast<float*>(0x300000); } },
        { "overlaps an input", [] (PqxRescaleHadParams& p) { p.sa_part = reinterpret_cast<float*>(0x110010); } },
    };
    for (const RCase& c : rc) { PqxRescaleHadParams p = base_p(); c.mut(p); want(pqx_rescale_had128_check(p), c.w, "rescale"); }
    { PqxRescaleHadParams p = base_p(); p.mode = kPqxEpiOff; p.suh_abs = nullptr; p.suh_max = nullptr; p.scale = nullptr;
      want(pqx_rescale_had128_check(p), nullptr, "rescale off"); }

    struct DCase { const char* w; void (*mut)(PqxStackedGemvDesc&); };
    const DCase dc[] = {
        { nullptr, [] (PqxStackedGemvDesc&) {} },
        { "num_leaves", [] (PqxStackedGemvDesc& d) { d.num_leaves = 0; } },
        { "num_leaves", [] (PqxStackedGemvDesc& d) { d.num_leaves = 5; } },
        { "M must", [] (PqxStackedGemvDesc& d) { d.M = 0; } },
        { "M must", [] (PqxStackedGemvDesc& d) { d.M = 9; } },
        { "K must", [] (PqxStackedGemvDesc& d) { d.K = 0; } },
        { "K must", [] (PqxStackedGemvDesc& d) { d.K = 300; } },
        { "num_suh", [] (PqxStackedGemvDesc& d) { d.num_suh = 0; } },
        { "num_suh", [] (PqxStackedGemvDesc& d) { d.num_suh = 5; } },
        { "num_suh * M * K", [] (PqxStackedGemvDesc& d) { d.K = 128 * 4194304; } },
        { "ksplit must", [] (PqxStackedGemvDesc& d) { d.ksplit = 0; } },
        { "ksplit must", [] (PqxStackedGemvDesc& d) { d.ksplit = 17; } },
        { "ksplit must", [] (PqxStackedGemvDesc& d) { d.K = 128; d.ksplit = 9; } },
        { "k2", [] (PqxStackedGemvDesc& d) { d.leaf[0].k2 = 2; } },
        { "k2", [] (PqxStackedGemvDesc& d) { d.leaf[1].k2 = 13; } },
        { "n_pad", [] (PqxStackedGemvDesc& d) { d.leaf[0].n_pad = 0; } },
        { "n_pad", [] (PqxStackedGemvDesc& d) { d.leaf[1].n_pad = 192; d.leaf[1].width = 100; } },
        { "width", [] (PqxStackedGemvDesc& d) { d.leaf[1].width = 0; } },
        { "width", [] (PqxStackedGemvDesc& d) { d.leaf[1].width = 129; } },
        { "pass out_cols", [] (PqxStackedGemvDesc& d) { d.leaf[1].col_offset = 257; } },
        { "pass out_cols", [] (PqxStackedGemvDesc& d) { d.leaf[0].col_offset = -1; } },
        { "a_had_idx", [] (PqxStackedGemvDesc& d) { d.leaf[1].a_had_idx = 2; } },
        { "a_had_idx", [] (PqxStackedGemvDesc& d) { d.leaf[0].a_had_idx = -1; } },
        { "trellis and svh", [] (PqxStackedGemvDesc& d) { d.leaf[0].trellis = nullptr; } },
        { "trellis and svh", [] (PqxStackedGemvDesc& d) { d.leaf[1].svh = nullptr; } },
        { "overlap", [] (PqxStackedGemvDesc& d) { d.leaf[1].col_offset = 200; } },
        { "sum to out_cols", [] (PqxStackedGemvDesc& d) { d.out_cols = 400; } },
        { "out_cols must be positive", [] (PqxStackedGemvDesc& d) { d.out_cols = 0; } },
        { "out", [] (PqxStackedGemvDesc& d) { d.out = nullptr; } },
        { "out", [] (PqxStackedGemvDesc& d) { d.out = reinterpret_cast<uint16_t*>(0x9000001); } },
        { "trellis word count", [] (PqxStackedGemvDesc& d) { d.K = 16384; d.M = 1; d.num_suh = 1; d.leaf[1].a_had_idx = 0;
                                                             d.leaf[0].n_pad = 1 << 20; d.leaf[0].width = 256; d.leaf[0].k2 = 12; } },
        { "a_had", [] (PqxStackedGemvDesc& d) { d.a_had = reinterpret_cast<const float*>(0x6000004); } },
        { "svh", [] (PqxStackedGemvDesc& d) { d.leaf[0].svh = reinterpret_cast<const uint16_t*>(0x2000002); } },
        { "trellis", [] (PqxStackedGemvDesc& d) { d.leaf[1].trellis = reinterpret_cast<const uint32_t*>(0x3000004); } },
        { "scale", [] (PqxStackedGemvDesc& d) { d.scale = reinterpret_cast<const float*>(0x8000002); } },
        { "overlaps an input", [] (PqxStackedGemvDesc& d) { d.out = reinterpret_cast<uint16_t*>(0x6000100); } },
        { "overlaps an input", [] (PqxStackedGemvDesc& d) { d.out = reinterpret_cast<uint16_t*>(0x1000010); } },
        { "overlaps an input", [] (PqxStackedGemvDesc& d) { d.out = reinterpret_cast<uint16_t*>(0x5000000); } },
        // split-K: the partial sums are a written buffer of ksplit * M * total_groups * 512 bytes, 16-byte aligned
        { "splitk", [] (PqxStackedGemvDesc& d) { d.ksplit = 2; } },
        { "splitk", [] (PqxStackedGemvDesc& d) { d.ksplit = 2; d.splitk = reinterpret_cast<float*>(0xA000004); } },
        { nullptr, [] (PqxStackedGemvDesc& d) { d.ksplit = 2; d.splitk = reinterpret_cast<float*>(0xA000000); } },
        { nullptr, [] (PqxStackedGemvDesc& d) { d.ksplit = 16; d.splitk = reinterpret_cast<float*>(0xA000000); } },
        { "overlaps an input", [] (PqxStackedGemvDesc& d) { d.ksplit = 3; d.splitk = reinterpret_cast<float*>(0x6000000 - 3 * 4 * 3 * 512 + 16); } },
        { "written buffers overlap", [] (PqxStackedGemvDesc& d) { d.ksplit = 2; d.splitk = reinterpret_cast<float*>(0x9000000 - 4096); } },
        { nullptr, [] (PqxStackedGemvDesc& d) { d.ksplit = 2; d.splitk = reinterpret_cast<float*>(0x9000000 - 2 * 4 * 3 * 512); } },
    };
    for (const DCase& c : dc) { PqxStackedGemvDesc d = base_d(); c.mut(d); want(pqx_epilogue_check_desc(d), c.w, "desc"); }
    { PqxStackedGemvDesc d = base_d(); want(pqx_epilogue_check_desc(d), nullptr, "desc groups");
      expect(d.total_groups == 3 && d.leaf[0].group_begin == 0 && d.leaf[1].group_begin == 2, "total_groups and group_begin", 0);
      expect(pqx_epi_leaf_of(d, 0) == 0 && pqx_epi_leaf_of(d, 1) == 0 && pqx_epi_leaf_of(d, 2) == 1, "leaf of a group", 0); }

    // The split-K chooser at 48 multiprocessors on dense decode shapes (k2 = 10, 5 bits). Expected: the blocks of one
    // pass (N / 128 groups, M in row chunks of 1, 2 or 4) fill 48 SMs or the call stays at 1; N >= 6144 always stays 1.
    const char* why = nullptr;
    const int64_t sms = 48;
    long auto_split = 0, auto_one = 0;
    for (int64_t N : { 512, 1024, 2048, 4096, 6144, 248320 })
        for (int64_t K : { 2048, 4096, 6144 })
            for (int64_t M = 1; M <= 8; ++M) {
                const int64_t bytes = K / 16 * N * 10, tiles_k = K / 16, groups = N / 128;
                const int64_t rows = M <= 1 ? 1 : M <= 2 ? 2 : 4, base = groups * ((M + rows - 1) / rows);
                const int ks = ks_of(groups, K, M, bytes, sms, 0, &why);
                expect(why == nullptr && ks >= 1 && ks <= 16 && ks <= tiles_k / 16, "auto ksplit in [1, min(16, K / 256)]", ks);
                expect(ks == 1 || base < sms, "auto split only when one pass has fewer blocks than SMs", ks);
                expect(N < 6144 || ks == 1, "N >= 6144 stays at ksplit 1 on 48 SMs", ks);
                expect(base >= sms || ks > 1, "N <= 4096 with fewer blocks than SMs splits", ks);
                expect(ks == 1 || base * ks >= sms || ks == 16 || ks == tiles_k / 16, "the split fills the SMs or hits a cap", ks);
                expect(ks <= 2 || base * (ks - 1) < sms, "the split is the smallest that fills the SMs", ks);
                (ks > 1 ? auto_split : auto_one) += 1;
            }
    // Hand-computed points: ceil(48 / base), capped by 16 and by K / 256
    expect(ks_of(4, 2048, 1, 2048 / 16 * 512 * 10, sms, 0, &why) == 8, "N 512 K 2048 M 1 -> 8 (cap K / 256)", 0);
    expect(ks_of(8, 4096, 1, 4096 / 16 * 1024 * 10, sms, 0, &why) == 6, "N 1024 K 4096 M 1 -> 6", 0);
    expect(ks_of(32, 2048, 1, 2048 / 16 * 4096 * 10, sms, 0, &why) == 2, "N 4096 K 2048 M 1 -> 2", 0);
    expect(ks_of(32, 2048, 8, 2048 / 16 * 4096 * 10, sms, 0, &why) == 1, "N 4096 K 2048 M 8 (64 blocks) -> 1", 0);
    expect(ks_of(16, 6144, 4, 6144 / 16 * 2048 * 10, sms, 0, &why) == 3, "N 2048 K 6144 M 4 -> 3", 0);
    expect(ks_of(4, 256, 1, 256 / 16 * 512 * 10, sms, 0, &why) == 1, "K 256 (16 k tiles) -> 1", 0);
    expect(ks_of(1, 512, 1, 512 / 16 * 128 * 3, sms, 0, &why) == 1, "12 KiB of trellis -> 1", 0);
    expect(ks_of(4, 2048, 1, 393216, sms, 0, &why) == 8, "trellis bytes at the threshold (K 2048, N 512, k2 6) split", 0);
    expect(ks_of(4, 2048, 1, 327680, sms, 0, &why) == 1, "trellis bytes below the threshold (k2 5) stay at 1", 0);
    expect(ks_of(4, 2048, 0, 393216, sms, 0, &why) == 1 && why == nullptr, "M 0 -> 1", 0);
    // Explicit ksplit and refusals
    expect(ks_of(4, 2048, 1, 0, 0, 1, &why) == 1 && why == nullptr, "explicit 1", 0);
    expect(ks_of(4, 256, 1, 0, 0, 16, &why) == 16 && why == nullptr, "explicit 16 at 16 k tiles", 0);
    expect(ks_of(4, 128, 1, 0, 0, 3, &why) == 3 && why == nullptr, "explicit 3 at 8 k tiles", 0);
    expect(ks_of(4, 128, 1, 0, 0, 9, &why) == 0 && has(why, "at most K / 16"), "explicit 9 at 8 k tiles refused", 0);
    expect(ks_of(4, 2048, 1, 0, 0, 17, &why) == 0 && has(why, "0 (auto) or in [1, 16]"), "explicit 17 refused", 0);
    expect(ks_of(4, 2048, 1, 0, 0, -1, &why) == 0 && has(why, "0 (auto) or in [1, 16]"), "explicit -1 refused", 0);
    expect(ks_of(4, 2048, 1, 393216, 0, 0, &why) == 0 && has(why, "num_sms"), "auto without SMs refused", 0);
    // Overflow guard at INT64_MAX multiprocessors (ceil(num_sms / base) = 1 + (num_sms - 1) / base)
    const int64_t i64_max = std::numeric_limits<int64_t>::max();
    for (int64_t base : { int64_t(1), int64_t(2), int64_t(3), int64_t(4) }) {
        expect(ks_of(base, 2048, 1, 393216, i64_max, 0, &why) == 8 && why == nullptr, "INT64_MAX SMs caps to 8 without overflow", static_cast<double>(base));
        expect(ks_of(base, 4096, 1, 393216, i64_max, 0, &why) == 16 && why == nullptr, "INT64_MAX SMs caps to 16 at K 4096", static_cast<double>(base));
    }

    // Workspace bytes: ksplit * M * (sum of n_pad) * 4, 0 at ksplit 1 or M 0, and refusals by name
    int64_t r = 0;
    const int64_t np1[1] = { 512 }, k1[1] = { 10 }, k1_6[1] = { 6 };
    expect(pqx_epi_workspace_bytes(1, 2048, np1, k1, 1, 48, 0, &r, &why) == 8 * 1 * 512 * 4 && r == 8, "auto bytes N 512", 0);
    expect(pqx_epi_workspace_bytes(1, 2048, np1, k1_6, 1, i64_max, 0, &r, &why) == 16384 && r == 8 && why == nullptr, "INT64_MAX SMs workspace bytes exact", 0);
    expect(pqx_epi_workspace_bytes(0, 2048, np1, k1, 1, 48, 0, &r, &why) == 0 && r == 1 && why == nullptr, "M 0 -> 0 bytes", 0);
    expect(pqx_epi_workspace_bytes(1, 2048, np1, k1, 1, 48, 1, &r, &why) == 0 && r == 1, "ksplit 1 -> 0 bytes", 0);
    expect(pqx_epi_workspace_bytes(3, 2048, np1, k1, 1, 48, 5, &r, &why) == 5 * 3 * 512 * 4 && r == 5, "explicit 5, M 3", 0);
    const int64_t np3[3] = { 2048, 512, 512 }, k3[3] = { 10, 10, 12 };
    for (int64_t M = 1; M <= 8; ++M) {
        const int64_t bytes = pqx_epi_workspace_bytes(M, 2048, np3, k3, 3, 48, 0, &r, &why);
        const int ks = ks_of(24, 2048, M, 2048 / 16 * (2048 * 10 + 512 * 10 + 512 * 12), 48, 0, &why);
        expect(r == ks && bytes == (ks > 1 ? ks * M * 3072 * 4 : 0), "workspace bytes follow the chooser (QKV stack)", static_cast<double>(M));
    }
    const int64_t big[4] = { 2147483520, 2147483520, 128, 128 }, bk[4] = { 12, 12, 12, 12 };
    expect(pqx_epi_workspace_bytes(8, 16384, big, bk, 4, 48, 16, &r, &why) == -1 && has(why, "groups"), "column overflow refused", 0);
    const int64_t bad_n[1] = { 100 }, bad_k[1] = { 13 };
    expect(pqx_epi_workspace_bytes(1, 2048, bad_n, k1, 1, 48, 0, &r, &why) == -1 && has(why, "n_pads"), "n_pad 100 refused", 0);
    expect(pqx_epi_workspace_bytes(1, 2048, np1, bad_k, 1, 48, 0, &r, &why) == -1 && has(why, "k2s"), "k2 13 refused", 0);
    expect(pqx_epi_workspace_bytes(9, 2048, np1, k1, 1, 48, 0, &r, &why) == -1 && has(why, "M must"), "M 9 refused", 0);
    expect(pqx_epi_workspace_bytes(-1, 2048, np1, k1, 1, 48, 0, &r, &why) == -1 && has(why, "M must"), "M -1 refused", 0);
    expect(pqx_epi_workspace_bytes(1, 16512, np1, k1, 1, 48, 0, &r, &why) == -1 && has(why, "K must"), "K 16512 refused", 0);
    expect(pqx_epi_workspace_bytes(1, 2048, np1, k1, 0, 48, 0, &r, &why) == -1 && has(why, "1 to 4 leaves"), "0 leaves refused", 0);
    expect(pqx_epi_workspace_bytes(1, 2048, np1, k1, 1, 48, 17, &r, &why) == -1 && has(why, "ksplit"), "ksplit 17 refused", 0);

    // Split-K partial stores of the kernel, (ks * M + row0 + q) * cols + 128 g + c for row0 + q < M, cover every slot of
    // the exact-size buffer once. RED: without the row mask, M = 3, 5, 6, 7 leave the buffer or write another row's slot.
    long red = 0;
    for (int M = 1; M <= 8; ++M)
        for (int masked = 1; masked >= 0; --masked) {
            const int rows = pqx_epi_rows(M), groups = 3, ksplit = 3;
            const int64_t cols = 128 * groups, size = static_cast<int64_t>(ksplit) * M * cols;
            std::vector<int> hits(static_cast<size_t>(size), 0);
            long outside = 0;
            for (int ks = 0; ks < ksplit; ++ks)
                for (int g = 0; g < groups; ++g)
                    for (int row0 = 0; row0 < M; row0 += rows)
                        for (int i = 0; i < rows * 128; ++i) {
                            const int q = i >> 7, c = i & 127;
                            if (masked && row0 + q >= M) continue;
                            const int64_t idx = (static_cast<int64_t>(ks) * M + row0 + q) * cols + static_cast<int64_t>(g) * 128 + c;
                            if (idx < 0 || idx >= size) ++outside; else ++hits[static_cast<size_t>(idx)];
                        }
            long twice = 0, none = 0;
            for (int h : hits) { twice += h > 1; none += h == 0; }
            if (masked) expect(outside == 0 && twice == 0 && none == 0, "masked split-K stores cover the buffer once", M);
            else red += (outside + twice) > 0;
            if (!masked && M % 4 != 0 && M > 2) expect(outside + twice > 0, "RED: unmasked stores escape at M = 3, 5, 6, 7", M);
        }
    std::printf("RED split-K stores without the row mask escape the buffer at %ld of 8 row counts (must be 4)\n", red);
    std::printf("chooser grid: %ld split, %ld unsplit of %d dense decode shapes\n", auto_split, auto_one, 6 * 3 * 8);
    expect(red == 4, "RED count", static_cast<double>(red));
    return done("BF16_EPI_GUARDS");
}
'''

HARNESS_BF16_EPI_MATH = PRE_BF16_EPI + r'''
#if !defined(__SSE__)
#error "bf16_epi_math needs the x86 MXCSR for its FTZ arm"
#endif
static bool g_ftz = false;
static unsigned g_csr = 0;
static void dev_mode() { _mm_setcsr(g_ftz ? (g_csr | 0x8040u) : g_csr); }   // FTZ bit 15, DAZ bit 6
static void ieee_mode() { _mm_setcsr(g_csr); }
static double gam(double n) { const double u = std::ldexp(1.0, -24); return n * u / (1.0 - n * u); }

// ---- MAGIC_U / MAGIC_F decode: every 16-bit window, both arms, against float(int(byte sum) - 510)
static int oracle_sum(uint32_t w) {
    const uint32_t p = static_cast<uint32_t>((static_cast<uint64_t>(w) * 0x83DCD12Dull) & 0xFFFFFFFFull);
    int s = 0;
    for (int i = 0; i < 4; ++i) s += (p >> (8 * i)) & 255;
    return s;
}
__attribute__((noinline)) static void dev_centered(std::vector<float>& out, float magic_f) {
    dev_mode();
    for (uint32_t w = 0; w < 65536; ++w)
        out[w] = magic_f == kPqxEpiMagicF ? pqx_epi_centered(w)
                                          : pqx_bf16_fadd_hw(pqx_bf16_ffrom(pqx_ring_bytesum_add(w * kPqxMul1M, kPqxEpiMagicU)), -magic_f);
    ieee_mode();
}
static void test_magic() {
    long red = 0;
    for (int arm = 0; arm < 2; ++arm) {
        g_ftz = arm == 1;
        std::vector<float> got(65536), off(65536);
        dev_centered(got, kPqxEpiMagicF);
        dev_centered(off, kPqxEpiMagicF + 1.0f);              // RED: MAGIC_F one too large
        int lo = 1 << 30, hi = -(1 << 30);
        for (uint32_t w = 0; w < 65536; ++w) {
            const float want = static_cast<float>(oracle_sum(w) - 510);
            expect(fb(got[w]) == fb(want), g_ftz ? "MAGIC decode, FTZ arm" : "MAGIC decode, IEEE arm", w);
            red += fb(off[w]) != fb(want);
            lo = oracle_sum(w) < lo ? oracle_sum(w) : lo; hi = oracle_sum(w) > hi ? oracle_sum(w) : hi;
        }
        expect(lo >= 0 && hi <= 1020, "byte sums in [0, 1020]", hi);
    }
    std::printf("magic decode: 2 x 65536 windows; RED MAGIC_F + 1 mismatches %ld (must be 131072)\n", red);
    expect(red == 131072, "RED MAGIC_F + 1", static_cast<double>(red));
}

// ---- trellis windows: the 3-word extractor vs an independent bit-ring reader vs the literal exl3_dq.cuh formulas
static uint32_t ref_window_ring(const uint32_t* tile, int k2, int t) {
    const int ring = 128 * k2, e = ((t + 1) * k2) >> 1;
    uint32_t w = 0;
    for (int j = 0; j < 16; ++j) {
        const int p = ((e - 16 + j) % ring + ring) % ring;
        w = (w << 1) | ((tile[p >> 5] >> (31 - (p & 31))) & 1u);
    }
    return w;
}
static uint32_t ref_window_dq(const uint32_t* tile, int k2, int t) {
    if (k2 % 2 == 0) {                                       // dq<bits>: integer rates
        const int bits = k2 / 2, words = bits * 256 / 32;
        const int b0 = t * bits + bits - 16 + 256 * bits, b1 = b0 + 16, i0 = b0 / 32, i1 = (b1 - 1) / 32, s0 = (i1 + 1) * 32 - b1;
        const uint64_t m = (static_cast<uint64_t>(tile[i0 % words]) << 32) | tile[i1 % words];
        return static_cast<uint32_t>(m >> s0) & 0xFFFFu;
    }
    const int KA = k2 / 2, bits2 = k2, words = 4 * bits2, gspan = 18 + 3 * KA;   // dq8_half<KA>
    const int t0 = t & ~7, J = t & 7;
    const int e7 = ((t0 >> 1) + 4) * bits2 + 128 * bits2, e = J >= 4 ? e7 : e7 - 2 * bits2;
    const auto wrap = [&] (int i) { return i >= words ? i - words : i; };
    const int hi = (e - 1) >> 5, lo = (e - gspan) >> 5, s = (-e) & 31;
    const uint32_t tt = static_cast<uint32_t>(((static_cast<uint64_t>(tile[wrap(lo)]) << 32) | tile[wrap(hi)]) >> s);
    const int pos[4] = { 3 * KA + 2, 2 * KA + 1, KA + 1, 0 };
    return (tt >> pos[J & 3]) & 0xFFFFu;
}
static float ref_centered(uint32_t w) { return static_cast<float>(oracle_sum(w) - 510); }
template <int K2> static void ext(const uint32_t* tile, int lane, uint32_t (&w)[8]) { pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, lane), w); }
static void ext_rt(int k2, const uint32_t* tile, int lane, uint32_t (&w)[8]) {
    switch (k2) {
        case 3: ext<3>(tile, lane, w); break;   case 4: ext<4>(tile, lane, w); break;
        case 5: ext<5>(tile, lane, w); break;   case 6: ext<6>(tile, lane, w); break;
        case 7: ext<7>(tile, lane, w); break;   case 8: ext<8>(tile, lane, w); break;
        case 9: ext<9>(tile, lane, w); break;   case 10: ext<10>(tile, lane, w); break;
        case 11: ext<11>(tile, lane, w); break; default: ext<12>(tile, lane, w); break;
    }
}
static void test_extraction(std::mt19937_64& rng) {
    long red = 0, dq_checked = 0;
    for (int k2 = 3; k2 <= 12; ++k2) {
        const bool dq_ok = k2 % 2 == 0 || 18 + 3 * (k2 / 2) <= 32;   // dq8_half holds four windows in 32 bits up to KA = 4
        const int wrong_k2 = k2 == 12 ? 11 : k2 + 1;
        std::vector<uint32_t> tile(4 * k2), wrong_tile(4 * wrong_k2);
        for (int rep = 0; rep < 300; ++rep) {
            const auto fill = [&] () { return rep < 3 ? (rep == 0 ? 0u : rep == 1 ? 0xFFFFFFFFu : 0xA5A5A5A5u) : static_cast<uint32_t>(rng()); };
            for (auto& u : tile) u = fill();
            for (size_t idx = 0; idx < wrong_tile.size(); ++idx) wrong_tile[idx] = idx < tile.size() ? tile[idx] : fill();
            for (int lane = 0; lane < 32; ++lane) {
                uint32_t w[8], wr[8];
                ext_rt(k2, tile.data(), lane, w);
                ext_rt(wrong_k2, wrong_tile.data(), lane, wr);   // RED: the next rate's reader on a full-sized buffer
                for (int j = 0; j < 8; ++j) {
                    const int t = 8 * lane + j;
                    const uint32_t a = ref_window_ring(tile.data(), k2, t), b = dq_ok ? ref_window_dq(tile.data(), k2, t) : a;
                    dq_checked += dq_ok;
                    expect(w[j] == a, "window vs bit ring", k2);
                    expect(a == b, "bit ring vs exl3_dq.cuh", k2);
                    expect(fb(pqx_epi_centered(w[j])) == fb(ref_centered(a)), "decoded weight", k2);
                    red += wr[j] != a;
                }
            }
        }
    }
    std::printf("extraction k2=3..12: %ld windows also against the literal exl3_dq.cuh formulas; RED wrong-rate reader mismatches %ld (must be > 0)\n",
                dq_checked, red);
    expect(red > 0, "RED wrong-rate reader", 0);
}

// ---- end to end: the kernels' block schedule, emulated with the device helpers of the header, vs an fp64 pipeline
static void emu_had128(float* v) {   // the warp had128 of the kernels, in index space (lane l holds 4l .. 4l + 3)
    float h[128];
    for (int l = 0; l < 32; ++l) {
        const float* q = v + 4 * l;
        const float s0 = q[0] + q[1], d0 = q[0] - q[1], s1 = q[2] + q[3], d1 = q[2] - q[3];
        h[4 * l] = s0 + s1; h[4 * l + 1] = d0 + d1; h[4 * l + 2] = s0 - s1; h[4 * l + 3] = d0 - d1;
    }
    for (int i = 1; i < 32; i <<= 1) {
        float n[128];
        for (int l = 0; l < 32; ++l)
            for (int j = 0; j < 4; ++j) {
                const float o = h[4 * (l ^ i) + j];
                n[4 * l + j] = (l & i) ? o - h[4 * l + j] : h[4 * l + j] + o;
            }
        std::memcpy(h, n, sizeof(h));
    }
    for (int j = 0; j < 128; ++j) v[j] = pqx_bf16_fmul_hw(h[j], kPqxRScale);
}
static float emu_warp_sum(float* s) {   // xor tree 16 .. 1 over 32 lane values; lane 0's result
    for (int o = 16; o > 0; o >>= 1) {
        float n[32];
        for (int l = 0; l < 32; ++l) n[l] = pqx_bf16_fadd_hw(s[l], s[l ^ o]);
        std::memcpy(s, n, sizeof(n));
    }
    return s[0];
}
// The original kernel's row scale (no fast path), in its order: the oracle of the scale
static void orig_row_scale(const uint16_t* x, const float* suh_abs, float suh_max, int64_t K, float& first, float& second) {
    uint32_t amax = 0;
    for (int64_t k = 0; k < K; ++k) amax = pqx_bf16_umax(amax, x[k] & 0x7FFFu);
    const float peak = pqx_bf16_peak(amax);
    const int64_t blocks = K >> 7;
    std::vector<float> top(256, ff(0xFF800000u)), sm(256);
    for (int64_t b0 = 0; b0 < blocks; b0 += 16) {
        for (int t = 0; t < 256; ++t) {
            const int64_t b = b0 + t / 16;
            sm[t] = b < blocks ? pqx_bf16_lane_sum(x, suh_abs, b * 128 + (t % 16) * 8, peak, suh_max, top[t]) : 0.0f;
        }
        for (int t = 0; t < 256; t += 16)
            if (b0 + t / 16 < blocks) top[t] = pqx_fmax_nan(top[t], pqx_bf16_block_bound(&sm[t]));
    }
    for (int s = 128; s > 0; s >>= 1)
        for (int t = 0; t < s; ++t) top[t] = pqx_fmax_nan(top[t], top[t + s]);
    pqx_bf16_row_scale(peak, suh_max, top[0], first, second);
}
// Kernel 1: the unit-scale test first, then the slow path of the original kernel
__attribute__((noinline)) static void emu_rescale_had(const PqxRescaleHadParams& p) {
    dev_mode();
    const int64_t K = p.K, blocks = K >> 7;
    for (int64_t row = 0; row < p.M; ++row) {
        const uint16_t* xr = p.x + row * K;
        bool unit = false;
        float first = 1.0f, second = 1.0f;
        if (p.mode == kPqxEpiAuto) {
            uint32_t amax = 0;
            for (int64_t k = 0; k < K; ++k) amax = pqx_bf16_umax(amax, xr[k] & 0x7FFFu);
            unit = pqx_bf16_auto_is_unit_scale(amax, p.suh_max[0]);
            if (!unit) orig_row_scale(xr, p.suh_abs, p.suh_max[0], K, first, second);
            p.scale[2 * row] = first; p.scale[2 * row + 1] = second;
        }
        for (int64_t b = 0; b < blocks; ++b) {
            float xf[128];
            for (int c = 0; c < 128; ++c) xf[c] = pqx_f16_to_f32(pqx_epi_to_f16(xr[b * 128 + c], p.mode, unit, first, second));
            for (int j = 0; j < p.num_suh; ++j) {
                float v[128], s[32];
                for (int c = 0; c < 128; ++c) v[c] = pqx_bf16_fmul_hw(xf[c], pqx_f16_to_f32(p.suh[j][b * 128 + c]));
                emu_had128(v);
                const int64_t r = j * p.M + row;
                std::memcpy(p.a_had + r * K + b * 128, v, sizeof(v));
                for (int l = 0; l < 32; ++l) s[l] = pqx_bf16_fadd_hw(pqx_bf16_fadd_hw(pqx_bf16_fadd_hw(v[4 * l], v[4 * l + 1]), v[4 * l + 2]), v[4 * l + 3]);
                p.sa_part[r * blocks + b] = emu_warp_sum(s);
            }
        }
    }
    ieee_mode();
}
template <int K2, int ROWS>
static void lane_gemv(const PqxStackedLeaf& L, int tn, int kt_beg, int kt_end, int lane, const float* const (&a)[ROWS], float (&acc)[2 * ROWS]) {
    pqx_epi_gemv_range<K2, ROWS>(L.trellis, tn, L.n_pad >> 4, kt_beg, kt_end, pqx_ring_lane_meta(K2, lane), a, acc);
}
// pqx_epi_block_gemv: s_y[q][c] of one block over the k tiles [kt_beg, kt_end)
template <int ROWS>
static void emu_block_gemv(const PqxStackedGemvDesc& d, const PqxStackedLeaf& L, int gl, int row0, int kt_beg, int kt_end, float (&s_y)[ROWS][128]) {
    for (int warp = 0; warp < 8; ++warp) {
        float accs[32][2 * ROWS];
        for (int lane = 0; lane < 32; ++lane) {
            const float* a[ROWS];
            for (int q = 0; q < ROWS; ++q) {
                const int row = row0 + q < d.M ? row0 + q : d.M - 1;
                a[q] = d.a_had + (static_cast<int64_t>(L.a_had_idx) * d.M + row) * d.K + 2 * (lane & 3);
            }
            float (&acc)[2 * ROWS] = accs[lane];
            for (int i = 0; i < 2 * ROWS; ++i) acc[i] = 0.0f;
            const int tn = gl * 8 + warp;
            switch (L.k2) {
                case 3: lane_gemv<3, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 4: lane_gemv<4, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 5: lane_gemv<5, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 6: lane_gemv<6, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 7: lane_gemv<7, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 8: lane_gemv<8, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 9: lane_gemv<9, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 10: lane_gemv<10, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                case 11: lane_gemv<11, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
                default: lane_gemv<12, ROWS>(L, tn, kt_beg, kt_end, lane, a, acc); break;
            }
        }
        for (int i = 0; i < 2 * ROWS; ++i) {
            float s1[32], s2[32];
            for (int l = 0; l < 32; ++l) s1[l] = pqx_bf16_fadd_hw(accs[l][i], accs[l ^ 1][i]);
            for (int l = 0; l < 32; ++l) s2[l] = pqx_bf16_fadd_hw(s1[l], s1[l ^ 2]);
            for (int l = 0; l < 32; l += 4) s_y[i / 2][warp * 16 + (l >> 2) + 8 * (i & 1)] = s2[l];
        }
    }
}
// pqx_epi_finish; v_pre receives the fp32 value that the epilogue unscales (for the bit-exact unscale check)
template <int ROWS>
static void emu_finish(const PqxStackedGemvDesc& d, const PqxStackedLeaf& L, int gl, int row0, const float (&s_y)[ROWS][128], std::vector<float>& v_pre) {
    for (int q = 0; q < ROWS && row0 + q < d.M; ++q) {
        const int row = row0 + q, nb = d.K >> 7;
        const float* sp = d.sa_part + (static_cast<int64_t>(L.a_had_idx) * d.M + row) * nb;
        float s[32];
        for (int l = 0; l < 32; ++l) {
            s[l] = 0.0f;
            for (int b = l; b < nb; b += 32) s[l] = pqx_bf16_fadd_hw(s[l], sp[b]);
        }
        const float rb = pqx_bf16_fmul_hw(kPqxKResid, emu_warp_sum(s));
        float v[128];
        for (int c = 0; c < 128; ++c) v[c] = PQX_EPI_FMA(kPqxKInv, s_y[q][c], rb);
        emu_had128(v);
        const bool scaled = d.scale != nullptr, biased = L.bias != nullptr;
        const float first = scaled ? d.scale[2 * row] : 1.0f, second = scaled ? d.scale[2 * row + 1] : 1.0f;
        for (int c = 0; c < 128; ++c) {
            const int col = gl * 128 + c;
            if (col >= L.width) continue;
            const int64_t o = static_cast<int64_t>(row) * d.out_cols + L.col_offset + col;
            v_pre[o] = pqx_bf16_fmul(v[c], pqx_f16_to_f32(L.svh[col]));
            d.out[o] = pqx_epi_out_one(v[c], L.svh[col], scaled, first, second, biased, biased ? L.bias[col] : static_cast<uint16_t>(0));
        }
    }
}
// slicer: 0 the kernel's pqx_epi_slice_begin; 1 (RED) equal floor-size slices that drop the remainder tiles
template <int ROWS>
static void emu_stacked_rows(const PqxStackedGemvDesc& d, std::vector<float>& v_pre, int slicer) {
    const int tiles_k = d.K >> 4;
    const int64_t cols = static_cast<int64_t>(d.total_groups) * 128, slice = static_cast<int64_t>(d.M) * cols;
    std::vector<float> part(d.ksplit > 1 ? static_cast<size_t>(d.ksplit) * slice : 0, NAN);
    for (int g = 0; g < d.total_groups; ++g)
        for (int row0 = 0; row0 < d.M; row0 += ROWS) {
            const PqxStackedLeaf L = pqx_epi_pick_leaf(d, pqx_epi_leaf_of(d, g));
            const int gl = g - L.group_begin;
            float s_y[ROWS][128];
            if (d.ksplit == 1) {
                emu_block_gemv<ROWS>(d, L, gl, row0, 0, tiles_k, s_y);
                emu_finish<ROWS>(d, L, gl, row0, s_y, v_pre);
                continue;
            }
            for (int ks = 0; ks < d.ksplit; ++ks) {                  // pqx_stacked_gemv_bf16_splitk_kernel
                const int beg = slicer ? ks * (tiles_k / d.ksplit) : pqx_epi_slice_begin(tiles_k, ks, d.ksplit);
                const int end = slicer ? beg + tiles_k / d.ksplit : pqx_epi_slice_begin(tiles_k, ks + 1, d.ksplit);
                emu_block_gemv<ROWS>(d, L, gl, row0, beg, end, s_y);
                for (int i = 0; i < ROWS * 128; ++i) {
                    const int q = i >> 7, c = i & 127;
                    if (row0 + q < d.M) part[static_cast<size_t>((static_cast<int64_t>(ks) * d.M + row0 + q) * cols + static_cast<int64_t>(g) * 128 + c)] = s_y[q][c];
                }
            }
            for (int i = 0; i < ROWS * 128; ++i) {                    // pqx_stacked_gemv_bf16_reduce_kernel
                const int q = i >> 7, c = i & 127;
                if (row0 + q >= d.M) continue;
                const float* p = part.data() + static_cast<int64_t>(row0 + q) * cols + static_cast<int64_t>(g) * 128 + c;
                float s = p[0];
                for (int ks = 1; ks < d.ksplit; ++ks) s = pqx_bf16_fadd_hw(s, p[ks * slice]);
                s_y[q][c] = s;
            }
            emu_finish<ROWS>(d, L, gl, row0, s_y, v_pre);
        }
}
__attribute__((noinline)) static void emu_stacked(const PqxStackedGemvDesc& d, std::vector<float>& v_pre, int slicer) {
    dev_mode();
    const int rows = pqx_epi_rows(d.M);                           // the launcher's choice
    if (rows == 1) emu_stacked_rows<1>(d, v_pre, slicer);
    else if (rows == 2) emu_stacked_rows<2>(d, v_pre, slicer);
    else emu_stacked_rows<4>(d, v_pre, slicer);
    ieee_mode();
}
static void had64(double* v) {
    for (int s = 1; s < 128; s <<= 1)
        for (int j = 0; j < 128; ++j)
            if (!(j & s)) { const double a = v[j], b = v[j | s]; v[j] = a + b; v[j | s] = a - b; }
    for (int j = 0; j < 128; ++j) v[j] *= 0.08838834764831844055;   // 1 / sqrt(128)
}
static double ulp_bf16(double x) {
    x = std::fabs(x);
    if (!(x >= std::ldexp(1.0, -126))) return std::ldexp(1.0, -133);
    return std::ldexp(1.0, std::ilogb(x) - 7);
}
struct LeafData { int k2, n_pad, width, a_had_idx; std::vector<uint32_t> trellis; std::vector<uint16_t> svh, bias; std::vector<double> w; };

static void test_end_to_end(std::mt19937_64& rng) {
    constexpr int64_t K = 256;                                  // 16 k tiles: ksplit 2 and 16 divide them, 3 and 5 do not
    long configs = 0, unscale_bits = 0, nonfinite = 0, red_ulp = 0, red_slice = 0, red_slice_runs = 0, runs[2][2] = { { 0, 0 }, { 0, 0 } };
    long seen_leaves[4] = { 0, 0, 0, 0 }, seen_suh[4] = { 0, 0, 0, 0 };
    double worst = 0.0;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.5f, 2.0f);
    const int alt_ks[4] = { 2, 3, 5, 16 };
    for (int k2 = 3; k2 <= 12; ++k2)
        for (int M = 1; M <= 8; ++M)
            for (int mode : { kPqxEpiAuto, kPqxEpiClamp, kPqxEpiOff }) {
                // stacks (leaves, suh): (1, 1), (2, 1), (2, 2), (3, 1), (3, 3), (4, 2), (4, 4); M = 1..8 meets all 7
                static const int kStackLeaves[7] = { 1, 2, 2, 3, 3, 4, 4 }, kStackSuh[7] = { 1, 1, 2, 1, 3, 2, 4 };
                const int stack = (k2 + M + mode) % 7, with_bias = (k2 + mode) & 1, cfg = static_cast<int>(configs++);
                const int nl = kStackLeaves[stack], num_suh = kStackSuh[stack];
                ++seen_leaves[nl - 1]; ++seen_suh[num_suh - 1];
                std::vector<LeafData> leaves(nl);
                int out_cols = 0;
                for (int i = 0; i < nl; ++i) {
                    LeafData& l = leaves[i];
                    l.k2 = 3 + (k2 - 3 + i) % 10;                     // mixed rates across the stack
                    l.n_pad = 128 * (1 + (i + M) % 2);
                    l.width = i % 2 ? l.n_pad - 37 : l.n_pad;          // a width below n_pad
                    l.a_had_idx = i % num_suh;
                    l.trellis.resize(static_cast<size_t>(K / 16) * (l.n_pad / 16) * 4 * l.k2);
                    for (auto& u : l.trellis) u = static_cast<uint32_t>(rng());
                    l.svh.resize(l.n_pad);
                    for (auto& h : l.svh) h = pqx_f32_to_f16((rng() & 1 ? -1.0f : 1.0f) * ud(rng));
                    if (with_bias) { l.bias.resize(l.width); for (auto& b : l.bias) b = pqx_f32_to_bf16(nd(rng) * 4.0f); }
                    out_cols += l.width;
                    l.w.resize(static_cast<size_t>(K) * l.n_pad);   // the decoded weights (s - 510), from the bit ring
                    const int tiles_n = l.n_pad / 16;
                    for (int64_t k = 0; k < K; ++k)
                        for (int n = 0; n < l.n_pad; ++n) {
                            const int kk = static_cast<int>(k % 16), nn = n % 16;
                            const int L8 = 4 * (nn % 8) + (kk % 8) / 2, J = (kk % 2) + 2 * (kk / 8) + 4 * (nn / 8);
                            const uint32_t* tile = l.trellis.data() + (static_cast<size_t>(k / 16) * tiles_n + n / 16) * 4 * l.k2;
                            l.w[static_cast<size_t>(k) * l.n_pad + n] = ref_centered(ref_window_ring(tile, l.k2, 8 * L8 + J));
                        }
                }
                std::vector<std::vector<uint16_t>> suh(num_suh, std::vector<uint16_t>(K));
                std::vector<float> suh_abs(K, 0.0f);
                for (auto& s : suh) for (int64_t k = 0; k < K; ++k) s[k] = pqx_f32_to_f16((rng() & 1 ? -1.0f : 1.0f) * ud(rng));
                for (int64_t k = 0; k < K; ++k) for (auto& s : suh) suh_abs[k] = std::max(suh_abs[k], std::fabs(pqx_f16_to_f32(s[k])));
                float suh_max = 0.0f;
                for (float v : suh_abs) suh_max = std::max(suh_max, v);
                std::vector<uint16_t> x(static_cast<size_t>(M) * K);   // rows: normal, tiny, large, NaN, Inf, spikes
                for (int r = 0; r < M; ++r) {
                    const int kind = (r + k2 + stack) % 6;
                    for (int64_t k = 0; k < K; ++k) {
                        float v = nd(rng);
                        if (kind == 1) v *= 1e-39f;
                        if (kind == 2) v *= 30000.0f;
                        if (kind == 5 && k % 50 == 3) v = 2.0e4f;
                        uint16_t b = pqx_f32_to_bf16(v);
                        if (kind == 1 && k % 9 == 0) b = k % 2 ? 0x8000u : 0x0000u;
                        if (kind == 3 && k == 77) b = 0x7FC0u;
                        if (kind == 4 && k == 130) b = (r & 1) ? 0xFF80u : 0x7F80u;
                        x[static_cast<size_t>(r) * K + k] = b;
                    }
                }
                // two runs per config: ksplit 1 and a split, each on one arm (the arms swap with the config)
                for (int run = 0; run < 3; ++run) {
                    const int ks = run == 0 ? 1 : alt_ks[cfg % 4];
                    const int slicer = run == 2 ? 1 : 0;
                    if (run == 2 && (ks == 2 || ks == 16 || cfg % 3 != 0)) continue;   // RED: non-divisor splits, a third of them
                    g_ftz = ((cfg + run) & 1) != 0;
                    std::vector<float> scale(2 * M), a_had(static_cast<size_t>(num_suh) * M * K), sa_part(static_cast<size_t>(num_suh) * M * (K / 128));
                    const float smax_arr[1] = { suh_max };
                    PqxRescaleHadParams p{};
                    p.x = x.data(); p.M = M; p.K = K; p.num_suh = num_suh; p.mode = mode;
                    for (int j = 0; j < num_suh; ++j) p.suh[j] = suh[j].data();
                    p.a_had = a_had.data(); p.sa_part = sa_part.data();
                    if (mode == kPqxEpiAuto) { p.suh_abs = suh_abs.data(); p.suh_max = smax_arr; p.scale = scale.data(); }
                    expect(pqx_rescale_had128_check(p) == nullptr, "rescale check accepts a valid call", cfg);
                    emu_rescale_had(p);
                    PqxStackedGemvDesc d{};
                    d.num_leaves = nl; d.M = M; d.K = static_cast<int>(K); d.out_cols = out_cols; d.num_suh = num_suh; d.ksplit = ks;
                    d.a_had = a_had.data(); d.sa_part = sa_part.data(); d.scale = mode == kPqxEpiAuto ? scale.data() : nullptr;
                    std::vector<uint16_t> out(static_cast<size_t>(M) * out_cols, 0xFFFFu);
                    std::vector<float> part_mem(ks > 1 ? static_cast<size_t>(ks) * M * 1024 + 4 : 0);
                    d.out = out.data();
                    d.splitk = ks > 1 ? reinterpret_cast<float*>((reinterpret_cast<uintptr_t>(part_mem.data()) + 15) & ~uintptr_t(15)) : nullptr;
                    int off = 0;
                    for (int i = 0; i < nl; ++i) {                    // leaves in reverse column order
                        const LeafData& l = leaves[i];
                        d.leaf[i] = { l.trellis.data(), l.svh.data(), with_bias ? l.bias.data() : nullptr, l.n_pad, l.width,
                                      out_cols - off - l.width, l.k2, l.a_had_idx, 0 };
                        off += l.width;
                    }
                    const char* why = pqx_epilogue_check_desc(d);
                    expect(why == nullptr, why ? why : "desc check accepts a valid call", cfg);
                    if (why) continue;
                    std::vector<float> v_pre(out.size(), NAN);
                    emu_stacked(d, v_pre, slicer);
                    if (run < 2) runs[run][g_ftz ? 1 : 0] += 1; else ++red_slice_runs;
                    long slice_bad = 0;
                    for (int r = 0; r < M; ++r) {                     // oracle: original scale and x16, fp64 had, fp64 chain
                        const uint16_t* xr = x.data() + static_cast<size_t>(r) * K;
                        float of = 1.0f, os = 1.0f;
                        if (mode == kPqxEpiAuto) {
                            orig_row_scale(xr, suh_abs.data(), suh_max, K, of, os);
                            if (run < 2) expect(fb(of) == fb(scale[2 * r]) && fb(os) == fb(scale[2 * r + 1]), "auto scale", r);
                        }
                        std::vector<double> x16(K);
                        for (int64_t k = 0; k < K; ++k)
                            x16[k] = pqx_f16_to_f32(mode == kPqxEpiAuto ? pqx_bf16_rescale_one(xr[k], of, os)
                                                    : mode == kPqxEpiClamp ? pqx_bf16_to_f16_clamp(xr[k]) : pqx_bf16_to_f16_off(xr[k]));
                        for (int i = 0; i < nl; ++i) {
                            const LeafData& l = leaves[i];
                            const PqxStackedLeaf& dl = d.leaf[i];
                            std::vector<double> a(K), ea(K);
                            for (int64_t b = 0; b < K / 128; ++b) {
                                double blk[128], l1 = 0.0;
                                for (int c = 0; c < 128; ++c) { blk[c] = x16[b * 128 + c] * pqx_f16_to_f32(suh[l.a_had_idx][b * 128 + c]); l1 += std::fabs(blk[c]); }
                                had64(blk);
                                for (int c = 0; c < 128; ++c) { a[b * 128 + c] = blk[c]; ea[b * 128 + c] = gam(9) * l1 * 0.0883883476483184; }
                            }
                            double suma = 0.0, sabs = 0.0;
                            for (int64_t k = 0; k < K; ++k) { suma += a[k]; sabs += std::fabs(a[k]); }
                            std::vector<double> y(l.n_pad), ey(l.n_pad);
                            for (int n = 0; n < l.n_pad; ++n) {
                                double acc = 0.0, s1 = 0.0, e1 = 0.0;
                                for (int64_t k = 0; k < K; ++k) {
                                    const double f = l.w[static_cast<size_t>(k) * l.n_pad + n];
                                    acc += a[k] * f; s1 += std::fabs(a[k] * f);
                                    e1 += ea[k] * (std::fabs(f) * kPqxKInv + std::fabs(kPqxKResid));
                                }
                                y[n] = static_cast<double>(kPqxKInv) * acc + static_cast<double>(kPqxKResid) * suma;
                                ey[n] = e1 + gam(4.0 * (K / 16) + 4 + ks) * kPqxKInv * s1 + gam(K / 128 + 14) * std::fabs(kPqxKResid) * sabs;
                            }
                            for (int g = 0; g < l.n_pad / 128; ++g) {
                                double h[128], hl1 = 0.0, el1 = 0.0;
                                for (int c = 0; c < 128; ++c) { h[c] = y[g * 128 + c]; hl1 += std::fabs(h[c]); el1 += ey[g * 128 + c]; }
                                had64(h);
                                for (int c = 0; c < 128; ++c) {
                                    const int col = g * 128 + c;
                                    if (col >= l.width) continue;
                                    const double sv = pqx_f16_to_f32(l.svh[col]);
                                    const double eh = (el1 + gam(9) * hl1) * 0.0883883476483184;
                                    double v = h[c] * sv, ev = std::fabs(sv) * eh + gam(1) * std::fabs(sv) * (std::fabs(h[c]) + eh);
                                    const size_t o = static_cast<size_t>(r) * out_cols + dl.col_offset + col;
                                    const bool scaled = mode == kPqxEpiAuto, biased = with_bias != 0;
                                    if (run < 2) {                     // the epilogue bits against pqx_bf16_unscale_one, IEEE
                                        ++unscale_bits;
                                        expect(pqx_bf16_unscale_one(v_pre[o], scaled, of, os, biased, biased ? l.bias[col] : 0) == out[o],
                                               "unscale bits", static_cast<double>(o));
                                    }
                                    if (scaled) {
                                        const double v0 = v;
                                        v = v0 * of * os; ev = (ev + gam(2) * (std::fabs(v0) + ev)) * of * os;
                                        const double bm = pqx_bf16_to_f32(0x7F7Fu);
                                        if (!std::isnan(v)) v = std::min(std::max(v, -bm), bm);
                                    }
                                    double tol = ev + ulp_bf16(std::fabs(v) + ev);
                                    if (biased) { v += pqx_bf16_to_f32(l.bias[col]); tol += ulp_bf16(std::fabs(v) + tol); }
                                    const double got = pqx_bf16_to_f32(out[o]);
                                    if (!std::isfinite(v) || !std::isfinite(got)) {
                                        const bool same = (std::isnan(v) && std::isnan(got)) || (v == got);
                                        if (run < 2) { ++nonfinite; expect(same, "non-finite class", v); } else slice_bad += !same;
                                        continue;
                                    }
                                    const double err = std::fabs(got - v);
                                    if (run == 2) { slice_bad += err > tol; continue; }
                                    worst = std::max(worst, tol > 0 ? err / tol : 0.0);
                                    expect(err <= tol, ks > 1 ? "finite tolerance, split-K" : "finite tolerance, direct", err / tol);
                                    red_ulp += std::fabs(pqx_bf16_to_f32(static_cast<uint16_t>(out[o] + 2)) - v) > tol;
                                }
                            }
                        }
                    }
                    if (run == 2) red_slice += slice_bad > 0;
                    for (size_t o = 0; o < out.size(); ++o)          // every column written
                        if (run < 2) expect(!(std::isnan(v_pre[o]) && out[o] == 0xFFFFu), "every column written", static_cast<double>(o));
                }
            }
    std::printf("end to end: configs=%ld runs direct ieee/ftz=%ld/%ld split ieee/ftz=%ld/%ld unscale_bit_checks=%ld nonfinite=%ld worst_err_over_tol=%.4f\n",
                configs, runs[0][0], runs[0][1], runs[1][0], runs[1][1], unscale_bits, nonfinite, worst);
    std::printf("RED output moved by 2 bf16 ulps: %ld finite checks fail (must be > 0)\n", red_ulp);
    std::printf("RED floor-size slices at ksplit 3 and 5: %ld of %ld runs fail (must be all)\n", red_slice, red_slice_runs);
    expect(red_ulp > 0, "RED 2 bf16 ulps", 0);
    expect(red_slice_runs > 0 && red_slice == red_slice_runs, "RED floor-size slices", static_cast<double>(red_slice));
    expect(runs[0][0] > 0 && runs[0][1] > 0 && runs[1][0] > 0 && runs[1][1] > 0, "both paths on both arms", 0);
    std::printf("end to end stacks: leaves 1..4 = %ld %ld %ld %ld configs, suh 1..4 = %ld %ld %ld %ld configs\n", seen_leaves[0],
                seen_leaves[1], seen_leaves[2], seen_leaves[3], seen_suh[0], seen_suh[1], seen_suh[2], seen_suh[3]);
    for (int i = 0; i < 4; ++i)
        expect(seen_leaves[i] > 0 && seen_suh[i] > 0, "every leaf count and suh count 1..4 runs", i + 1);
}

int main() {
    g_csr = _mm_getcsr() & ~0x8040u;
    ieee_mode();
    { volatile float tiny = 1e-40f, two = 2.0f; g_ftz = true; dev_mode(); const float r = tiny * two; ieee_mode(); g_ftz = false;
      std::printf("FTZ arm probe 1e-40 * 2 = %g\n", static_cast<double>(r));
      expect(r == 0.0f, "the FTZ arm flushes", static_cast<double>(r)); }
    std::mt19937_64 rng(0x5EEDF00Dull);
    try {
        test_magic();
        test_extraction(rng);
        test_end_to_end(rng);
    } catch (const std::exception& e) {
        std::printf("FAIL: exception %s\n", e.what());
        ++fail;
    }
    return done("BF16_EPI_MATH");
}
'''

# Issue #8: the lines that must exist only in a ROCm build of csrc/bindings.cpp
ROCM_ONLY = ('#include "rocm/quant/exl3_gemv_multirow_rdna.cuh"', 'm.def("rdna_moe",', 'm.def("rdna_moe_fits",',
             'm.def("rdna_moe_prewarm",')
ROCM_SCOPE_CONTROLS = {   # source with the needle X -> whether X is ROCm-only
    "#if defined(USE_ROCM)\nX\n#endif": True, "#if defined(USE_ROCM)\n#ifdef Y\nX\n#endif\n#endif": True,
    "X": False, "#if defined(USE_ROCM)\n#else\nX\n#endif": False, "#if !defined(USE_ROCM)\nX\n#endif": False,
    "#if 0\n#elif defined(USE_ROCM)\nX\n#endif": False, "#if defined(USE_ROCM)\n// X\n#endif\nX": False,
    "#if defined(USE_ROCM)\nX\nX\n#endif": False, "#if defined(USE_ROCM)\n#if !defined(USE_ROCM)\nX\n#endif\n#endif": False,
    "#if defined(USE_ROCM)\nX": False, "#if defined(USE_ROCM)\n#if 0\nX\n#endif\n#endif": False,
    "#if defined(USE_ROCM)\n/* X */\n#endif": False, "#if defined(USE_ROCM)\n/* X */\n#endif\nX": False,
    "/*\n#if defined(USE_ROCM)\n*/\nX": False}
_CPP_COMMENT_OR_STR = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*.*?\*/', re.S)


def needle_frames(text: str, needles) -> tuple:
    """({needle: [the enclosing conditionals of each code line that holds it]}, errors). Comments do not count."""
    cleaned = _CPP_COMMENT_OR_STR.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "\n" * m.group(0).count("\n"), text)
    stack, found = [], {n: [] for n in needles}
    for code in cleaned.splitlines():
        d = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", code)
        if d and d.group(1).startswith("if"):
            stack.append(" ".join(f"#{d.group(1)} {d.group(2)}".split()))
        elif d and not stack:
            return None, [f"#{d.group(1)} without #if"]
        elif d:
            stack[-1:] = [] if d.group(1) == "endif" else [f"#{d.group(1)}"]   # #elif or #else: not the #if branch
        else:
            for n in needles:
                if n in code:
                    found[n].append(list(stack))
    return found, [f"unterminated {stack}"] if stack else []


def rocm_only_findings(text: str, needles=ROCM_ONLY) -> list:
    """The needles that are not on exactly one code line inside `#if defined(USE_ROCM)`: every enclosing conditional
    in its #if branch, not disabled by `#if 0`, and no other one that names USE_ROCM. Comments do not count."""
    found, bad = needle_frames(text, needles)
    if found is None:
        return bad
    for n, frames in found.items():
        if len(frames) != 1 or "#if defined(USE_ROCM)" not in frames[0] or any(
                not f.startswith("#if") or re.fullmatch(r"#if\s+\(*0\)*", f) or ("USE_ROCM" in f and f != "#if defined(USE_ROCM)")
                for f in frames[0]):
            bad.append(f"{n} must be on one line inside #if defined(USE_ROCM), found under {frames}")
    return bad


def rocm_scope_control_failures() -> list:
    return [src for src, want in ROCM_SCOPE_CONTROLS.items() if (not rocm_only_findings(src, ("X",))) != want]


# The fused BF16 helpers: lines that every build of csrc/bindings.cpp (CUDA and ROCm) must hold
BF16_BINDINGS = ('#include "pqx_bf16_fused.cuh"', 'm.def("bf16_rescale_to_fp16",', 'm.def("fp32_unscale_to_bf16_into",',
                 '#include "pqx_gemv_bf16_epilogue.cuh"', 'm.def("pqx_bf16_rescale_had128",', 'm.def("pqx_stacked_gemv_bf16",',
                 'm.def("pqx_stacked_gemv_bf16_workspace_bytes",',
                 'm.def("pqx_multi_gemv_bf16",', '#include "pqx_moe_bf16_swiglu.cuh"', 'm.def("pqx_moe_bf16_prep",',
                 'm.def("pqx_moe_swiglu_clamp",', 'm.def("pqx_moe_weighted_reduce_bf16",')
BOTH_SCOPE_CONTROLS = {   # source with the needle X -> whether X is in every build
    "X": True, "#if defined(USE_ROCM)\n#endif\nX": True, "#if defined(USE_ROCM)\nX\n#endif": False,
    "#if !defined(USE_ROCM)\nX\n#endif": False, "#ifdef Y\nX\n#endif": False, "#if 1\nX\n#endif": False,
    "#if 0\n#else\nX\n#endif": False, "// X": False, "/* X */": False, "X\nX": False, "": False, "#endif\nX": False}


def both_platform_findings(text: str, needles=BF16_BINDINGS) -> list:
    """The needles that are not on exactly one code line outside every conditional. Comments do not count."""
    found, bad = needle_frames(text, needles)
    if found is None:
        return bad
    return bad + [f"{n} must be on one line outside every #if, found under {frames}" for n, frames in found.items() if frames != [[]]]


def both_scope_control_failures() -> list:
    return [src for src, want in BOTH_SCOPE_CONTROLS.items() if (not both_platform_findings(src, ("X",))) != want]


def grab(pattern: str, text: str, rel: str) -> str:
    """The last group (or the whole match) of the first match of pattern."""
    m = re.search(pattern, text, re.M | re.S)
    if not m:
        raise Missing(f"{rel}: no match for {pattern!r}")
    return m.group(m.lastindex or 0)


def declaration(headers: str, fn: str) -> str:
    m = re.search(rf"\bvoid\s+{fn}\s*\((.*?)\);", headers, re.S)
    if not m:
        raise SystemExit(f"FAIL: no vendored declaration of {fn}")
    return m.group(1)


def float_params(params: str) -> list:
    return [p.split()[-1] for p in (" ".join(x.split()) for x in params.split(",")) if re.match(r"(const )?float \w+$", p)]


def staged_source(root: Path, dst: Path, rel: str) -> str:
    """rel as a ROCm build of root stages it: root's setup.py stage_hip_sources with its default src csrc/."""
    spec = importlib.util.spec_from_file_location("pqx_setup", root / "setup.py")
    setup_py = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(setup_py)
    setup_py.stage_hip_sources(dst / "csrc")
    return (dst / rel).read_text(encoding="utf-8")


def build_run(td: Path, name: str, code: str, flags: list) -> tuple:
    src, exe = td / f"{name}.cpp", td / name
    src.write_text(code)
    cc = subprocess.run(["g++", "-std=c++17", *flags, str(src), "-o", str(exe)], capture_output=True, text=True)
    if cc.returncode != 0:
        return -1, "COMPILE: " + cc.stderr[:1500]   # the first errors name the cause
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=300)
    return run.returncode, run.stdout.strip()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", default=str(Path(__file__).resolve().parent.parent))
    root = Path(ap.parse_args().root)
    rd = lambda rel: (root / rel).read_text(encoding="utf-8")
    O3, OFAST = ["-O3", "-Wall", "-Wextra", "-Werror"], ["-Ofast", "-w"]
    host, bc = rd("csrc/optionb/optionb_moe_host.cu"), rd("csrc/bindings.cpp")
    xr, dev = rd("csrc/ext_rates/ext_rates_host.cu"), rd("csrc/ext_rates/ext_rates_dev.cuh")
    vendor = rd("csrc/vendor/exllamav3_ext/quant/reconstruct.cu")
    results, named, unbound = {}, {}, []
    with tempfile.TemporaryDirectory() as tdir:
        td = Path(tdir)

        def run(key, make, flags):
            try:
                results[key] = build_run(td, key, make(), flags)
            except (Missing, SystemExit) as exc:
                results[key] = (2, f"FAIL: {exc}")
            print(f"== {key} rc={results[key][0]}\n{results[key][1]}", flush=True)

        rel = "csrc/optionb/optionb_moe_host.cu"
        h6 = lambda m: HARNESS_6.replace("@CHECK@", lines_between(host, "auto wr_it = std::lower_bound(", "prev.hi <= out_lo", rel)
                                         + "\n        }").replace("@MERGE@", m)
        run("issue6", lambda: h6(hipify(lines_between(host, "std::sort(weight_ranges_.begin()", "weight_ranges_.resize(wr_n);", rel))),
            ["-O3", "-Wall", "-Wextra"])
        run("issue6_control_32bit_max", lambda: h6(CONTROL_MERGE_6), ["-O3", "-w"])

        nrel = "csrc/vendor/exllamav3_ext/ngram.cu"
        h11 = lambda text: HARNESS_11.replace("@BODY@", hipify(lines_between(lines_between(
            text, "static void build_tasks(", "tasks.emplace_back(", nrel), "size_t n_runs = runs.size();", "tasks.emplace_back(", nrel)
            + "\n    }"))
        run("issue11", lambda: h11(staged_source(root, td / "hip_src", nrel)), ["-O3", "-Wall", "-Wextra"])
        run("issue11_control_32bit_min", lambda: h11(rd(nrel)), ["-O3", "-w"])

        packed = re.search(r"g_packed \+= (.+);", vendor).group(1)
        out = re.search(r"\(\(int4\*\) g_unpacked\) \+ (.+);", vendor).group(1)
        run("issue1", lambda: HARNESS_1.replace("@PACKED@", packed).replace("@OUT@", out)
            .replace("@KINTMAX@", lines_between(bc, "constexpr int64_t kIntMax", "kIntMax", "csrc/bindings.cpp"))
            .replace("@CHECKS@", lines_between(bc, "TORCH_CHECK(rows * packed_cols * packed_size", "unpacked int4 element count",
                                                "csrc/bindings.cpp")), O3)

        run("issue7_plan", lambda: HARNESS_7_PLAN.replace("@GUARD@", lines_between(
            host, "const double f32_max", "act_limit2 must be finite", rel)), O3)

        coop = rd("csrc/vendor/exllamav3_ext/quant/exl3_moe_coop.cuh")
        for sym, val in (("MOE_COOP_ACT_SILU", 0), ("MOE_COOP_ACT_RELU2", 2), ("MOE_COOP_ACT_SOFTCAP", 4)):
            assert re.search(rf"^#define\s+{sym}\s+{val}\b", coop, re.M), f"{sym} != {val} in exl3_moe_coop.cuh"
        run("issue12", lambda: HARNESS_12.replace("@GUARD@", lines_between(host, "const double f32_max", "swiglu_softcap needs", rel)), O3)

        xrel = "csrc/ext_rates/ext_rates_host.cu"
        consts = lambda: lines_between(dev, "constexpr int XR_MAX_ROWS", "constexpr int XR_KSPLIT_MAX", "csrc/ext_rates/ext_rates_dev.cuh")
        run("issue9_max_rows", lambda: HARNESS_9_MAX_ROWS.replace("@CONSTS@", consts()).replace(
            "@CHECK@", lines_between(xr, "TORCH_CHECK(max_rows >=", "max_rows must be in", xrel)), O3)
        h9 = lambda: (HARNESS_9.replace("@CONSTS@", consts()).replace(
            "@SERVING_K2@", lines_between(xr, "bool ext_rates_is_serving_k2(", "bool ext_rates_is_serving_k2(", xrel)).replace(
            "@SCRATCH@", lines_between(xr, "// ---- serving scratch", "// ---- end of serving scratch", xrel)).replace(
            "@PER_THREAD@", lines_between(xr, "// ---- per-thread stream guard", "// ---- end of per-thread stream guard", xrel)))
        run("issue9_scratch", h9, O3 + ["-pthread"])
        run("issue9_scratch_hip", h9, O3 + ["-pthread", "-DXR_HIP=1"])

        headers = re.sub(r"//[^\n]*", "", "\n".join(rd(f"csrc/vendor/exllamav3_ext/{h}") for h in HEADERS))
        stubs, probes = [], []
        for fn, want in FINITE_ROSTER.items():
            params = declaration(headers, fn)
            stubs.append(f"void {fn}({params}) {{ ++calls; }}")
            probes.append(f'    std::printf("{fn} float_args=%d\\n", probe<&{fn}>::run("{fn}"));')
            named[fn] = float_params(params)
            assert all(x in named[fn] for x in want), (fn, want, named[fn])
        unbound = [fn for fn in FINITE_ROSTER if f'm.def("{fn}", &finite_args<&{fn}>::call, "{fn}");' not in bc]
        h7 = lambda: (HARNESS_7_C.replace("@STUBS@", "\n".join(stubs)).replace("@PROBES@", "\n".join(probes)).replace(
            "@FINITE@", lines_between(bc, "template <auto Fn> struct finite_args;", "Fn(std::forward<A>(a)...);", "csrc/bindings.cpp")
            + "\n    }\n};"))
        run("issue7_C", h7, O3)
        run("issue7_C_ofast_control", h7, OFAST)

        q8 = "csrc/vendor/exllamav3_ext/rocm/quant/"
        mrel = q8 + "exl3_gemv_multirow_rdna.cu"
        mr = rd(mrel)
        bounds = {mrel + "h": ("EXL3_HALF_BITS",), q8 + "exl3_mgemv_rdna.cuh": ("EXL3_MGEMV_SEG_COUNTERS", "EXL3_MGEMV_RED_COUNTERS"),
                  q8 + "exl3_gemv_kernel_rdna.cuh": ("EXL3_GEMV_SPLITK_MAX_TILES",), "csrc/vendor/exllamav3_ext/quant/exl3_moe_coop.cuh":
                  tuple(f"MOE_COOP_ACT_{a}" for a in ("SILU", "GELU", "RELU2", "SILU_OAI", "SOFTCAP"))}
        h8 = lambda body: body.replace("@DEFINES@", "\n".join(
            grab(rf"^#define\s+{n}\b.*?$", rd(r), r) for r, names in bounds.items() for n in names)).replace(
            "@GUARDS@", lines_between(bc, "// ---- rdna_moe guards", "// ---- end of rdna_moe guards", "csrc/bindings.cpp"))
        tiles = q8 + "exl3_gemv_tiles_rdna.cuh"
        run("issue8_fits", lambda: h8(HARNESS_8_FITS).replace(
            "@WIDTH@", grab(r"^template <int bits>\s*struct Exl3Width\s*\{.*?\};", rd(tiles), tiles)).replace(
            "@VENDOR@", lines_between(mr, "static inline bool exl3_gemv_mr_k_ok(", "return K >= EXL3_HALF_BITS(1)", mrel) + "\n}\n"
            + lines_between(mr, "bool exl3_rocm_moe_decode_fits(int S", "&& exl3_gemv_mr_k_ok(K_gu, cb_gu) &&", mrel) + "\n}").replace(
            "@INDEX@", grab(r"constexpr int tile_elements = Exl3Width<bits>::tile_u16;.*?"
                            r"\(B \+ (\(k_tile \* n_tiles \+ tile_n\) \* tile_elements)\);", mr, mrel)), O3)
        run("issue8_scalars", lambda: h8(HARNESS_8_SCALARS), O3)
        run("issue8_scalars_ofast_control", lambda: h8(HARNESS_8_SCALARS), OFAST)
        run("issue8_disjoint", lambda: h8(HARNESS_8_DISJOINT), O3)
        run("issue8_prewarm", lambda: h8(HARNESS_8_PREWARM), O3)

        q = "csrc/vendor/exllamav3_ext/quant/"

        def gemm_expr(pattern):   # the trellis offset of the coop GEMM: one expression in the CUDA and the RDNA inner
            got = {grab(pattern, rd(r), r) for r in (q + "exl3_gemm_inner.cuh", q8 + "exl3_gemm_inner_rdna.cuh")}
            if len(got) != 1:
                raise Missing(f"the CUDA and RDNA GEMM inners differ: {sorted(got)}")
            return got.pop()

        def tile_rows():
            rows = [int(x) for m in re.findall(r"^#define\s+EXL3_GEMM_TILESIZE_M\s+(.+)$", rd(q + "exl3_kernel_map.cuh"), re.M)
                    for x in m.split(",")]
            if not rows:
                raise Missing("no EXL3_GEMM_TILESIZE_M in exl3_kernel_map.cuh")
            return str(max(rows))
        vendored = {
            "@GEMV_INDEX@": lambda: grab(r"constexpr int tile_elements = Exl3Width<bits>::tile_u16;.*?"
                                         r"\(B \+ (\(k_tile \* n_tiles \+ tile_n\) \* tile_elements)\);", mr, mrel),
            "@GEMM_STRIDE_K@": lambda: gemm_expr(r"\bint gl_b_stride_k = (blocks_n_full \* TILEBLOCKS_K \* TILE_U16);"),
            "@GEMM_STRIDE_N@": lambda: gemm_expr(r"\bint gl_b_stride_n = (TILEBLOCKS_N \* TILE_U16);"),
            "@GEMM_INDEX@": lambda: gemm_expr(r"gl_b_ptr = B \+ (slice0_k \* gl_b_stride_k \+ slice0_n \* gl_b_stride_n);"),
            "@GEMM_SLICE_END@": lambda: gemm_expr(r"\bslice_end\s*=\s*(tiles_k \* tiles_n \* \(blockIdx\.x \+ 1\)) / num_slices;"),
            "@GEMM_REDUCE_END@": lambda: grab(r"if \((total \* \(b \+ 1\)) / num_slices > beg\)", rd(q + "exl3_gemm_inner.cuh"), q + "exl3_gemm_inner.cuh"),
            "@TILE_ROWS_MAX@": tile_rows,
            "@MAX_DEVICES@": lambda: grab(r"^#define\s+MAX_DEVICES\s+(\d+)\s*$", rd(q + "exl3_devctx.cuh"), q + "exl3_devctx.cuh")}

        def bf16(harness):   # the whole header as it is; a tree without it fails here, by name
            def make():
                missing = [r for r in ("csrc/pqx_bf16_fused.cuh", "csrc/pqx_bf16_fused.cu") if not (root / r).is_file()]
                if missing:
                    raise Missing(f"no {', '.join(missing)}")
                text = harness
                for key, value in vendored.items():
                    text = text.replace(key, value()) if key in text else text
                return text
            return make
        bf16_flags = O3 + ["-DPQX_BF16_HOST_TEST", "-DPQX_COMPAT_HOST_TEST", "-I", str(root / "csrc")]
        run("bf16_guards", bf16(HARNESS_BF16_GUARDS), bf16_flags)
        run("bf16_math", bf16(HARNESS_BF16_MATH), bf16_flags)
        run("bf16_rotations", bf16(HARNESS_BF16_ROTATIONS), bf16_flags)
        run("bf16_device", bf16(HARNESS_BF16_DEVICE), bf16_flags)
        run("bf16_order", bf16(HARNESS_BF16_ORDER), bf16_flags)

        def bf16_epi(harness):   # the stacked kernels' header and math; a tree without them fails here, by name
            def make():
                missing = [r for r in ("csrc/pqx_bf16_math.cuh", "csrc/pqx_gemv_bf16_epilogue.cuh", "csrc/pqx_gemv_bf16_epilogue.cu")
                           if not (root / r).is_file()]
                if missing:
                    raise Missing(f"no {', '.join(missing)}")
                return harness
            return make
        run("bf16_epi_guards", bf16_epi(HARNESS_BF16_EPI_GUARDS), bf16_flags)
        run("bf16_epi_math", bf16_epi(HARNESS_BF16_EPI_MATH), bf16_flags)

        def moe_swiglu():   # the header as it is, with tools/test_moe_bf16_swiglu.cpp; a tree without it fails here, by name
            missing = [r for r in ("csrc/pqx_bf16_math.cuh", "csrc/pqx_moe_bf16_swiglu.cuh", "csrc/pqx_moe_bf16_swiglu.cu")
                       if not (root / r).is_file()]
            if missing:
                raise Missing(f"no {', '.join(missing)}")
            return (Path(__file__).resolve().parent / "test_moe_bf16_swiglu.cpp").read_text(encoding="utf-8")
        run("moe_swiglu", moe_swiglu, bf16_flags)
    scope = [f"FAIL: scope control {src!r}" for src in rocm_scope_control_failures()] + [
        f"FAIL: csrc/bindings.cpp: {f}" for f in rocm_only_findings(bc)]
    results["issue8_rocm_guard"] = (1 if scope else 0, "\n".join(scope + [
        f"ISSUE8_ROCM_GUARD lines={len(ROCM_ONLY)} controls={len(ROCM_SCOPE_CONTROLS)} fail={len(scope)}"]))
    print(f"== issue8_rocm_guard rc={results['issue8_rocm_guard'][0]}\n{results['issue8_rocm_guard'][1]}", flush=True)
    both = [f"FAIL: scope control {src!r}" for src in both_scope_control_failures()] + [
        f"FAIL: csrc/bindings.cpp: {f}" for f in both_platform_findings(bc)]
    results["bf16_bindings"] = (1 if both else 0, "\n".join(both + [
        f"BF16_BINDINGS lines={len(BF16_BINDINGS)} controls={len(BOTH_SCOPE_CONTROLS)} fail={len(both)}"]))
    print(f"== bf16_bindings rc={results['bf16_bindings'][0]}\n{results['bf16_bindings'][1]}", flush=True)

    def control_failed_at_runtime(key: str, tag: str) -> bool:
        rc, out = results[key]
        return rc == 1 and not out.startswith("COMPILE:") and bool(re.search(rf"^{tag} cases=\d+ fail=[1-9]\d*$", out, re.M))

    ok = (results["issue6"][0] == 0 and control_failed_at_runtime("issue6_control_32bit_max", "ISSUE6")
          and results["issue11"][0] == 0 and control_failed_at_runtime("issue11_control_32bit_min", "ISSUE11")
          and results["issue1"][0] == 0 and results["issue7_plan"][0] == 0 and results["issue7_C"][0] == 0
          and all(results[k][0] == 0 for k in ("issue12", "issue9_max_rows", "issue9_scratch", "issue9_scratch_hip", "issue8_fits",
                                               "issue8_scalars", "issue8_disjoint", "issue8_prewarm", "issue8_rocm_guard",
                                               "bf16_guards", "bf16_math", "bf16_bindings", "bf16_rotations",
                                               "bf16_device", "bf16_order", "bf16_epi_guards", "bf16_epi_math",
                                               "moe_swiglu"))
          and control_failed_at_runtime("issue7_C_ofast_control", "ISSUE7_C")
          and control_failed_at_runtime("issue8_scalars_ofast_control", "ISSUE8_SCALARS") and not unbound)
    print("issue7 float arguments checked:", named)
    print("issue7 named arguments:", sum(len(v) for v in FINITE_ROSTER.values()), "in", len(FINITE_ROSTER), "_C entrypoints")
    if unbound:
        print("FAIL: _C entrypoints not bound through finite_args<>:", unbound)
    print("CSRC_GUARDS_PASS" if ok else "CSRC_GUARDS_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
