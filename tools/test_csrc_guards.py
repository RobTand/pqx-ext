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
  #12 the OptionBMoePlan swiglu_softcap limits, checked after the fp32 cast against FLT_MIN.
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


def rocm_only_findings(text: str, needles=ROCM_ONLY) -> list:
    """The needles that are not on exactly one code line inside `#if defined(USE_ROCM)`: every enclosing conditional
    in its #if branch, not disabled by `#if 0`, and no other one that names USE_ROCM. Comments do not count."""
    cleaned = _CPP_COMMENT_OR_STR.sub(lambda m: m.group(0) if m.group(0).startswith('"') else "\n" * m.group(0).count("\n"), text)
    stack, found = [], {n: [] for n in needles}
    for code in cleaned.splitlines():
        d = re.match(r"\s*#\s*(ifdef|ifndef|if|elif|else|endif)\b(.*)", code)
        if d and d.group(1).startswith("if"):
            stack.append(" ".join(f"#{d.group(1)} {d.group(2)}".split()))
        elif d and not stack:
            return [f"#{d.group(1)} without #if"]
        elif d:
            stack[-1:] = [] if d.group(1) == "endif" else [f"#{d.group(1)}"]   # #elif or #else: not the #if branch
        else:
            for n in needles:
                if n in code:
                    found[n].append(list(stack))
    bad = [f"unterminated {stack}"] if stack else []
    for n, frames in found.items():
        if len(frames) != 1 or "#if defined(USE_ROCM)" not in frames[0] or any(
                not f.startswith("#if") or re.fullmatch(r"#if\s+\(*0\)*", f) or ("USE_ROCM" in f and f != "#if defined(USE_ROCM)")
                for f in frames[0]):
            bad.append(f"{n} must be on one line inside #if defined(USE_ROCM), found under {frames}")
    return bad


def rocm_scope_control_failures() -> list:
    return [src for src, want in ROCM_SCOPE_CONTROLS.items() if (not rocm_only_findings(src, ("X",))) != want]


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
        return -1, "COMPILE: " + cc.stderr[-1500:]
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120)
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
    scope = [f"FAIL: scope control {src!r}" for src in rocm_scope_control_failures()] + [
        f"FAIL: csrc/bindings.cpp: {f}" for f in rocm_only_findings(bc)]
    results["issue8_rocm_guard"] = (1 if scope else 0, "\n".join(scope + [
        f"ISSUE8_ROCM_GUARD lines={len(ROCM_ONLY)} controls={len(ROCM_SCOPE_CONTROLS)} fail={len(scope)}"]))
    print(f"== issue8_rocm_guard rc={results['issue8_rocm_guard'][0]}\n{results['issue8_rocm_guard'][1]}", flush=True)

    def control_failed_at_runtime(key: str, tag: str) -> bool:
        rc, out = results[key]
        return rc == 1 and not out.startswith("COMPILE:") and bool(re.search(rf"^{tag} cases=\d+ fail=[1-9]\d*$", out, re.M))

    ok = (results["issue6"][0] == 0 and control_failed_at_runtime("issue6_control_32bit_max", "ISSUE6")
          and results["issue11"][0] == 0 and control_failed_at_runtime("issue11_control_32bit_min", "ISSUE11")
          and results["issue1"][0] == 0 and results["issue7_plan"][0] == 0 and results["issue7_C"][0] == 0
          and all(results[k][0] == 0 for k in ("issue12", "issue9_max_rows", "issue9_scratch", "issue9_scratch_hip", "issue8_fits",
                                               "issue8_scalars", "issue8_disjoint", "issue8_prewarm", "issue8_rocm_guard"))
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
