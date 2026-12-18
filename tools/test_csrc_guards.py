#!/usr/bin/env python3
"""Host tests of the csrc/ guards of issues #1, #6 and #7 (not part of the package; needs g++).
Each harness compiles a slice of the real source, so the test tracks the code it guards:
  #6  the weight_ranges_ merge and the out-overlap check of OptionBMoePlan, after hipify's literal std max/min
      rewrite, against HIP's int-only host max/min, at 64-bit addresses;
  #1  the reconstruct_slice index-count checks of csrc/bindings.cpp at 2^31 - 1, 2^31 and 2^31 + 1, and the two
      signed 32-bit index expressions of the vendored reconstruct_tile at the largest admitted coordinates;
  #7  the OptionBMoePlan act_limit guards and every float argument of the eight _C entrypoints bound through
      finite_args<>, whose stubs are made from the real vendored declarations; -O3 must refuse each non-finite
      value, and an -Ofast control of finite_args<> must not.
Usage: python -I -B tools/test_csrc_guards.py [--root REPO]. Exit 0 when every case passes."""
import argparse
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


def declaration(headers: str, fn: str) -> str:
    m = re.search(rf"\bvoid\s+{fn}\s*\((.*?)\);", headers, re.S)
    if not m:
        raise SystemExit(f"FAIL: no vendored declaration of {fn}")
    return m.group(1)


def float_params(params: str) -> list:
    return [p.split()[-1] for p in (" ".join(x.split()) for x in params.split(",")) if re.match(r"(const )?float \w+$", p)]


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
    vendor = rd("csrc/vendor/exllamav3_ext/quant/reconstruct.cu")
    results, named, unbound = {}, {}, []
    with tempfile.TemporaryDirectory() as tdir:
        td = Path(tdir)

        def run(key, make, flags):
            try:
                results[key] = build_run(td, key, make(), flags)
            except Missing as exc:
                results[key] = (2, f"FAIL: {exc}")
            print(f"== {key} rc={results[key][0]}\n{results[key][1]}", flush=True)

        rel = "csrc/optionb/optionb_moe_host.cu"
        h6 = lambda m: HARNESS_6.replace("@CHECK@", lines_between(host, "auto wr_it = std::lower_bound(", "prev.hi <= out_lo", rel)
                                         + "\n        }").replace("@MERGE@", m)
        run("issue6", lambda: h6(hipify(lines_between(host, "std::sort(weight_ranges_.begin()", "weight_ranges_.resize(wr_n);", rel))),
            ["-O3", "-Wall", "-Wextra"])
        run("issue6_control_32bit_max", lambda: h6(CONTROL_MERGE_6), ["-O3", "-w"])

        packed = re.search(r"g_packed \+= (.+);", vendor).group(1)
        out = re.search(r"\(\(int4\*\) g_unpacked\) \+ (.+);", vendor).group(1)
        run("issue1", lambda: HARNESS_1.replace("@PACKED@", packed).replace("@OUT@", out)
            .replace("@KINTMAX@", lines_between(bc, "constexpr int64_t kIntMax", "kIntMax", "csrc/bindings.cpp"))
            .replace("@CHECKS@", lines_between(bc, "TORCH_CHECK(rows * packed_cols * packed_size", "unpacked int4 element count",
                                                "csrc/bindings.cpp")), O3)

        run("issue7_plan", lambda: HARNESS_7_PLAN.replace("@GUARD@", lines_between(
            host, "const double f32_max", "act_limit2 must be finite", rel)), O3)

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
    def control_failed_at_runtime(key: str, tag: str) -> bool:
        rc, out = results[key]
        return rc == 1 and not out.startswith("COMPILE:") and bool(re.search(rf"^{tag} cases=\d+ fail=[1-9]\d*$", out, re.M))

    ok = (results["issue6"][0] == 0 and control_failed_at_runtime("issue6_control_32bit_max", "ISSUE6")
          and results["issue1"][0] == 0 and results["issue7_plan"][0] == 0 and results["issue7_C"][0] == 0
          and control_failed_at_runtime("issue7_C_ofast_control", "ISSUE7_C") and not unbound)
    print("issue7 float arguments checked:", named)
    print("issue7 named arguments:", sum(len(v) for v in FINITE_ROSTER.values()), "in", len(FINITE_ROSTER), "_C entrypoints")
    if unbound:
        print("FAIL: _C entrypoints not bound through finite_args<>:", unbound)
    print("CSRC_GUARDS_PASS" if ok else "CSRC_GUARDS_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
