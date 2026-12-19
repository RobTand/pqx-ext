// SPDX-License-Identifier: MIT
// Host equivalence and guard test of the fused BF16 MoE activation and reduce (csrc/pqx_moe_bf16_swiglu.cuh), built and
// run by tools/test_csrc_guards.py. No device runs here: the kernels' bodies, host-compiled, run under the header's host
// emulation of each grid, which repeats the kernels' block, lane and operation order. Oracles: the scalar math of
// csrc/pqx_bf16_math.cuh in the IEEE mode, the clamped SwiGLU in fp64, an fp64 Sylvester Hadamard and an fp64 reduction.
// Both arms run in one process: IEEE, then the x86 FTZ and DAZ bits set around every computation of the kernels' bodies
// (the oracles run with IEEE). Each RED control breaks one contract and must fail.
// Build: g++ -O3 -std=c++17 -Wall -Wextra -Werror -DPQX_BF16_HOST_TEST -DPQX_COMPAT_HOST_TEST -I csrc
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#include <xmmintrin.h>

#include "pqx_moe_bf16_swiglu.cuh"

static bool g_ftz = false;
static unsigned g_csr = 0;
static void dev_mode() { _mm_setcsr(g_ftz ? (g_csr | 0x8040u) : g_csr); }   // FTZ bit 15, DAZ bit 6
static void ieee_mode() { _mm_setcsr(g_csr); }

static long g_bad = 0;
static void section(const char* name, long checks, long bad)
{
    std::printf("SECTION %-34s checks=%ld bad=%ld\n", name, checks, bad);
    g_bad += bad;
}
static void red(const char* name, long fails, long of)
{
    std::printf("RED %-52s %ld of %ld fail (must be > 0)\n", name, fails, of);
    if (fails <= 0)
        ++g_bad;
}

static uint32_t fb(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float ff(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }
static const double kU = std::ldexp(1.0, -24);
static double gam(double n) { return n * kU / (1.0 - n * kU); }
static int64_t pad128(int64_t n) { return (n + 127) / 128 * 128; }

// ---------------------------------------------------------------------------------------------------------------------
// 1. Kernel A against the original pqx_bf16_to_f16_clamp / pqx_f32_to_f16 and an independent routing map
static void test_prep(std::mt19937_64& rng)
{
    long checks = 0, bad = 0, cases = 0;
    const int64_t gE = 64, lE = 16;
    std::vector<int64_t> g2l(gE);
    for (int64_t e = 0; e < gE; ++e)
    {
        const uint64_t r = rng() % 8;
        g2l[e] = r < 5 ? static_cast<int64_t>(rng() % lE) : r == 5 ? -1 : r == 6 ? lE + static_cast<int64_t>(rng() % 5) : -7;
    }
    struct Cfg { int64_t bsz; int32_t H, Hi, topk; int32_t xd, idd, wd; int64_t xs_extra; int x_off; };
    std::vector<Cfg> cfgs;
    const int64_t bszs[] = { 0, 1, 2, 3, 7, 8, 16, 31, 32 };
    const int32_t Hs[] = { 1, 7, 8, 100, 128, 257, 1000 };
    const int32_t topks[] = { 1, 2, 7, 8, 16, 32 };
    for (int i = 0; i < 120; ++i)
    {
        Cfg c{};
        c.bsz = bszs[i % 9]; c.H = Hs[(i / 3) % 7]; c.topk = topks[(i / 7) % 6];
        c.Hi = static_cast<int32_t>(pad128(c.H)) + ((i & 8) ? 128 : 0);
        c.xd = (i & 1) ? kPqxMoeF16 : kPqxMoeBF16; c.idd = (i & 2) ? kPqxMoeI32 : kPqxMoeI64;
        c.wd = i % 3 == 0 ? kPqxMoeF32 : i % 3 == 1 ? kPqxMoeBF16 : kPqxMoeF16;
        c.xs_extra = (i & 4) ? 3 : 0; c.x_off = (i & 16) ? 1 : 0;
        cfgs.push_back(c);
    }
    cfgs.push_back(Cfg{ 256, 256, 256, 8, kPqxMoeBF16, kPqxMoeI64, kPqxMoeF32, 0, 0 });   // every bf16 pattern once
    for (size_t ci = 0; ci < cfgs.size(); ++ci)
    {
        const Cfg& c = cfgs[ci];
        const bool all = ci + 1 == cfgs.size();
        const int64_t xs = c.H + c.xs_extra, ws = c.topk + (c.xs_extra ? 1 : 0);
        const int64_t xn = c.bsz ? (c.bsz - 1) * xs + c.H : 0;
        std::vector<uint16_t> x(static_cast<size_t>(xn + c.x_off));
        for (int64_t i = 0; i < xn; ++i)
            x[static_cast<size_t>(i + c.x_off)] = all ? static_cast<uint16_t>(i) : static_cast<uint16_t>(rng());
        const int64_t idn = c.bsz ? (c.bsz - 1) * ws + c.topk : 0;
        std::vector<int64_t> ids64(static_cast<size_t>(idn));
        std::vector<int32_t> ids32(static_cast<size_t>(idn));
        std::vector<float> w32(static_cast<size_t>(idn));
        std::vector<uint16_t> w16(static_cast<size_t>(idn));
        const int64_t odd[] = { -1, -5, gE, gE + 1000, INT64_MIN, INT64_MAX, (INT64_C(1) << 32) + 3 };
        for (int64_t i = 0; i < idn; ++i)
        {
            const uint64_t r = rng() % 10;
            ids64[i] = r < 8 ? static_cast<int64_t>(rng() % gE) : odd[rng() % 7];
            ids32[i] = r < 8 ? static_cast<int32_t>(ids64[i]) : static_cast<int32_t>(odd[rng() % 4]);
            const uint32_t wb = rng() % 5 == 0 ? static_cast<uint32_t>(rng()) : fb(std::ldexp(static_cast<float>(rng() % 1000), -10));
            w32[i] = ff(wb); w16[i] = static_cast<uint16_t>(rng());
        }
        std::vector<uint16_t> x16(static_cast<size_t>(c.bsz * c.Hi)), rw(static_cast<size_t>(c.bsz * c.topk));
        std::vector<int64_t> sel(static_cast<size_t>(c.bsz * c.topk));
        PqxMoePrepParams p{};
        p.x = c.bsz ? x.data() + c.x_off : nullptr; p.x_dtype = c.xd; p.x_stride = xs;
        p.ids = c.bsz ? (c.idd == kPqxMoeI64 ? static_cast<const void*>(ids64.data()) : static_cast<const void*>(ids32.data())) : nullptr;
        p.ids_dtype = c.idd; p.ids_stride = ws;
        p.w = c.bsz ? (c.wd == kPqxMoeF32 ? static_cast<const void*>(w32.data()) : static_cast<const void*>(w16.data())) : nullptr;
        p.w_dtype = c.wd; p.w_stride = ws;
        p.g2l = g2l.data(); p.global_E = gE; p.local_E = lE;
        p.x16 = c.bsz ? x16.data() : nullptr; p.sel = c.bsz ? sel.data() : nullptr; p.rw = c.bsz ? rw.data() : nullptr;
        p.bsz = c.bsz; p.H = c.H; p.Hi = c.Hi; p.topk = c.topk;
        dev_mode();
        const char* why = pqx_moe_bf16_prep_host(p);
        ieee_mode();
        ++cases;
        if (why) { std::printf("BAD prep case %zu refused: %s\n", ci, why); ++bad; continue; }
        for (int64_t r = 0; r < c.bsz; ++r)
        {
            for (int32_t col = 0; col < c.Hi; ++col)
            {
                uint16_t want = 0;
                if (col < c.H)
                {
                    const uint16_t v = x[static_cast<size_t>(r * xs + col + c.x_off)];
                    want = c.xd == kPqxMoeBF16 ? pqx_bf16_to_f16_clamp(v) : v;
                }
                ++checks; bad += x16[static_cast<size_t>(r * c.Hi + col)] != want;
            }
            for (int32_t k = 0; k < c.topk; ++k)
            {
                const int64_t i = r * ws + k;
                const int64_t id = c.idd == kPqxMoeI64 ? ids64[i] : ids32[i];
                const int64_t want = id >= 0 && id < gE && g2l[id] >= 0 && g2l[id] < lE ? g2l[id] : -1;
                const float wf = c.wd == kPqxMoeF32 ? w32[i] : c.wd == kPqxMoeF16 ? pqx_f16_to_f32(w16[i]) : pqx_bf16_to_f32(w16[i]);
                checks += 2;
                bad += sel[static_cast<size_t>(r * c.topk + k)] != want;
                bad += rw[static_cast<size_t>(r * c.topk + k)] != pqx_f32_to_f16(wf);
            }
        }
    }
    std::printf("prep cases=%ld (bsz 0..256, topk 1..32, H 1..1000, bf16/f16 x, i32/i64 ids, f32/bf16/f16 w)\n", cases);
    section("1_kernel_A_prep", checks, bad);
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Kernel B element: the clamped SwiGLU in fp64 (clamp before silu, then the pre-down routing weight)
// Bound (derived): exp: Horner of degree 7 without FMA, 14 roundings: gamma_14 * e^|r| / e^-|r| <= 2 gamma_14; Taylor
// remainder |r|^8 / 8! * e^(2|r|) <= 1.05e-8; reduction error |delta r| <= u (128 |ln2lo| + ln2 / 2) <= 2.2e-8; ln2 split
// error 128 * 2^-37 <= 1.8e-9. silu adds 1 + e and the division (2u), the two products 2u, plus 2u of slack in the
// first-order sum. Absolute: one fp32 subnormal ulp 2^-149 for each rounding (silu, * u', * w) scaled by what follows
// it; for g' < -88.72283 (kPqxMoeExpMaxBits) the overflow of exp(-g') gives +-0, and |silu(g')| < 88.73 exp(-88.72)
// < 2.7e-37. The relative-error statistic (MEASURED) covers g' > -88 and |ref| > 1e-30; the bound covers every input.
static const double kRel = 2.0 * gam(14) + 6.0 * kU + 1.05e-8 + 2.2e-8 + 1.8e-9;

static double ref_swiglu(float g, float u, float limit, float w, double* gc = nullptr, double* uc = nullptr)
{
    double gd = g, ud = u;
    if (limit != 0.0f)
    {
        gd = std::isnan(gd) ? gd : (gd > limit ? static_cast<double>(limit) : gd);
        ud = std::isnan(ud) ? ud : (ud > limit ? static_cast<double>(limit) : ud < -limit ? -static_cast<double>(limit) : ud);
    }
    if (gc) *gc = gd;
    if (uc) *uc = ud;
    const double s = gd / (1.0 + std::exp(-gd));
    return static_cast<double>(w) * (s * ud);
}

// _swiglu returns an fp32 tensor: silu(g') * u' at or past the fp32 overflow threshold is +-Inf before the weight
static const double kTop = 3.4028235677973366e38;   // FLT_MAX + half an ulp
static double ref_su(float g, float u, float limit)
{
    double gc, uc;
    ref_swiglu(g, u, limit, 1.0f, &gc, &uc);
    return gc / (1.0 + std::exp(-gc)) * uc;
}

static double g_max_rel = 0.0;
static bool g_track = true;   // off while a RED control calls core_ok
static char g_max_at[256] = "";
static bool core_ok(float kernel, float g, float u, float limit, float w)
{
    double gc, uc;
    double ref = ref_swiglu(g, u, limit, w, &gc, &uc);
    const double su = ref_su(g, u, limit);
    // the intermediate overflows: Inf times w (w == 0 gives NaN); a value within the bound of the threshold may round
    // either way, and either result then counts
    if (!std::isnan(su) && std::fabs(su) >= kTop * (1.0 - kRel) && std::isinf(kernel) && (kernel > 0) == (ref > 0))
        return true;
    if (!std::isnan(su) && std::fabs(su) > kTop * (1.0 + kRel))
        ref = static_cast<double>(w) * std::copysign(INFINITY, su);
    // The fp32 silu(g') is +-0 when exp(-g') overflows (g' < -88.72283, kPqxMoeExpMaxBits) and may round to +-0 when
    // |silu(g')| < 2^-149 (fp32 exp(-g') == 1 for a subnormal g', then g' / 2 ties to 0), as torch's fp32 silu does:
    // an infinite u' then gives NaN (fp32 0 * Inf) where fp64 gives +-Inf
    const double s64 = gc / (1.0 + std::exp(-gc));
    const bool s_zero = gc < -static_cast<double>(ff(kPqxMoeExpMaxBits)) || (!std::isnan(s64) && std::fabs(s64) < 0x1p-149);
    if (s_zero && std::isinf(uc) && fb(kernel) == kPqxMoeQNaN)
        return true;
    if (std::isnan(ref))
        return fb(kernel) == kPqxMoeQNaN;
    if (std::isinf(ref) || std::fabs(ref) > kTop * (1.0 + kRel))
        return std::isinf(kernel) && (kernel > 0) == (ref > 0);
    if (std::isinf(kernel))
        return std::fabs(ref) >= kTop * (1.0 - kRel) && (kernel > 0) == (ref > 0);
    if (std::isnan(kernel))
        return false;
    // one fp32 subnormal ulp (2^-149) for each of the three roundings (silu, * u', * w), carried by |u'| |w|, |w|, 1
    const double aw = std::fabs(static_cast<double>(w));
    const double floor = 0x1p-149 * (std::fabs(uc) * aw + aw + 1.0) +
                         (gc < -static_cast<double>(ff(kPqxMoeExpMaxBits)) ? 2.7e-37 * std::fabs(uc) * aw : 0.0);
    const double err = std::fabs(static_cast<double>(kernel) - ref);
    if (g_track && std::fabs(ref) > 1e-30 && gc > -88.0)
    {
        const double rel = err / std::fabs(ref);
        if (rel > g_max_rel)
        {
            g_max_rel = rel;
            std::snprintf(g_max_at, sizeof(g_max_at), "g=%a u=%a limit=%g w=%g kernel=%a ref=%a", static_cast<double>(g),
                          static_cast<double>(u), static_cast<double>(limit), static_cast<double>(w), static_cast<double>(kernel), ref);
        }
    }
    return err <= kRel * std::fabs(ref) + floor;
}

static float dev_core(float g, float u, float limit, float w)
{
    dev_mode();
    const float v = pqx_moe_swiglu_one(g, u, limit, w);
    ieee_mode();
    return v;
}

static void test_swiglu_core(std::mt19937_64& rng)
{
    long checks = 0, bad = 0, mode_diff = 0, finite_bad = 0;
    long red_post = 0, red_fmin = 0, red_limit = 0, red_post_n = 0, red_fmin_n = 0, red_limit_n = 0;
    const float limits[] = { 0.0f, 7.0f, 10.0f };
    const float us[] = { 1.0f, -3.5f, 0.25f, 1e-30f, 12.0f, ff(0x7FC00000u), ff(0x7F800000u), -0.0f, 9.5f, -11.0f };
    const float ws[] = { 1.0f, 0.37f };
    std::vector<float> gates;
    for (uint32_t h = 0; h < 65536; ++h) { gates.push_back(pqx_bf16_to_f32(static_cast<uint16_t>(h))); gates.push_back(pqx_f16_to_f32(static_cast<uint16_t>(h))); }
    const float special[] = { 10.0005f, 10.0f, 9.9999f, 7.0f, ff(0x41851591u), ff(0x41851592u), ff(0x41851593u), 88.72283f,
                              -88.72283f, -88.72284f, -88.7f, -89.0f, -100.0f, -16.63553f, ff(0x00000001u), ff(0x807FFFFFu),
                              0.0f, -0.0f, ff(0x7F800000u), ff(0xFF800000u), ff(0x7FC00000u), ff(0xFFC00001u), 1e-8f, -1e-8f };
    for (float s : special) gates.push_back(s);
    for (int i = 0; i < 300000; ++i) gates.push_back(std::ldexp(static_cast<float>(static_cast<int64_t>(rng() % 2000001) - 1000000), -14));
    for (int i = 0; i < 100000; ++i) gates.push_back(ff(static_cast<uint32_t>(rng())));
    for (size_t gi = 0; gi < gates.size(); ++gi)
    {
        const float g = gates[gi];
        const bool wide = gi < 2 * 65536 + sizeof(special) / sizeof(float);
        for (float limit : limits)
            for (int ui = 0; ui < (wide ? 10 : 2); ++ui)
                for (float w : ws)
                {
                    const float u = wide ? us[ui] : ff((fb(std::ldexp(static_cast<float>(rng() % 4000), -8)) ^ (ui ? 0x80000000u : 0u)));
                    const float v = dev_core(g, u, limit, w);
                    if (g_ftz) { const float vi = pqx_moe_swiglu_one(g, u, limit, w); mode_diff += fb(vi) != fb(v); }
                    ++checks;
                    if (!core_ok(v, g, u, limit, w))
                    {
                        if (bad < 4 || (!std::isinf(v) && finite_bad++ < 12)) std::printf("BAD core g=%a u=%a limit=%g w=%g kernel=%a ref=%a\n", static_cast<double>(g),
                                                 static_cast<double>(u), static_cast<double>(limit), static_cast<double>(w),
                                                 static_cast<double>(v), ref_swiglu(g, u, limit, w));
                        ++bad;
                    }
                    if (limit == 10.0f && w == 1.0f)
                    {
                        g_track = false;
                        // RED (a): the vendored order, clamp after silu: min(silu(g), L) * clamp(u)
                        if (!std::isnan(g) && g > limit)
                        {
                            dev_mode();
                            const float sg = pqx_moe_silu(g);
                            const float post = pqx_bf16_fmul(sg > limit ? limit : sg, pqx_fclamp_nan(u, -limit, limit));
                            ieee_mode();
                            ++red_post_n; red_post += !core_ok(std::isnan(post) ? ff(kPqxMoeQNaN) : post, g, u, limit, w);
                        }
                        // RED (b): fminf swallows a NaN gate (fminf(NaN, L) == L)
                        if (std::isnan(g) && !std::isnan(u))
                        {
                            dev_mode();
                            const float gm = std::fmin(g, limit);
                            const float fmin = pqx_bf16_fmul(pqx_moe_silu(gm), std::fmin(std::fmax(u, -limit), limit));
                            ieee_mode();
                            ++red_fmin_n; red_fmin += !core_ok(fmin, g, u, limit, w);
                        }
                        // RED (c): a wrong limit (10.5 for 10)
                        if (!std::isnan(g) && g > 10.0f && !std::isnan(u))
                        {
                            ++red_limit_n; red_limit += !core_ok(dev_core(g, u, 10.5f, w), g, u, limit, w);
                        }
                        g_track = true;
                    }
                }
    }
    std::printf("MEASURED swiglu core max relative error vs fp64 = %.3e (bound %.3e = %.1f u) mode_diff=%ld\n", g_max_rel, kRel,
                kRel / kU, mode_diff);
    std::printf("MEASURED swiglu core max relative error at %s\n", g_max_at);
    red("B (a) post-SiLU clamp min(silu(g), L) * clamp(u)", red_post, red_post_n);
    red("B (b) fminf NaN gate -> L (NaN swallowed)", red_fmin, red_fmin_n);
    red("B (c) limit 10.5 for swiglu_limit 10", red_limit, red_limit_n);
    section("2_kernel_B_core_vs_fp64", checks, bad + mode_diff);
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Kernel B grid: layouts, dtypes, pre-down weight, padding, gaps; fused down input against an fp64 Hadamard
static uint16_t to_dtype_bits(float v, int32_t d) { return d == kPqxMoeF16 ? pqx_f32_to_f16(v) : pqx_f32_to_bf16(v); }
static float from_bits(uint16_t h, int32_t d) { return d == kPqxMoeF16 ? pqx_f16_to_f32(h) : pqx_bf16_to_f32(h); }
static double half_ulp(double x, int32_t d)   // half an ulp of |x| in the f16 / bf16 output format
{
    const int mant = d == kPqxMoeF16 ? 10 : 7, emin = d == kPqxMoeF16 ? -14 : -126;
    int e = x > 0 ? static_cast<int>(std::floor(std::log2(x))) : emin;
    e = e < emin ? emin : e;
    return std::ldexp(1.0, e - mant - 1);
}

static bool had_elem_ok(float gf, double ref, double err, int32_t outd)
{
    if (std::isnan(ref))
        return std::isnan(gf);
    if (std::isnan(gf))
        return false;
    const double max_fin = outd == kPqxMoeF16 ? 65504.0 : 3.3895313892515355e38;
    const double ovf = max_fin + half_ulp(max_fin, outd);
    if (std::isinf(ref))
        return std::isinf(gf) && std::signbit(gf) == std::signbit(ref);
    if (std::isinf(gf))
        return (std::fabs(ref) + err >= ovf) && (std::signbit(gf) == std::signbit(ref));
    if (std::fabs(ref) - err >= ovf)
        return false;
    const double tol = err + half_ulp(std::fabs(ref) + err, outd);
    return std::fabs(static_cast<double>(gf) - ref) <= tol;
}

static double had_derived_err(double sum_abs, double sum_suh)
{
    // Derived bound for had128(core * down_suh) / sqrt(128):
    //   - Relative error: 1 mul + 7 butterfly stages + 1 rscale mul + rscale rounding <= gam(10) * sum(|a_q|) / sqrt(128).
    //   - Absolute flush/subnormal floor: under DAZ+FTZ (eta = 2^-126), DAZ on a subnormal core_q before * s_q causes
    //     error < eta * max(|s_q|, 1), amplified by at most (1 + gam(9)) through the 7 stages, plus <= 2*eta per stage
    //     summed over the tree (254*eta) + pre-rscale DAZ (eta) + post-rscale FTZ (eta).
    //     Under IEEE (eta = 2^-149), only subnormal rounding applies without down_suh DAZ amplification.
    const double inv_sqrt128 = 1.0 / std::sqrt(128.0);
    const double eta = g_ftz ? std::ldexp(1.0, -126) : std::ldexp(1.0, -149);
    const double abs_err = g_ftz
        ? eta * inv_sqrt128 * ((1.0 + gam(9)) * sum_suh + 255.0) + eta
        : eta * inv_sqrt128 * 256.0 + eta;
    return gam(10) * sum_abs * inv_sqrt128 + abs_err;
}

static void test_swiglu_grid(std::mt19937_64& rng)
{
    long checks = 0, bad = 0, cases = 0, had_bitdiff = 0;
    long r_had_nan = 0, r_had_nan_n = 0, r_had_inf = 0, r_had_inf_n = 0, r_had_ovf_fin = 0, r_had_ovf_fin_n = 0;
    long r_subnorm_old = 0, r_subnorm_old_n = 0;
    const int32_t Is[] = { 1, 5, 128, 200, 384 };
    const int64_t rowss[] = { 0, 1, 3, 8, 33 };
    const float limits[] = { 0.0f, 7.0f, 10.0f };
    for (int ci = 0; ci < 360; ++ci)
    {
        const int64_t rows = rowss[ci % 5];
        const int32_t I = Is[(ci / 5) % 5], I_pad = static_cast<int32_t>(pad128(I)) + ((ci & 64) ? 128 : 0);
        const int32_t layout = ci % 3, ind = (ci / 3) % 3, outd = (ci & 1) ? kPqxMoeF16 : kPqxMoeBF16;
        const int wsel = (ci / 9) % 4;   // 0 none, 1 f32, 2 f16, 3 bf16
        const float limit = limits[(ci / 7) % 3];
        const bool had = (ci / 2) % 2 == 1;
        const int64_t out_stride = I_pad + ((ci & 32) ? 4 : 0);
        const int64_t es = pqx_moe_esize(ind);
        const int64_t stride = (layout == kPqxMoeSeparate ? I : 2 * I) + ((ci & 16) ? 3 : 0);
        // logical gate / up, exact in the input dtype
        std::vector<float> G(static_cast<size_t>(rows * I)), U(static_cast<size_t>(rows * I));
        for (size_t i = 0; i < G.size(); ++i)
        {
            const float gv = std::ldexp(static_cast<float>(static_cast<int64_t>(rng() % 6001) - 3000), -7);
            const float uv = std::ldexp(static_cast<float>(static_cast<int64_t>(rng() % 6001) - 3000), -8);
            G[i] = ind == kPqxMoeF32 ? gv : from_bits(to_dtype_bits(gv, ind), ind);
            U[i] = ind == kPqxMoeF32 ? uv : from_bits(to_dtype_bits(uv, ind), ind);
            if (rng() % 97 == 0) G[i] = ff(0x7FC00000u);
        }
        const int64_t span = layout == kPqxMoeSeparate ? I : 2 * I;
        const int64_t n_in = rows ? (rows - 1) * stride + span : 0;
        std::vector<unsigned char> inb(static_cast<size_t>(n_in * es)), upb(static_cast<size_t>(layout == kPqxMoeSeparate ? n_in * es : 0));
        auto put = [&](std::vector<unsigned char>& buf, int64_t idx, float v) {
            if (ind == kPqxMoeF32) std::memcpy(buf.data() + idx * 4, &v, 4);
            else { const uint16_t h = to_dtype_bits(v, ind); std::memcpy(buf.data() + idx * 2, &h, 2); }
        };
        for (int64_t r = 0; r < rows; ++r)
            for (int32_t i = 0; i < I; ++i)
            {
                const float g = G[static_cast<size_t>(r * I + i)], u = U[static_cast<size_t>(r * I + i)];
                if (layout == kPqxMoeSeparate) { put(inb, r * stride + i, g); put(upb, r * stride + i, u); }
                else if (layout == kPqxMoeConcat) { put(inb, r * stride + i, g); put(inb, r * stride + I + i, u); }
                else { put(inb, r * stride + 2 * i, g); put(inb, r * stride + 2 * i + 1, u); }
            }
        std::vector<float> wf(static_cast<size_t>(rows));
        std::vector<uint16_t> wh(static_cast<size_t>(rows));
        const int32_t wd = wsel == 1 ? kPqxMoeF32 : wsel == 2 ? kPqxMoeF16 : kPqxMoeBF16;
        for (int64_t r = 0; r < rows; ++r)
        {
            wf[r] = std::ldexp(static_cast<float>(rng() % 1024), -10);
            wh[r] = to_dtype_bits(wf[r], wd == kPqxMoeF32 ? kPqxMoeF16 : wd);
            if (wd != kPqxMoeF32) wf[r] = from_bits(wh[r], wd);
        }
        const int64_t lE = 5;
        std::vector<int64_t> sel(static_cast<size_t>(rows));
        std::vector<std::vector<uint16_t>> suh(static_cast<size_t>(lE), std::vector<uint16_t>(static_cast<size_t>(I_pad)));
        std::vector<uint16_t> table;
        for (int64_t e = 0; e < lE; ++e)
        {
            for (auto& s : suh[e]) s = pqx_f32_to_f16((rng() & 1 ? 1.0f : -1.0f) * std::ldexp(static_cast<float>(512 + rng() % 512), -9));
            table.insert(table.end(), suh[e].begin(), suh[e].end());
        }
        for (int64_t r = 0; r < rows; ++r) { const uint64_t q = rng() % 8; sel[r] = q < 6 ? static_cast<int64_t>(rng() % lE) : q == 6 ? -1 : lE + 2; }
        const int64_t n_out = rows ? (rows - 1) * out_stride + I_pad : 0;
        std::vector<uint16_t> out(static_cast<size_t>(n_out), 0xA5A5u);
        PqxMoeSwigluParams p{};
        p.in_dtype = ind; p.I = I; p.I_pad = I_pad; p.rows = rows; p.limit = limit;
        const char* set_why = pqx_moe_swiglu_set_input(p, layout, rows ? inb.data() : nullptr, upb.empty() ? nullptr : upb.data(), stride);
        if (set_why) { std::printf("BAD swiglu case %d set_input refused: %s\n", ci, set_why); ++bad; continue; }
        p.slot_w = wsel == 0 || !rows ? nullptr : wd == kPqxMoeF32 ? static_cast<const void*>(wf.data()) : static_cast<const void*>(wh.data());
        p.w_dtype = wd;
        p.out = rows ? out.data() : nullptr; p.out_dtype = outd; p.out_stride = out_stride;
        if (had) { p.sel = rows ? sel.data() : nullptr; p.down_suh = table.data(); p.local_E = lE; }
        if (had && !rows) p.down_suh = table.data();
        dev_mode();
        const char* why = pqx_moe_swiglu_clamp_host(p);
        ieee_mode();
        ++cases;
        if (why) { std::printf("BAD swiglu case %d refused: %s\n", ci, why); ++bad; continue; }
        for (int64_t r = 0; r < rows; ++r)
        {
            const float w = wsel == 0 ? 1.0f : wf[r];
            std::vector<float> core(static_cast<size_t>(I_pad), 0.0f);
            for (int32_t i = 0; i < I; ++i)
            {
                const float g = G[static_cast<size_t>(r * I + i)], u = U[static_cast<size_t>(r * I + i)];
                core[i] = dev_core(g, u, limit, w);
                ++checks; bad += !core_ok(core[i], g, u, limit, w);
            }
            const uint16_t* o = out.data() + r * out_stride;
            for (int64_t c = I_pad; c < (r + 1 < rows ? out_stride : I_pad); ++c) { ++checks; bad += o[c] != 0xA5A5u; }
            const bool active = sel[r] >= 0 && sel[r] < lE;
            if (!had)
            {
                for (int32_t c = 0; c < I_pad; ++c) { ++checks; bad += o[c] != to_dtype_bits(core[c], outd); }
                continue;
            }
            if (!active)
            {
                for (int32_t c = 0; c < I_pad; ++c) { ++checks; bad += o[c] != 0u; }
                continue;
            }
            const std::vector<uint16_t>& s = suh[static_cast<size_t>(sel[r])];
            for (int32_t c0 = 0; c0 < I_pad; c0 += 128)
            {
                // independent IEEE fp32 emulation of shuffle_had_f4x32 order, and fp64 Sylvester Hadamard
                float v[128];
                double a64[128], sum_abs = 0.0, sum_suh = 0.0;
                for (int k = 0; k < 128; ++k)
                {
                    const float sf = pqx_f16_to_f32(s[c0 + k]);
                    v[k] = core[c0 + k] * sf;
                    a64[k] = static_cast<double>(core[c0 + k]) * static_cast<double>(sf);
                    sum_abs += std::fabs(a64[k]);
                    sum_suh += std::fmax(std::fabs(static_cast<double>(sf)), 1.0);
                }
                for (int l = 0; l < 32; ++l)
                {
                    float* q = v + 4 * l;
                    const float s0 = q[0] + q[1], d0 = q[0] - q[1], s1 = q[2] + q[3], d1 = q[2] - q[3];
                    q[0] = s0 + s1; q[1] = d0 + d1; q[2] = s0 - s1; q[3] = d0 - d1;
                }
                for (int m = 1; m < 32; m <<= 1)
                {
                    float o2[128];
                    std::memcpy(o2, v, sizeof(o2));
                    for (int l = 0; l < 32; ++l)
                        for (int j = 0; j < 4; ++j)
                            v[4 * l + j] = (l & m) ? o2[4 * (l ^ m) + j] - o2[4 * l + j] : o2[4 * l + j] + o2[4 * (l ^ m) + j];
                }
                const double err = had_derived_err(sum_abs, sum_suh);
                const uint16_t nan_bits = outd == kPqxMoeF16 ? 0x7E00u : 0x7FC0u;
                const uint16_t inf_bits = outd == kPqxMoeF16 ? 0x7C00u : 0x7F80u;
                const uint16_t ninf_bits = static_cast<uint16_t>(inf_bits | 0x8000u);
                const double max_fin = outd == kPqxMoeF16 ? 65504.0 : 3.3895313892515355e38;
                const double ovf = max_fin + half_ulp(max_fin, outd);
                for (int k = 0; k < 128; ++k)
                {
                    const float want = v[k] * 0.088388347648f;
                    const uint16_t got = o[c0 + k];
                    const bool nan = std::isnan(want);
                    if (!g_ftz) { ++checks; bad += got != to_dtype_bits(want, outd); }
                    else had_bitdiff += got != to_dtype_bits(want, outd);
                    double ref = 0.0;
                    for (int q = 0; q < 128; ++q) ref += (__builtin_popcount(static_cast<unsigned>(k & q)) & 1 ? -a64[q] : a64[q]);
                    ref /= std::sqrt(128.0);
                    const float gf = from_bits(got, outd);
                    ++checks;
                    if (nan != std::isnan(ref)) ++bad;
                    bad += !had_elem_ok(gf, ref, err, outd);
                    if (!std::isnan(ref))
                    {
                        ++r_had_nan_n;
                        const bool rejected = !had_elem_ok(from_bits(nan_bits, outd), ref, err, outd);
                        r_had_nan += rejected;
                        bad += !rejected;
                        if (!std::isinf(ref) && std::fabs(ref) + err < ovf)
                        {
                            for (uint16_t ib : { inf_bits, ninf_bits })
                            {
                                ++r_had_inf_n;
                                const bool irej = !had_elem_ok(from_bits(ib, outd), ref, err, outd);
                                r_had_inf += irej;
                                bad += !irej;
                            }
                        }
                    }
                }
            }
        }
    }
    // Deterministic DAZ amplification case: 128 identical elements with g = 2^-126, u = w = 1, down_suh = 128, bf16 out.
    // Core produces subnormal 2^-127; FTZ+DAZ flushes before * 128, giving 0 vs fp64 ref = 2^-116.5 (> fixed 2^-118).
    for (float lim : { 0.0f, 10.0f })
    {
        const int32_t I = 128;
        std::vector<float> gs(I, std::ldexp(1.0f, -126)), us(I, 1.0f), ws(1, 1.0f);
        std::vector<int64_t> sel(1, 0);
        std::vector<uint16_t> suh(I, pqx_f32_to_f16(128.0f)), out(I, 0xA5A5u);
        PqxMoeSwigluParams p{};
        p.in_dtype = kPqxMoeF32; p.I = I; p.I_pad = I; p.rows = 1; p.limit = lim;
        const char* set_why = pqx_moe_swiglu_set_input(p, kPqxMoeSeparate, gs.data(), us.data(), I);
        p.slot_w = ws.data(); p.w_dtype = kPqxMoeF32;
        p.out = out.data(); p.out_dtype = kPqxMoeBF16; p.out_stride = I;
        p.sel = sel.data(); p.down_suh = suh.data(); p.local_E = 1;
        dev_mode();
        const char* why = set_why ? set_why : pqx_moe_swiglu_clamp_host(p);
        ieee_mode();
        ++cases;
        if (why) { std::printf("BAD subnorm_had128 lim=%g refused: %s\n", static_cast<double>(lim), why); ++bad; continue; }
        const double core_val = std::ldexp(1.0, -127);
        const double sum_abs = 128.0 * core_val * 128.0;
        const double sum_suh = 128.0 * 128.0;
        const double err = had_derived_err(sum_abs, sum_suh);
        const double old_err = gam(10) * sum_abs / std::sqrt(128.0) + std::ldexp(1.0, -118);
        const double ref0 = sum_abs / std::sqrt(128.0);   // 2^-116.5
        const uint16_t want0 = pqx_f32_to_bf16(static_cast<float>(ref0));
        const float gf0 = pqx_bf16_to_f32(out[0]);
        ++checks;
        if (!g_ftz) bad += out[0] != want0;
        else
        {
            had_bitdiff += out[0] != want0;
            bad += out[0] != 0u;   // verify DAZ flush actually occurred
            ++r_subnorm_old_n;
            const bool old_rejects = !had_elem_ok(gf0, ref0, old_err, kPqxMoeBF16);
            r_subnorm_old += old_rejects;
            bad += !old_rejects;
        }
        ++checks; bad += !had_elem_ok(gf0, ref0, err, kPqxMoeBF16);
        ++r_had_nan_n;
        const bool nan_rej = !had_elem_ok(from_bits(0x7FC0u, kPqxMoeBF16), ref0, err, kPqxMoeBF16);
        r_had_nan += nan_rej;
        bad += !nan_rej;
        for (int k = 1; k < I; ++k) { ++checks; bad += out[k] != 0u; }
        std::printf("subnorm_had128 lim=%g ref=%.6e got=%.6e diff=%.6e derived_err=%.6e old_fixed_err=%.6e\n",
                    static_cast<double>(lim), ref0, static_cast<double>(gf0), std::fabs(static_cast<double>(gf0) - ref0),
                    err, old_err);
    }
    // Explicit FP16 & BF16 overflow-boundary controls:
    //   - below ovf (65506.37 +/- 0.04 < 65520 for f16; 3.390e38 +/- 1e35 < 3.39615e38 for bf16): accept max finite, reject Inf
    //   - exact RNE overflow tie with err=0 (65520.0 for f16; 0x1.ffp+127 for bf16): accept Inf, REJECT finite max
    ++checks; bad += !had_elem_ok(65504.0f, 65506.37, 0.04, kPqxMoeF16);
    ++checks; bad += !had_elem_ok(from_bits(0x7C00u, kPqxMoeF16), 65520.0, 0.0, kPqxMoeF16);
    ++checks; bad += !had_elem_ok(from_bits(0xFC00u, kPqxMoeF16), -65520.0, 0.0, kPqxMoeF16);
    const double bf16_max = 3.3895313892515355e38;
    const double bf16_ovf = bf16_max + half_ulp(bf16_max, kPqxMoeBF16);
    ++checks; bad += !had_elem_ok(static_cast<float>(bf16_max), 3.390e38, 1.0e35, kPqxMoeBF16);
    ++checks; bad += !had_elem_ok(from_bits(0x7F80u, kPqxMoeBF16), bf16_ovf, 0.0, kPqxMoeBF16);
    ++checks; bad += !had_elem_ok(from_bits(0xFF80u, kPqxMoeBF16), -bf16_ovf, 0.0, kPqxMoeBF16);
    {
        const bool rej_f16_inf = !had_elem_ok(from_bits(0x7C00u, kPqxMoeF16), 65506.37, 0.04, kPqxMoeF16);
        const bool rej_bf16_inf = !had_elem_ok(from_bits(0x7F80u, kPqxMoeBF16), 3.390e38, 1.0e35, kPqxMoeBF16);
        r_had_inf_n += 2; r_had_inf += rej_f16_inf + rej_bf16_inf; bad += (!rej_f16_inf) + (!rej_bf16_inf);
        const bool rej_f16_fin = !had_elem_ok(65504.0f, 65520.0, 0.0, kPqxMoeF16);
        const bool rej_f16_nfin = !had_elem_ok(-65504.0f, -65520.0, 0.0, kPqxMoeF16);
        const bool rej_bf16_fin = !had_elem_ok(static_cast<float>(bf16_max), bf16_ovf, 0.0, kPqxMoeBF16);
        const bool rej_bf16_nfin = !had_elem_ok(static_cast<float>(-bf16_max), -bf16_ovf, 0.0, kPqxMoeBF16);
        r_had_ovf_fin_n += 4;
        r_had_ovf_fin += rej_f16_fin + rej_f16_nfin + rej_bf16_fin + rej_bf16_nfin;
        bad += (!rej_f16_fin) + (!rej_f16_nfin) + (!rej_bf16_fin) + (!rej_bf16_nfin);
    }
    if (g_ftz && had_bitdiff == 0) { std::printf("BAD ftz arm exercised zero had128 bit diffs\n"); ++bad; }
    std::printf("swiglu grid cases=%d (rows 0..33, I 1..384, separate/concat/interleave, f32/f16/bf16 in, f16/bf16 out, "
                "pre-weight none/f32/f16/bf16, limit 0/7/10, had off/on + subnorm_had128) ftz had128 bit diffs vs IEEE=%ld\n",
                static_cast<int>(cases), had_bitdiff);
    red("B had128 unexpected NaN rejected", r_had_nan, r_had_nan_n);
    red("B had128 unexpected Inf rejected", r_had_inf, r_had_inf_n);
    red("B had128 finite rejected at exact RNE overflow tie", r_had_ovf_fin, r_had_ovf_fin_n);
    if (g_ftz) red("B had128 subnorm*128 exceeds old fixed 2^-118 floor", r_subnorm_old, r_subnorm_old_n);
    section("3_kernel_B_grid", checks, bad);
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. Kernel C: exact against an oracle of the original helpers in slot order, and bounded against fp64
struct ReduceCase
{
    int64_t bsz; int32_t H, topk, eo_dtype, rw_dtype, pre, shared_dtype, scale_mode, map_mode;
    int64_t eo_stride, shared_stride, out_stride, eo_rows;
    std::vector<float> eo32; std::vector<uint16_t> eo16; std::vector<int64_t> sel, map; std::vector<float> rw32;
    std::vector<uint16_t> rw16; std::vector<float> scale; std::vector<float> sh32; std::vector<uint16_t> sh16;
};

static PqxMoeReduceParams reduce_params(ReduceCase& c, std::vector<uint16_t>& out, const int64_t* sel)
{
    PqxMoeReduceParams p{};
    p.eo = c.eo_dtype == kPqxMoeF32 ? static_cast<const void*>(c.eo32.data()) : static_cast<const void*>(c.eo16.data());
    p.eo_dtype = c.eo_dtype; p.eo_stride = c.eo_stride; p.eo_rows = c.eo_rows; p.eo_cols = c.H;
    p.slot_map = c.map_mode ? c.map.data() : nullptr;
    p.sel = sel;
    p.rw = c.pre && c.bsz % 2 ? nullptr : c.rw_dtype == kPqxMoeF32 ? static_cast<const void*>(c.rw32.data()) : static_cast<const void*>(c.rw16.data());
    p.rw_dtype = c.rw_dtype; p.pre_weighted = c.pre;
    p.scale = c.scale_mode ? c.scale.data() : nullptr;
    p.shared = c.shared_dtype < 0 ? nullptr : c.shared_dtype == kPqxMoeF32 ? static_cast<const void*>(c.sh32.data()) : static_cast<const void*>(c.sh16.data());
    p.shared_dtype = c.shared_dtype; p.shared_stride = c.shared_stride;
    p.out = out.data(); p.out_stride = c.out_stride;
    p.bsz = c.bsz; p.H = c.H; p.topk = c.topk;
    if (c.bsz == 0) { p.eo = nullptr; p.sel = nullptr; p.rw = nullptr; p.scale = nullptr; p.shared = nullptr; p.out = nullptr; p.slot_map = nullptr; }
    return p;
}

// The oracle: original pqx_bf16_math.cuh helpers in IEEE mode, slot order 0 .. topk - 1
static uint16_t reduce_oracle(const ReduceCase& c, int64_t row, int32_t col, bool use_scale, bool use_shared, double* ref64, double* bound)
{
    float acc = 0.0f;
    double r64 = 0.0, mag = 0.0;
    bool poison = false;
    int n = 0;
    for (int k = 0; k < c.topk; ++k)
    {
        const int64_t s = row * c.topk + k;
        const float w = c.pre ? 1.0f : c.rw_dtype == kPqxMoeF32 ? c.rw32[s] : pqx_f16_to_f32(c.rw16[s]);
        if (c.sel[s] < 0 || (!c.pre && w == 0.0f))
            continue;
        const int64_t m = c.map_mode ? c.map[s] : s;
        if (m < 0 || m >= c.eo_rows) { poison = true; continue; }
        const float y = c.eo_dtype == kPqxMoeF32 ? c.eo32[m * c.eo_stride + col] : pqx_f16_to_f32(c.eo16[m * c.eo_stride + col]);
        acc = pqx_bf16_fadd(acc, c.pre ? y : pqx_bf16_fmul(w, y));
        r64 += static_cast<double>(w) * y; mag += std::fabs(static_cast<double>(w) * y); ++n;
    }
    const bool scaled = use_scale && c.scale_mode;
    const float f = scaled ? c.scale[2 * row] : 1.0f, s2 = scaled ? c.scale[2 * row + 1] : 1.0f;
    const bool sh = use_shared && c.shared_dtype >= 0;
    const float shv = !sh ? 0.0f : c.shared_dtype == kPqxMoeF32 ? c.sh32[row * c.shared_stride + col] : pqx_bf16_to_f32(c.sh16[row * c.shared_stride + col]);
    // the routed bound uses the unscaled sum magnitude times first * second once
    const double fs = static_cast<double>(f) * s2;
    const double lim = 3.3895313892515355e38;
    r64 = r64 * fs;
    r64 = r64 > lim ? lim : r64 < -lim ? -lim : r64;
    *ref64 = poison ? NAN : r64 + shv;
    *bound = gam(n + 3) * mag * fs + gam(1) * (std::fabs(r64) + std::fabs(static_cast<double>(shv))) + std::ldexp(1.0, -147);
    if (poison) return 0x7FC0u;
    if (!sh) return pqx_bf16_unscale_one(acc, scaled, f, s2, false, 0);
    const float v = scaled ? pqx_fclamp_nan(pqx_bf16_fmul(pqx_bf16_fmul(acc, f), s2), ff(0xFF7F0000u), ff(0x7F7F0000u)) : acc;
    return pqx_f32_to_bf16(pqx_bf16_fadd(v, shv));
}

static void test_reduce(std::mt19937_64& rng)
{
    long checks = 0, bad = 0, cases = 0;
    long r_ulp = 0, r_ulp_n = 0, r_unscale = 0, r_unscale_n = 0, r_shared = 0, r_shared_n = 0, r_sel = 0, r_sel_n = 0, r_ulp64 = 0;
    const int64_t bszs[] = { 0, 1, 2, 5, 8, 32 };
    const int32_t topks[] = { 1, 2, 3, 8, 16, 32 };
    const int32_t Hs[] = { 1, 7, 256, 300 };
    for (int ci = 0; ci < 300; ++ci)
    {
        ReduceCase c{};
        c.bsz = bszs[ci % 6]; c.topk = topks[(ci / 6) % 6]; c.H = Hs[(ci / 2) % 4];
        c.eo_dtype = (ci & 1) ? kPqxMoeF16 : kPqxMoeF32; c.rw_dtype = (ci & 4) ? kPqxMoeF32 : kPqxMoeF16;
        c.pre = (ci / 3) % 2; c.shared_dtype = ci % 5 == 0 ? -1 : (ci % 5) % 2 ? kPqxMoeBF16 : kPqxMoeF32;
        c.scale_mode = (ci / 5) % 4;   // 0 none, 1 s = 1, 2 s > 1, 3 with NaN rows
        c.map_mode = (ci / 7) % 3;     // 0 none, 1 permutation, 2 permutation with out-of-range entries
        if (ci == 299) { c.map_mode = 0; c.scale_mode = 2; c.shared_dtype = kPqxMoeBF16; c.bsz = 8; c.topk = 8; }
        c.eo_stride = c.H + ((ci & 8) ? 5 : 0); c.shared_stride = c.H + ((ci & 16) ? 3 : 0); c.out_stride = c.H + ((ci & 32) ? 2 : 0);
        const int64_t slots = c.bsz * c.topk;
        c.eo_rows = slots + (c.map_mode ? 3 : 0);
        const int64_t neo = c.eo_rows ? (c.eo_rows - 1) * c.eo_stride + c.H : 0;
        c.eo32.resize(static_cast<size_t>(neo)); c.eo16.resize(static_cast<size_t>(neo));
        for (int64_t i = 0; i < neo; ++i)
        {
            const float v = std::ldexp(static_cast<float>(static_cast<int64_t>(rng() % 20001) - 10000), -static_cast<int>(rng() % 14));
            c.eo16[i] = pqx_f32_to_f16(v); c.eo32[i] = rng() % 3 ? v : pqx_f16_to_f32(c.eo16[i]);
        }
        c.sel.resize(static_cast<size_t>(slots)); c.map.resize(static_cast<size_t>(slots));
        c.rw32.resize(static_cast<size_t>(slots)); c.rw16.resize(static_cast<size_t>(slots));
        for (int64_t s = 0; s < slots; ++s)
        {
            c.sel[s] = rng() % 6 == 0 ? -1 : static_cast<int64_t>(rng() % 16);
            const float w = rng() % 7 == 0 ? (rng() & 1 ? 0.0f : -0.0f) : std::ldexp(static_cast<float>(rng() % 1024), -10);
            c.rw16[s] = pqx_f32_to_f16(w); c.rw32[s] = w;
            c.map[s] = (s * 7 + 3) % c.eo_rows;
        }
        if (c.map_mode == 2 && slots) c.map[static_cast<size_t>(rng() % slots)] = rng() & 1 ? -3 : c.eo_rows + 1;
        if (c.bsz > 1) for (int k = 0; k < c.topk; ++k) c.sel[static_cast<size_t>(c.topk + k)] = -1;   // row 1: all inactive
        c.scale.resize(static_cast<size_t>(2 * c.bsz));
        for (int64_t r = 0; r < c.bsz; ++r)
        {
            c.scale[2 * r] = c.scale_mode == 1 ? 1.0f : 1.0f + static_cast<float>(rng() % 64) / 8.0f;
            c.scale[2 * r + 1] = c.scale_mode == 1 ? 1.0f : std::ldexp(1.0f + static_cast<float>(rng() % 16), static_cast<int>(rng() % 3));
            if (c.scale_mode == 3 && r % 3 == 2) c.scale[2 * r + 1] = ff(0x7FC00000u);
        }
        const int64_t nsh = c.bsz ? (c.bsz - 1) * c.shared_stride + c.H : 0;
        c.sh32.resize(static_cast<size_t>(nsh)); c.sh16.resize(static_cast<size_t>(nsh));
        for (int64_t i = 0; i < nsh; ++i)
        {
            const float v = std::ldexp(static_cast<float>(static_cast<int64_t>(rng() % 2001) - 1000), -static_cast<int>(rng() % 12));
            c.sh16[i] = pqx_f32_to_bf16(v); c.sh32[i] = rng() % 2 ? v : pqx_bf16_to_f32(c.sh16[i]);
        }
        const int64_t nout = c.bsz ? (c.bsz - 1) * c.out_stride + c.H : 0;
        std::vector<uint16_t> out(static_cast<size_t>(nout), 0xA5A5u);
        PqxMoeReduceParams p = reduce_params(c, out, c.sel.data());
        dev_mode();
        const char* why = pqx_moe_weighted_reduce_bf16_host(p);
        ieee_mode();
        ++cases;
        if (why) { std::printf("BAD reduce case %d refused: %s\n", ci, why); ++bad; continue; }
        for (int64_t r = 0; r < c.bsz; ++r)
        {
            for (int64_t col = c.H; col < (r + 1 < c.bsz ? c.out_stride : c.H); ++col) { ++checks; bad += out[r * c.out_stride + col] != 0xA5A5u; }
            for (int32_t col = 0; col < c.H; ++col)
            {
                double ref, bound;
                const uint16_t want = reduce_oracle(c, r, col, true, true, &ref, &bound);
                const uint16_t got = out[r * c.out_stride + col];
                checks += 2;
                bad += got != want;
                const float gf = pqx_bf16_to_f32(got);
                if (std::isnan(ref) || std::isnan(gf)) bad += !(std::isnan(ref) && std::isnan(gf));
                else
                {
                    const double tol = bound + half_ulp(std::fabs(ref) + bound, kPqxMoeBF16);
                    bad += std::fabs(static_cast<double>(gf) - ref) > tol;
                    // RED: the output moved by 2 bf16 ulps fails the exact check and the fp64 bound
                    if (!std::isinf(gf) && (got & 0x7FFFu) < 0x7F7Du && (got & 0x7FFFu) > 0x0080u)
                    {
                        const uint16_t moved = static_cast<uint16_t>(got + 2u);
                        ++r_ulp_n; r_ulp += moved != want;
                        r_ulp64 += std::fabs(static_cast<double>(pqx_bf16_to_f32(moved)) - ref) > tol;
                    }
                }
                if (r == 1 && c.bsz > 1)   // all inactive: exactly bf16(0 + shared), or (s * 0) without shared
                {
                    const float shv = c.shared_dtype < 0 ? 0.0f : c.shared_dtype == kPqxMoeF32 ? c.sh32[c.shared_stride + col] : pqx_bf16_to_f32(c.sh16[c.shared_stride + col]);
                    const bool nans = c.scale_mode == 3 && false;
                    (void) nans;
                    const float base = c.scale_mode ? pqx_fclamp_nan(pqx_bf16_fmul(pqx_bf16_fmul(0.0f, c.scale[2]), c.scale[3]), ff(0xFF7F0000u), ff(0x7F7F0000u)) : 0.0f;
                    ++checks; bad += got != pqx_f32_to_bf16(c.shared_dtype < 0 ? base : pqx_bf16_fadd(base, shv));
                }
            }
        }
        // RED controls on the same case, run through the kernel emulation with one contract broken
        if (c.bsz > 0)
        {
            std::vector<uint16_t> o2(out.size(), 0xA5A5u);
            if (c.scale_mode == 2)
            {
                PqxMoeReduceParams q = reduce_params(c, o2, c.sel.data()); q.scale = nullptr;
                dev_mode(); pqx_moe_weighted_reduce_bf16_host(q); ieee_mode();
                for (int64_t r = 0; r < c.bsz; ++r) for (int32_t col = 0; col < c.H; ++col)
                { double a, b; ++r_unscale_n; r_unscale += o2[r * c.out_stride + col] != reduce_oracle(c, r, col, true, true, &a, &b); }
            }
            if (c.shared_dtype >= 0)
            {
                PqxMoeReduceParams q = reduce_params(c, o2, c.sel.data()); q.shared = nullptr;
                dev_mode(); pqx_moe_weighted_reduce_bf16_host(q); ieee_mode();
                for (int64_t r = 0; r < c.bsz; ++r) for (int32_t col = 0; col < c.H; ++col)
                { double a, b; ++r_shared_n; r_shared += o2[r * c.out_stride + col] != reduce_oracle(c, r, col, true, true, &a, &b); }
            }
            std::vector<int64_t> sel_all(c.sel);
            for (auto& s : sel_all) s = s < 0 ? 0 : s;
            PqxMoeReduceParams q = reduce_params(c, o2, sel_all.data());
            dev_mode(); pqx_moe_weighted_reduce_bf16_host(q); ieee_mode();
            for (int64_t r = 0; r < c.bsz; ++r) for (int32_t col = 0; col < c.H; ++col)
            { double a, b; ++r_sel_n; r_sel += o2[r * c.out_stride + col] != reduce_oracle(c, r, col, true, true, &a, &b); }
        }
    }
    std::printf("reduce cases=%ld (bsz 0..32, topk 1..32, f32/f16 expert_out, f16/f32 rw, pre-weighted 0/1, slot_map none/"
                "perm/out-of-range, scale none/1/>1/NaN, shared none/bf16/f32)\n", cases);
    red("C output moved by 2 bf16 ulps (exact check)", r_ulp, r_ulp_n);
    red("C output moved by 2 bf16 ulps (fp64 bound)", r_ulp64, r_ulp_n);
    red("C unscale skipped", r_unscale, r_unscale_n);
    red("C shared_out skipped", r_shared, r_shared_n);
    red("C sel = -1 slots not skipped", r_sel, r_sel_n);
    section("4_kernel_C_reduce", checks, bad);
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Guards: every refusal by its message, on descriptors of fake aligned addresses (never dereferenced)
static const void* fake(uintptr_t a) { return reinterpret_cast<const void*>(a); }
template <class P, class F> static void expect(long& checks, long& bad, const P& base, const char* (*check)(const P&), F mutate, const char* want)
{
    P p = base;
    mutate(p);
    const char* got = check(p);
    ++checks;
    const bool ok = want == nullptr ? got == nullptr : (got != nullptr && std::string(got) == want);
    if (!ok) { std::printf("BAD guard want=[%s] got=[%s]\n", want ? want : "ok", got ? got : "ok"); ++bad; }
}

static void test_guards()
{
    long checks = 0, bad = 0;
    PqxMoePrepParams a{};
    a.x = fake(0x100000); a.x_dtype = kPqxMoeBF16; a.x_stride = 4096;
    a.ids = fake(0x900000); a.ids_dtype = kPqxMoeI64; a.ids_stride = 8;
    a.w = fake(0xA00000); a.w_dtype = kPqxMoeF32; a.w_stride = 8;
    a.g2l = static_cast<const int64_t*>(fake(0xB00000)); a.global_E = 256; a.local_E = 64;
    a.x16 = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x1000000))); a.sel = const_cast<int64_t*>(static_cast<const int64_t*>(fake(0x2000000)));
    a.rw = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x3000000)));
    a.bsz = 32; a.H = 4000; a.Hi = 4096; a.topk = 8;
    using PA = PqxMoePrepParams;
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA&) {}, nullptr);
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.bsz = 0; p.x = nullptr; p.ids = nullptr; p.w = nullptr; p.x16 = nullptr; p.sel = nullptr; p.rw = nullptr; }, nullptr);
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.bsz = -1; }, "bsz must be in [0, 2^24 - 1]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.bsz = 1 << 24; }, "bsz must be in [0, 2^24 - 1]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.H = 0; }, "H must be in [1, 2^20]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.H = (1 << 20) + 1; }, "H must be in [1, 2^20]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.Hi = 4000; }, "Hi must be a multiple of 128 in [H, 2^20]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.Hi = 3968; }, "Hi must be a multiple of 128 in [H, 2^20]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.topk = 0; }, "topk must be in [1, 32]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.topk = 33; }, "topk must be in [1, 32]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.global_E = 0; }, "global_E must be in [1, 2^24 - 1]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.local_E = 257; }, "local_E must be in [1, global_E]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.x_dtype = kPqxMoeF32; }, "x_dtype must be bf16 or f16");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.ids_dtype = kPqxMoeF32; }, "ids_dtype must be i32 or i64");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.w_dtype = kPqxMoeI32; }, "w_dtype must be f32, bf16 or f16");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.x_stride = 3999; }, "x_stride must be in [H, 2^31]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.ids_stride = 7; }, "ids_stride must be in [topk, 2^31]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.w_stride = (INT64_C(1) << 31) + 1; }, "w_stride must be in [topk, 2^31]");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.x16 = nullptr; }, "x16 is null");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.x16 += 4; }, "x16 must be 16 B aligned");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.sel = reinterpret_cast<int64_t*>(reinterpret_cast<uintptr_t>(p.sel) + 4); }, "sel must be 8 B aligned");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.x = fake(0x100001); }, "x must be 2 B aligned");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.ids = fake(0x900004); }, "ids must be aligned to its dtype");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.g2l = nullptr; }, "g2l is null");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.x16 = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x100000 + 4096 * 2 * 31))); }, "x16 overlaps another operand");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.rw = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x2000000 + 16))); }, "sel overlaps another operand");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.sel = const_cast<int64_t*>(static_cast<const int64_t*>(fake(0xB00000 + 8))); }, "sel overlaps another operand");
    expect(checks, bad, a, pqx_moe_bf16_prep_check, [](PA& p) { p.rw = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(UINTPTR_MAX - 63))); }, "rw overlaps another operand");

    PqxMoeSwigluParams b{};
    b.in_dtype = kPqxMoeBF16; b.I = 1536; b.I_pad = 1536; b.rows = 256; b.limit = 10.0f;
    const char* b_set = pqx_moe_swiglu_set_input(b, kPqxMoeConcat, fake(0x10000000), nullptr, 3072);
    ++checks; bad += b_set != nullptr;
    b.out = const_cast<void*>(fake(0x20000000)); b.out_dtype = kPqxMoeF16; b.out_stride = 1536;
    using PB = PqxMoeSwigluParams;
    auto expect_set = [&](int32_t layout, const void* base, const void* up, int64_t stride, const char* want) {
        PB p = b;
        const char* got = pqx_moe_swiglu_set_input(p, layout, base, up, stride);
        ++checks;
        const bool ok = want == nullptr ? got == nullptr : (got != nullptr && std::string(got) == want);
        if (!ok) { std::printf("BAD set_input want=[%s] got=[%s]\n", want ? want : "ok", got ? got : "ok"); ++bad; }
    };
    expect_set(99, fake(0x10000000), nullptr, 3072, "layout must be separate, concat or interleave");
    expect_set(kPqxMoeConcat, fake(0x10000000), nullptr, 1536, "stride must cover layout width and be at most 2^31");
    expect_set(kPqxMoeInterleave, fake(0x10000000), nullptr, 3071, "stride must cover layout width and be at most 2^31");
    expect_set(kPqxMoeConcat, fake(0x10000000), fake(0x11000000), 3072, "up must be null for packed layout");
    expect_set(kPqxMoeConcat, nullptr, nullptr, 3072, nullptr);
    expect_set(kPqxMoeInterleave, nullptr, nullptr, 3072, nullptr);
    expect_set(kPqxMoeConcat, fake(UINTPTR_MAX - 15), nullptr, 3072, "up address overflows pointer range");
    {
        PB pe = b;
        pe.rows = 0; pe.out = nullptr;
        const char* se = pqx_moe_swiglu_set_input(pe, kPqxMoeConcat, nullptr, nullptr, 3072);
        ++checks; bad += se != nullptr || pe.gate != nullptr || pe.up != nullptr || pqx_moe_swiglu_clamp_check(pe) != nullptr;
        pe.rows = 1; pe.out = const_cast<void*>(fake(0x20000000));
        const char* ge = pqx_moe_swiglu_clamp_check(pe);
        ++checks; bad += !(ge != nullptr && std::string(ge) == "gate is null");
    }
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB&) {}, nullptr);
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.limit = 0.0f; }, nullptr);
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.limit = -0.0f; }, nullptr);
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.rows = 0; p.gate = p.up = nullptr; p.out = nullptr; }, nullptr);
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.limit = -1.0f; }, "limit must be finite and >= 0");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.limit = ff(0x7FC00000u); }, "limit must be finite and >= 0");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.limit = ff(0x7F800000u); }, "limit must be finite and >= 0");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.limit = ff(0xFF800000u); }, "limit must be finite and >= 0");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.rows = -2; }, "rows must be in [0, 2^24 - 1]");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.rows = 1 << 24; }, "rows must be in [0, 2^24 - 1]");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.I = 0; }, "I must be in [1, 2^20]");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.I_pad = 1500; }, "I_pad must be a multiple of 128 in [I, 2^20]");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.I_pad = 1408; }, "I_pad must be a multiple of 128 in [I, 2^20]");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.in_dtype = kPqxMoeI32; }, "in_dtype must be f32, f16 or bf16");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.layout = 99; }, "layout must be separate, concat or interleave");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.out_dtype = kPqxMoeF32; }, "out_dtype must be f16 or bf16");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.slot_w = fake(0x30000000); p.w_dtype = kPqxMoeI64; }, "w_dtype must be f32, f16 or bf16");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.es = 2; }, "es must match layout");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.g_stride = 1536; }, "g_stride must cover layout width and be at most 2^31");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.u_stride = 3071; }, "u_stride must cover layout width and be at most 2^31");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.u_stride = 3074; }, "packed layout requires g_stride == u_stride");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.up = fake(0x10000000 + 2); }, "up pointer does not match packed layout");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { pqx_moe_swiglu_set_input(p, kPqxMoeInterleave, fake(0x10000000), nullptr, 3072); p.g_stride = 3071; p.u_stride = 3071; }, "g_stride must cover layout width and be at most 2^31");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { pqx_moe_swiglu_set_input(p, kPqxMoeSeparate, fake(0x10000000), fake(0x11000000), 1536); p.g_stride = 1535; }, "g_stride must cover layout width and be at most 2^31");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.out_stride = 1538; }, "out_stride must be a multiple of 4 in [I_pad, 2^31]");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.sel = static_cast<const int64_t*>(fake(0x40000000)); }, "sel is given without down_suh");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.down_suh = static_cast<const uint16_t*>(fake(0x50000000)); p.local_E = 64; }, "sel is null");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.rows = 0; p.gate = p.up = nullptr; p.out = nullptr; p.down_suh = static_cast<const uint16_t*>(fake(0x50000000)); p.local_E = 64; }, nullptr);
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.sel = static_cast<const int64_t*>(fake(0x40000000)); p.down_suh = static_cast<const uint16_t*>(fake(0x50000000)); }, "local_E must be in [1, 2^24 - 1] with down_suh");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.sel = static_cast<const int64_t*>(fake(0x40000000)); p.down_suh = static_cast<const uint16_t*>(fake(0x50000004)); p.local_E = 64; }, "down_suh must be 8 B aligned");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.out = const_cast<void*>(fake(0x20000004)); }, "out must be 8 B aligned");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.gate = fake(0x10000001); }, "gate must be aligned to its dtype");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.out = const_cast<void*>(fake(0x10000000 + 3072 * 2 * 255)); }, "out overlaps another operand");
    expect(checks, bad, b, pqx_moe_swiglu_clamp_check, [](PB& p) { p.slot_w = fake(0x20000000 + 512); p.w_dtype = kPqxMoeF32; }, "out overlaps another operand");

    PqxMoeReduceParams c{};
    c.eo = fake(0x10000000); c.eo_dtype = kPqxMoeF32; c.eo_stride = 4096; c.eo_rows = 256; c.eo_cols = 4000;
    c.sel = static_cast<const int64_t*>(fake(0x20000000)); c.rw = fake(0x21000000); c.rw_dtype = kPqxMoeF16;
    c.out = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x30000000))); c.out_stride = 4000;
    c.bsz = 32; c.H = 4000; c.topk = 8;
    using PC = PqxMoeReduceParams;
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC&) {}, nullptr);
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.bsz = 0; p.eo = nullptr; p.sel = nullptr; p.rw = nullptr; p.out = nullptr; }, nullptr);
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.bsz = 1 << 24; }, "bsz must be in [0, 2^24 - 1]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.H = -4; }, "H must be in [1, 2^20]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.topk = 33; }, "topk must be in [1, 32]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo_dtype = kPqxMoeBF16; }, "eo_dtype must be f32 or f16");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo_rows = 255; }, "eo_rows must be at least bsz * topk without slot_map");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo_rows = -1; }, "eo_rows must be in [0, (2^24 - 1) * 32]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo_stride = 3999; }, "eo_stride must be in [H, 2^31]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo_cols = 3999; }, "eo_cols must be in [H, eo_stride]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo_cols = 4097; }, "eo_cols must be in [H, eo_stride]");
    // Trailing-column overlap rejection: FP16 eo (1, 2) with H=1, out aliases eo[:, 1:]
    {
        PC pt{};
        pt.eo = fake(0x50000000); pt.eo_dtype = kPqxMoeF16; pt.eo_stride = 2; pt.eo_rows = 1; pt.eo_cols = 2;
        pt.sel = static_cast<const int64_t*>(fake(0x51000000)); pt.pre_weighted = 1;
        pt.out = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x50000002))); pt.out_stride = 1;
        pt.bsz = 1; pt.H = 1; pt.topk = 1;
        expect(checks, bad, pt, pqx_moe_weighted_reduce_bf16_check, [](PC&) {}, "out overlaps another operand");
    }
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.pre_weighted = 2; }, "pre_weighted must be 0 or 1");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.rw = nullptr; }, "rw is required unless pre_weighted");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.rw = nullptr; p.pre_weighted = 1; }, nullptr);
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.rw_dtype = kPqxMoeBF16; }, "rw_dtype must be f16 or f32");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.shared = fake(0x40000000); p.shared_dtype = kPqxMoeF16; p.shared_stride = 4000; }, "shared_dtype must be bf16 or f32");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.shared = fake(0x40000000); p.shared_dtype = kPqxMoeBF16; p.shared_stride = 10; }, "shared_stride must be in [H, 2^31]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.out_stride = 3999; }, "out_stride must be in [H, 2^31]");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.out = const_cast<uint16_t*>(static_cast<const uint16_t*>(fake(0x30000001))); }, "out must be 2 B aligned");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.scale = static_cast<const float*>(fake(0x30000000 + 100)); }, "out overlaps another operand");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.slot_map = static_cast<const int64_t*>(fake(0x20000004)); }, "slot_map must be 8 B aligned");
    expect(checks, bad, c, pqx_moe_weighted_reduce_bf16_check, [](PC& p) { p.eo = fake(0x30000000 - 4096 * 4 * 255); }, "out overlaps another operand");
    section("5_guards_by_name", checks, bad);
}

// 6. The host policy of the entrypoints: the capture refusal of an omitted output, and the default I_pad / Hi
static void test_policy()
{
    long checks = 0, bad = 0;
    const char* msg = "give out under graph capture";
    ++checks; bad += pqx_moe_capture_check(true, true, msg) != nullptr;    // given: no allocation, capture or not
    ++checks; bad += pqx_moe_capture_check(true, false, msg) != nullptr;
    ++checks; bad += pqx_moe_capture_check(false, false, msg) != nullptr;  // omitted, not capturing: allocates
    ++checks; bad += pqx_moe_capture_check(false, true, msg) != msg;       // omitted while capturing: refused by name
    const int64_t want[][2] = { { 1, 128 }, { 127, 128 }, { 128, 128 }, { 129, 256 }, { 512, 512 }, { 1536, 1536 }, { 2304, 2304 },
                                { 2048, 2048 }, { 4096, 4096 }, { 5120, 5120 }, { 1 << 20, 1 << 20 }, { (1 << 20) + 1, -1 },
                                { 0, -1 }, { -128, -1 }, { INT64_MAX, -1 } };
    for (const auto& w : want) { ++checks; bad += pqx_moe_pad128(w[0]) != w[1]; }
    section("6_entrypoint_policy", checks, bad);
}

static int run_arm(bool ftz)
{
    g_ftz = ftz;
    g_bad = 0;
    const char* arm = ftz ? "ftz" : "ieee";
    { volatile float tiny = 1e-40f, two = 2.0f; dev_mode(); const float r = tiny * two; ieee_mode();
      std::printf("arm=%s device-mode probe 1e-40 * 2 = %g (%s)\n", arm, static_cast<double>(r), r == 0.0f ? "flushed" : "kept");
      if ((r == 0.0f) != g_ftz) { std::printf("FAIL arm=%s: the denormal mode did not take effect\n", arm); return 1; } }
    std::mt19937_64 rng(0x5EEDF00Dull);
    try
    {
        test_prep(rng);
        test_swiglu_core(rng);
        test_swiglu_grid(rng);
        test_reduce(rng);
        test_guards();
        test_policy();
    }
    catch (const std::exception& e)
    {
        std::printf("FAIL arm=%s: exception %s\n", arm, e.what());
        return 1;
    }
    std::printf("MOE_SWIGLU_ARM arm=%s bad=%ld\n", arm, g_bad);
    return g_bad ? 1 : 0;
}

int main()
{
    g_csr = _mm_getcsr() & ~0x8040u;
    ieee_mode();
    const int bad = run_arm(false) + run_arm(true);
    std::printf("MOE_SWIGLU arms=2 fail=%d\n", bad);
    return bad ? 1 : 0;
}
