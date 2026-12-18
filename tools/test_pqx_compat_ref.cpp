// Host test of the exact reference forms in csrc/pqx_compat.cuh (not part of the package).
// Build: g++ -O2 -std=c++17 -DPQX_COMPAT_HOST_TEST -I csrc tools/test_pqx_compat_ref.cpp (no -ffast-math:
// the oracle is the host's IEEE-754 double -> float conversion in round-to-nearest-even, subnormals kept).
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include "pqx_compat.cuh"

static uint64_t bad = 0, cases = 0;

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static uint64_t dbits(double d) { uint64_t u; std::memcpy(&u, &d, 8); return u; }
static double dfrom(uint64_t u) { double d; std::memcpy(&d, &u, 8); return d; }
static float ffrom(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static void d2f(double x)
{
    ++cases;
    const volatile double vx = x;
    const uint32_t want = fbits(static_cast<float>(vx)), got = fbits(pqx_d2f_rn_ref(x));
    if (want != got && ++bad <= 10)
        std::printf("d2f bad: x=%016llx want=%08x got=%08x\n", (unsigned long long) dbits(x), want, got);
}

int main()
{
    std::mt19937_64 rng(20261218);
    // Boundaries: zeros, infinities, NaNs, FP32 and FP64 extremes, and the halfway points around each.
    const double fixed[] = {
        0.0, -0.0, INFINITY, -INFINITY, std::numeric_limits<double>::quiet_NaN(), -std::numeric_limits<double>::quiet_NaN(),
        dfrom(0x7FF0000000000001ull), dfrom(0xFFF8000000000123ull), FLT_MIN, -FLT_MIN, FLT_MAX, -FLT_MAX,
        FLT_TRUE_MIN, -FLT_TRUE_MIN, FLT_TRUE_MIN / 2, FLT_TRUE_MIN * 1.5, FLT_TRUE_MIN * 2.5, DBL_MIN, -DBL_MIN,
        DBL_TRUE_MIN, DBL_MAX, -DBL_MAX, 1.0, -1.0, (double) FLT_MAX * (1 + 0x1p-24), (double) FLT_MAX * (1 + 0x1p-25),
        std::ldexp(1.0, 128), std::ldexp(1.0, -150), std::ldexp(1.0, -151), std::ldexp(1.0, -126) * (1 - 0x1p-25),
        (double) ffrom(0x806e8000u), std::nextafter((double) ffrom(0x806e8000u), 0.0), std::nextafter((double) ffrom(0x806e8000u), -1.0),
    };
    for (double x : fixed) d2f(x);
    // Every FP32 value's neighbourhood for a stride of bit patterns: exact, +-1 fp64 ulp, and the two halfway points.
    for (uint64_t u = 0; u < (1ull << 32); u += 4099)
    {
        const double f = ffrom(static_cast<uint32_t>(u));
        if (std::isnan(f)) continue;
        d2f(f); d2f(std::nextafter(f, INFINITY)); d2f(std::nextafter(f, -INFINITY));
        const double up = std::nextafter(ffrom(static_cast<uint32_t>(u)), INFINITY);
        if (std::isfinite(up)) d2f((f + up) / 2);
    }
    // Random bit patterns over the whole fp64 range, and over the exponents around the FP32 range.
    for (int i = 0; i < 1000000; ++i)
    {
        const uint64_t r = rng();
        d2f(dfrom(r));
        d2f(dfrom((r & 0x800FFFFFFFFFFFFFull) | ((uint64_t) (850 + (r >> 52) % 320) << 52)));
    }
    const uint64_t d2f_cases = cases, d2f_bad = bad;

    // Bit operations against independent closed forms.
    for (int i = 0; i < 1000000; ++i)
    {
        const uint32_t a = (uint32_t) rng(), b = (uint32_t) rng(), c = (uint32_t) rng(), n = (uint32_t) rng();
        uint64_t dot = c;
        for (int k = 0; k < 4; ++k) dot += (uint64_t) ((a >> (8 * k)) & 255u) * ((b >> (8 * k)) & 255u);
        const uint32_t s = n & 31;
        const uint32_t fs = s ? (a >> s) | (b << (32 - s)) : a;
        cases += 3;
        bad += pqx_dp4a_uu_ref(a, b, c) != (uint32_t) dot;
        bad += pqx_bytesum_add_ref(a, c) != pqx_dp4a_uu_ref(a, 0x01010101u, c);
        bad += pqx_fshr_ref(a, b, n) != fs;
    }
    // Accumulator wrap: c near 2^32 with the maximum product sum.
    cases += 2;
    bad += pqx_dp4a_uu_ref(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu) != (uint32_t) (0xFFFFFFFFull + 4ull * 255 * 255);
    bad += pqx_bytesum_add_ref(0xFFFFFFFFu, 0xFFFFFFFFu) != (uint32_t) (0xFFFFFFFFull + 4ull * 255);
    std::printf("d2f_cases=%llu d2f_bad=%llu bitop_cases=%llu bitop_bad=%llu\n", (unsigned long long) d2f_cases,
                (unsigned long long) d2f_bad, (unsigned long long) (cases - d2f_cases), (unsigned long long) (bad - d2f_bad));
    std::printf(bad ? "PQX_COMPAT_REF_FAIL\n" : "PQX_COMPAT_REF_PASS\n");
    return bad ? 1 : 0;
}
