#pragma once

// SPDX-License-Identifier: MIT
// Torch-free IEEE-754 scalar math helpers used by the URTQ and MoE kernels: denormal-mode-independent FP32 arithmetic,
// BF16/FP16 round-to-nearest-even conversions, bounded scalar exp/SiLU/SwiGLU, and per-row scaling primitives.
// Device code, and host code with -DPQX_BF16_HOST_TEST -DPQX_COMPAT_HOST_TEST (tools/test_csrc_guards.py); a host-only
// translation unit that includes it gets nothing.

#include <cstdint>

// ---- bf16 fused math: device code, and host code in the test
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__) || defined(PQX_BF16_HOST_TEST)
#if defined(PQX_BF16_HOST_TEST) && !defined(PQX_COMPAT_HOST_TEST)
    #error "PQX_BF16_HOST_TEST needs PQX_COMPAT_HOST_TEST (the host forms of csrc/pqx_compat.cuh)"
#endif
#include "pqx_compat.cuh"

#if defined(PQX_BF16_HOST_TEST)
    #define PQX_BF16_FN inline
    #define PQX_BF16_PTX 0
#else
    #define PQX_BF16_FN __device__ __forceinline__
    #define PQX_BF16_PTX PQX_NATIVE_PTX
#endif

// No fp32 or fp64 product below is fused into an add. CUDA: the _rn intrinsics, which nvcc never contracts and which
// stay correctly rounded under --use_fast_math. HIP and host: the operators, with contraction off (clang divides fp32
// correctly rounded by default for HIP; g++ contracts nothing in ISO C++ mode).
#if defined(__clang__) && defined(__HIP__)
#pragma clang fp contract(off)
#endif

constexpr int kPqxBf16Lanes = 16;      // lanes that sum one 128-column block of the auto bound
constexpr int kPqxBf16LaneCols = 8;    // columns that one lane sums

PQX_BF16_FN uint32_t pqx_bf16_fbits(float f)
{
#if PQX_BF16_PTX
    return __float_as_uint(f);
#else
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

PQX_BF16_FN float pqx_bf16_ffrom(uint32_t u)
{
#if PQX_BF16_PTX
    return __uint_as_float(u);
#else
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

PQX_BF16_FN uint64_t pqx_bf16_dbits(double d)
{
#if PQX_BF16_PTX
    return static_cast<uint64_t>(__double_as_longlong(d));
#else
    uint64_t u;
    __builtin_memcpy(&u, &d, sizeof(u));
    return u;
#endif
}

PQX_BF16_FN double pqx_bf16_dfrom(uint64_t u)
{
#if PQX_BF16_PTX
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d;
    __builtin_memcpy(&d, &u, sizeof(d));
    return d;
#endif
}

// The hardware operations, round to nearest even. The fp32 ones flush subnormals on a device that is built to.
PQX_BF16_FN float pqx_bf16_fmul_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

PQX_BF16_FN float pqx_bf16_fdiv_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

PQX_BF16_FN float pqx_bf16_fadd_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

PQX_BF16_FN double pqx_bf16_dmul_hw(double a, double b)
{
#if PQX_BF16_PTX
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

PQX_BF16_FN double pqx_bf16_ddiv_hw(double a, double b)
{
#if PQX_BF16_PTX
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

PQX_BF16_FN double pqx_bf16_dadd_hw(double a, double b)
{
#if PQX_BF16_PTX
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

PQX_BF16_FN double pqx_bf16_dsqrt_hw(double a)
{
#if PQX_BF16_PTX
    return __dsqrt_rn(a);
#else
    return __builtin_sqrt(a);
#endif
}

PQX_BF16_FN float pqx_bf16_d2f(double d)
{
#if defined(PQX_BF16_HOST_TEST)
    return pqx_d2f_rn_ref(d);
#else
    return pqx_d2f_rn(d);
#endif
}

PQX_BF16_FN bool pqx_bf16_fnan(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
PQX_BF16_FN bool pqx_bf16_finf(uint32_t u) { return (u & 0x7FFFFFFFu) == 0x7F800000u; }
PQX_BF16_FN bool pqx_bf16_fzero(uint32_t u) { return (u & 0x7FFFFFFFu) == 0u; }
// Zero, normal, Inf or NaN: an fp32 input that no flush of subnormals changes
PQX_BF16_FN bool pqx_bf16_flush_proof(uint32_t u) { return (u & 0x7F800000u) != 0u || (u & 0x007FFFFFu) == 0u; }
// Inf, NaN or |v| >= 2^-125: an fp32 result that no flush of subnormals made or changed
PQX_BF16_FN bool pqx_bf16_flush_clear(uint32_t u) { return (u & 0x7F800000u) >= 0x01000000u; }

// fp32 -> fp64, exact, with no fp32 operation: an fp32 subnormal m * 2^-149 is an fp64 normal
PQX_BF16_FN double pqx_bf16_f2d(float f)
{
    const uint32_t u = pqx_bf16_fbits(f), e = (u >> 23) & 0xFFu, m = u & 0x007FFFFFu;
    const uint64_t sign = static_cast<uint64_t>(u >> 31) << 63;
    if (e == 0u)
        return pqx_bf16_dfrom(sign | pqx_bf16_dbits(pqx_bf16_dmul_hw(static_cast<double>(m),
                                                                     pqx_bf16_dfrom(0x36A0000000000000ull))));   // 2^-149
    const uint64_t de = e == 0xFFu ? 0x7FFull : static_cast<uint64_t>(e) + 896u;   // Inf and NaN, or 1023 - 127 more
    return pqx_bf16_dfrom(sign | (de << 52) | (static_cast<uint64_t>(m) << 29));
}

// a * b, a / b and a + b in fp32 as IEEE-754 gives them, subnormals kept, on every denormal mode
PQX_BF16_FN float pqx_bf16_fmul(float a, float b)
{
    const float p = pqx_bf16_fmul_hw(a, b);
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_flush_proof(ua) && pqx_bf16_flush_proof(ub) &&
        (pqx_bf16_flush_clear(pqx_bf16_fbits(p)) || pqx_bf16_fzero(ua) || pqx_bf16_fzero(ub)))
        return p;
    return pqx_bf16_d2f(pqx_bf16_dmul_hw(pqx_bf16_f2d(a), pqx_bf16_f2d(b)));   // the product is exact in fp64
}

PQX_BF16_FN float pqx_bf16_fdiv(float a, float b)
{
    const float q = pqx_bf16_fdiv_hw(a, b);
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_flush_proof(ua) && pqx_bf16_flush_proof(ub) &&
        (pqx_bf16_flush_clear(pqx_bf16_fbits(q)) || pqx_bf16_fzero(ua) || pqx_bf16_finf(ub)))
        return q;
    return pqx_bf16_d2f(pqx_bf16_ddiv_hw(pqx_bf16_f2d(a), pqx_bf16_f2d(b)));
}

PQX_BF16_FN float pqx_bf16_fadd(float a, float b)
{
    const float s = pqx_bf16_fadd_hw(a, b);
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_flush_proof(ua) && pqx_bf16_flush_proof(ub) &&
        (pqx_bf16_flush_clear(pqx_bf16_fbits(s)) || (pqx_bf16_fzero(ua) && pqx_bf16_fzero(ub)) || (ua ^ ub) == 0x80000000u))
        return s;
    return pqx_bf16_d2f(pqx_bf16_dadd_hw(pqx_bf16_f2d(a), pqx_bf16_f2d(b)));
}

// a < b for fp32 bit patterns that are not NaN, with -0 == +0
PQX_BF16_FN bool pqx_bf16_flt(uint32_t a, uint32_t b)
{
    const int32_t ka = (a >> 31) ? -static_cast<int32_t>(a & 0x7FFFFFFFu) : static_cast<int32_t>(a);
    const int32_t kb = (b >> 31) ? -static_cast<int32_t>(b & 0x7FFFFFFFu) : static_cast<int32_t>(b);
    return ka < kb;
}

// The larger of a and b, or the NaN of either (torch.maximum)
PQX_BF16_FN float pqx_fmax_nan(float a, float b)
{
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_fnan(ua))
        return a;
    if (pqx_bf16_fnan(ub))
        return b;
    return pqx_bf16_flt(ua, ub) ? b : a;
}

// clamp(v, lo, hi) that keeps a NaN v (torch.clamp); lo <= hi, neither NaN
PQX_BF16_FN float pqx_fclamp_nan(float v, float lo, float hi)
{
    const uint32_t u = pqx_bf16_fbits(v);
    if (pqx_bf16_fnan(u))
        return v;
    if (pqx_bf16_flt(u, pqx_bf16_fbits(lo)))
        return lo;
    return pqx_bf16_flt(pqx_bf16_fbits(hi), u) ? hi : v;
}

PQX_BF16_FN double pqx_bf16_dclamp_min_nan(double v, double lo)
{
    const bool nan = (pqx_bf16_dbits(v) & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
    return nan || !(v < lo) ? v : lo;
}

PQX_BF16_FN uint32_t pqx_bf16_umax(uint32_t a, uint32_t b) { return a < b ? b : a; }

PQX_BF16_FN float pqx_bf16_to_f32(uint16_t h) { return pqx_bf16_ffrom(static_cast<uint32_t>(h) << 16); }

// fp32 -> bf16, round to nearest even; a NaN gives 0x7FC0 (as c10::BFloat16)
PQX_BF16_FN uint16_t pqx_f32_to_bf16(float f)
{
    const uint32_t u = pqx_bf16_fbits(f);
    if (pqx_bf16_fnan(u))
        return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// fp32 -> fp16, round to nearest even, subnormals kept, overflow to Inf; a NaN gives sign | 0x7E00
PQX_BF16_FN uint16_t pqx_f32_to_f16(float f)
{
    const uint32_t u = pqx_bf16_fbits(f), a = u & 0x7FFFFFFFu, sign = (u >> 16) & 0x8000u;
    uint32_t h;
    if (a > 0x7F800000u)
        h = 0x7E00u;
    else if (a >= 0x477FF000u)                              // 65520 and up round to Inf
        h = 0x7C00u;
    else if (a >= 0x38800000u)                              // 2^-14 and up: an fp16 normal
    {
        const uint32_t r = a - 0x38000000u;                 // the exponent bias 127 made 15
        h = (r + 0x0FFFu + ((r >> 13) & 1u)) >> 13;
    }
    else if (a <= 0x33000000u)                              // 2^-25 and below round to 0 (2^-25 is a tie, 0 is even)
        h = 0u;
    else                                                    // an fp16 subnormal, in units of 2^-24
    {
        const uint32_t shift = 126u - (a >> 23), m = (a & 0x007FFFFFu) | 0x00800000u;   // shift 14 to 24
        const uint32_t q = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        h = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
    }
    return static_cast<uint16_t>(sign | h);
}

// fp16 -> fp32, exact
PQX_BF16_FN float pqx_f16_to_f32(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0x1Fu)
        return pqx_bf16_ffrom(sign | 0x7F800000u | (m << 13));
    if (e != 0u)
        return pqx_bf16_ffrom(sign | ((e + 112u) << 23) | (m << 13));
    if (m == 0u)
        return pqx_bf16_ffrom(sign);
    return pqx_bf16_ffrom(sign | (pqx_bf16_fbits(static_cast<float>(m)) - (24u << 23)));   // m * 2^-24, an fp32 normal
}

PQX_BF16_FN uint16_t pqx_bf16_to_f16_off(uint16_t x) { return pqx_f32_to_f16(pqx_bf16_to_f32(x)); }

PQX_BF16_FN uint16_t pqx_bf16_to_f16_clamp(uint16_t x)
{
    return pqx_f32_to_f16(pqx_fclamp_nan(pqx_bf16_to_f32(x), -65504.0f, 65504.0f));
}

// "auto", one row. Closed-form sufficient condition for s == 1.0 (first == 1.0f, second == 1.0f) under the "auto"
// contract (0 <= suh_abs[k] <= suh_max when suh_max >= 1 is finite):
//   peak * ratio <= max(peak, amax * suh_max * sqrt(128) * (1 + 30 * 2^-24)) / 49152.0
// With abs_bits_max < 0x7F80 (finite x), suh_max finite >= 1.0f, and amax * suh_max <= 4344.0f (0x4587C000u < 49152 /
// sqrt(128) = 4344.464...), both peak <= 4344 < 49152 and peak * ratio < 0.9999 < 1.0, so s == 1.0 is bit-exact.
PQX_BF16_FN bool pqx_bf16_auto_is_unit_scale(uint32_t abs_bits_max, float suh_max)
{
    const uint32_t us = pqx_bf16_fbits(suh_max);
    if (abs_bits_max >= 0x7F80u)
        return false;
    if ((us & 0x80000000u) != 0u || us < 0x3F800000u || us >= 0x7F800000u)
        return false;
    const float amax = pqx_bf16_ffrom(abs_bits_max << 16);
    return pqx_bf16_fbits(pqx_bf16_fmul(amax, suh_max)) <= 0x4587C000u;
}

// "auto", one row. peak from the largest |x| bits (x & 0x7FFF, NaN above Inf): max(max_k |x[k]|, 1)
PQX_BF16_FN float pqx_bf16_peak(uint32_t abs_bits_max)
{
    return pqx_fclamp_nan(pqx_bf16_ffrom(abs_bits_max << 16), 1.0f, pqx_bf16_ffrom(0x7F800000u));
}

// The kPqxBf16LaneCols norms of columns k0, k0 + 1, ...: returns their sum in column order; folds their max into top
PQX_BF16_FN float pqx_bf16_lane_sum(const uint16_t* x, const float* suh_abs, int64_t k0, float peak, float suh_max,
                                    float& top)
{
    float sum = 0.0f;
    for (int i = 0; i < kPqxBf16LaneCols; ++i)
    {
        const float ax = pqx_bf16_ffrom(static_cast<uint32_t>(x[k0 + i] & 0x7FFFu) << 16);
        const float norm = pqx_bf16_fmul(pqx_bf16_fdiv(ax, peak), pqx_bf16_fdiv(suh_abs[k0 + i], suh_max));
        top = pqx_fmax_nan(top, norm);
        sum = i ? pqx_bf16_fadd(sum, norm) : norm;
    }
    return sum;
}

// The bound of one block from its kPqxBf16Lanes lane sums: (their sum in lane order) * 2^-7 * fp32(sqrt(128))
PQX_BF16_FN float pqx_bf16_block_bound(const float* lane_sums)
{
    float sum = lane_sums[0];
    for (int j = 1; j < kPqxBf16Lanes; ++j)
        sum = pqx_bf16_fadd(sum, lane_sums[j]);
    return pqx_bf16_fmul(pqx_bf16_fmul(sum, 0.0078125f), pqx_bf16_ffrom(0x413504F3u));
}

// first and second of one row from peak, suh_max and top = max(max_k norm_k, bound)
PQX_BF16_FN void pqx_bf16_row_scale(float peak, float suh_max, float top, float& first, float& second)
{
    const float t = pqx_fclamp_nan(pqx_bf16_fmul(suh_max, top), 1.0f, pqx_bf16_ffrom(0x7F800000u));
    const float ratio = pqx_bf16_fdiv(t, 49152.0f);
    const double s = pqx_bf16_dclamp_min_nan(pqx_bf16_dmul_hw(pqx_bf16_f2d(peak), pqx_bf16_f2d(ratio)), 1.0);
    first = pqx_bf16_d2f(pqx_bf16_dsqrt_hw(s));
    second = pqx_bf16_d2f(pqx_bf16_ddiv_hw(s, pqx_bf16_f2d(first)));
}

// fp16((x / first) / second): two divisions, as first * second can pass FLT_MAX
PQX_BF16_FN uint16_t pqx_bf16_rescale_one(uint16_t x, float first, float second)
{
    return pqx_f32_to_f16(pqx_bf16_fdiv(pqx_bf16_fdiv(pqx_bf16_to_f32(x), first), second));
}

// One output: bf16(clamp((y * first) * second, -BF16_MAX, BF16_MAX)) when scaled, else bf16(y); then the bias
PQX_BF16_FN uint16_t pqx_bf16_unscale_one(float y, bool scaled, float first, float second, bool biased, uint16_t bias)
{
    const float v = scaled ? pqx_fclamp_nan(pqx_bf16_fmul(pqx_bf16_fmul(y, first), second), pqx_bf16_ffrom(0xFF7F0000u),
                                            pqx_bf16_ffrom(0x7F7F0000u))
                           : y;
    const uint16_t out = pqx_f32_to_bf16(v);
    return biased ? pqx_f32_to_bf16(pqx_bf16_fadd(pqx_bf16_to_f32(out), pqx_bf16_to_f32(bias))) : out;
}

// ---- Scalar FP32 exp / SiLU / SwiGLU helpers (used by csrc/urtq/urtq_moe.cuh)
PQX_BF16_FN float pqx_moe_fsub_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fsub_rn(a, b);
#else
    return a - b;
#endif
}

// clamp(v, max=hi) that preserves a NaN v (unlike fminf, which returns hi for a NaN v)
PQX_BF16_FN float pqx_moe_fclamp_max_nan(float v, float hi)
{
    const uint32_t u = pqx_bf16_fbits(v);
    return !pqx_bf16_fnan(u) && pqx_bf16_flt(pqx_bf16_fbits(hi), u) ? hi : v;
}

// exp(t) for t >= -24 ln 2: Cody-Waite reduction t = n ln2 + r, |r| <= ln2 / 2, Taylor degree 7
// of exp(r) in Horner form, then the exact product by 2^n in two halves. Every operand and result is a normal number
// (t >= -16.64 gives exp(t) >= 2^-24), so a flushing build gives the IEEE bits.
constexpr uint32_t kPqxMoeExpMaxBits = 0x42B17217u;          // largest fp32 t whose exp(t) rounds below FLT_MAX: 88.72283
constexpr uint32_t kPqxMoeSigOneBits = 0x41851592u;          // first fp32 >= 24 ln 2 = 16.6355323: fp32(1 + exp(-g)) == 1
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
    float p = 1.98412701e-4f;                                     // 1 / 7!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.38888892e-3f); // 1 / 6!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 8.33333377e-3f); // 1 / 5!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 4.16666679e-2f); // 1 / 4!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.66666672e-1f); // 1 / 3!
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 0.5f);
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.0f);
    p = pqx_bf16_fadd_hw(pqx_bf16_fmul_hw(p, r), 1.0f);
    const int32_t n1 = n >> 1, n2 = n - n1;                       // n in [-24, 128]: both halves in [-12, 64]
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

// One element of SwiGLU: w * (silu(g') * u'), limit finite and >= 0 (0: no clamp), a NaN result made canonical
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

PQX_BF16_FN float pqx_moe_rn_bf16(float v) { return pqx_bf16_to_f32(pqx_f32_to_bf16(v)); }

// The gated SiLU that the down role of a routed slot of weight w reads. reference 0: act(g, u), and pqx_moe_term applies w after the
// down role. Else RN_BF16(w act(RN_BF16(g), RN_BF16(u)))
PQX_BF16_FN float pqx_moe_slot_act(int reference, float g, float u, float limit, float w)
{
    if (reference) { g = pqx_moe_rn_bf16(g); u = pqx_moe_rn_bf16(u); }
    const float v = pqx_moe_swiglu_one(g, u, limit, reference ? w : 1.0f);   // one call: a second one stops the unroll of the HIP callers
    return reference ? pqx_moe_rn_bf16(v) : v;
}

// The FP32 term that the down output y of a slot adds to its token. reference 0: w y; 1: RN_BF16(y), y is a complete expert output;
// 2: y, a part of an expert output that the caller still has to reduce over ranks
PQX_BF16_FN float pqx_moe_term(int reference, float w, float y)
{
    return reference == 0 ? pqx_bf16_fmul(w, y) : reference == 1 ? pqx_moe_rn_bf16(y) : y;
}
#endif
