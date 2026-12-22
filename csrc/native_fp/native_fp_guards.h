#pragma once

// SPDX-License-Identifier: MIT
// Host-testable format definitions, bit-exact IEEE-754 decoders/encoders, and workspace/dispatch
// invariants for pqx_ext._native_fp (nvfp4, mxfp4, fp8_e4m3 channel/128x128 block, mxfp8_e4m3).
// Zero CUDA/HIP/PyTorch header dependencies so host C++ unit tests compile cleanly with g++.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(__CUDACC__) || defined(__HIPCC__)
    #define NFP_HD __host__ __device__ __forceinline__
#else
    #define NFP_HD inline
#endif

static constexpr int kNfpAbiVersion = 1;

enum NativeFpFmt : int32_t {
    kNfpFmtNvfp4      = 1, // uint8 [N, K/2], scale float8_e4m3fn [N, K/16], global_scale fp32 [1] (divisor)
    kNfpFmtMxfp4      = 2, // uint8 [N, K/2], scale uint8 UE8M0 [N, K/32]
    kNfpFmtFp8Channel = 3, // float8_e4m3fn [N, K], scale fp32 [N, 1] or [N] (multiplier)
    kNfpFmtFp8Block   = 4, // float8_e4m3fn [N, K], scale_inv fp32 [ceil(N/128), ceil(K/128)] (multiplier)
    kNfpFmtMxfp8      = 5, // float8_e4m3fn [N, K], scale uint8 UE8M0 [N, K/32]
    kNfpFmtBf16       = 6, // bfloat16 [N, K] (MoE heterogeneous passthrough)
    kNfpFmtFp16       = 7, // float16  [N, K] (MoE heterogeneous passthrough)
};

enum NativeFpDtype : int32_t {
    kNfpDtypeFp16 = 0,
    kNfpDtypeBf16 = 1,
    kNfpDtypeFp32 = 2,
};

enum NativeFpAct : int32_t {
    kNfpActSilu      = 0, // silu(gate) * up (clamped if limit > 0)
    kNfpActGelu      = 1, // gelu_tanh(gate) * up
    kNfpActRelu2     = 2, // relu(x)^2 (no up/mul, out_dim == I)
    kNfpActSwigluOai = 3, // clamped silu(1.702 * gate) * (up + 1) (OAI / GPT-OSS style)
};

enum NativeFpBackend : int32_t {
    kNfpBackendAuto        = 0,
    kNfpBackendGemv        = 1,
    kNfpBackendDequantBlas = 2,
    kNfpBackendHwFp8       = 3,
    kNfpBackendHwFp4       = 4,
};

static constexpr size_t  kNfpWsAlign            = 256u;
static constexpr size_t  kNfpBlasWsBytes        = 32u << 20; // 32 MiB BLAS workspace
static constexpr size_t  kNfpDequantStripBudget = 32u << 20; // 32 MiB strip-mined FP16/BF16 (+ optional C32) budget
static constexpr size_t  kNfpC32StripBudget     = 32u << 20;
static constexpr int64_t kNfpGemvMaxM           = 8;
static constexpr int     kNfpMaxKsplit          = 16;
static constexpr int     kNfpHwFp8MinM          = 32;
static constexpr int     kNfpHwFp4MinM          = 64;
static constexpr int     kNfpBlockSize          = 128;
static constexpr int64_t kNfpI32Max             = 2147483647LL;

// Avoid std::min / std::max (hipify narrows them in .cu/.cuh files).
NFP_HD int64_t nfp_imin64(int64_t a, int64_t b) { return a < b ? a : b; }
NFP_HD int64_t nfp_imax64(int64_t a, int64_t b) { return a > b ? a : b; }
NFP_HD int     nfp_imin32(int a, int b)         { return a < b ? a : b; }
NFP_HD int     nfp_imax32(int a, int b)         { return a > b ? a : b; }
NFP_HD int64_t nfp_cdiv64(int64_t a, int64_t b) { return (a + b - 1) / b; }
NFP_HD size_t  nfp_align_up(size_t n, size_t a) { return (n + a - 1u) & ~(a - 1u); }

// Checked unsigned arithmetic helpers (zero silent overflow).
NFP_HD bool nfp_checked_mul(size_t a, size_t b, size_t& out)
{
    if (a != 0u && b > (static_cast<size_t>(-1) / a)) return false;
    out = a * b;
    return true;
}

NFP_HD bool nfp_checked_add(size_t a, size_t b, size_t& out)
{
    if (b > (static_cast<size_t>(-1) - a)) return false;
    out = a + b;
    return true;
}

NFP_HD bool nfp_checked_align_up(size_t n, size_t a, size_t& out)
{
    if (a == 0u || (a & (a - 1u)) != 0u) return false;
    size_t tmp = 0u;
    if (!nfp_checked_add(n, a - 1u, tmp)) return false;
    out = tmp & ~(a - 1u);
    return true;
}

NFP_HD bool nfp_checked_cdiv64(int64_t a, int64_t b, int64_t& out)
{
    if (a < 0 || b <= 0) return false;
    if (a > (std::numeric_limits<int64_t>::max() - (b - 1))) return false;
    out = (a + b - 1) / b;
    return true;
}

NFP_HD float nfp_bits_to_f32(uint32_t u)
{
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
}

NFP_HD uint32_t nfp_f32_to_bits(float f)
{
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
}

// Exact Boldo-Melquiond round-to-odd conversion binary64 -> binary32.
// Followed by RNE binary32 -> FP16 or BF16, this produces the exact single-rounded binary64 -> FP16/BF16 bit pattern
// for every IEEE-754 binary64 value (including midpoints, subnormals, overflow, underflow, signed zero, and NaN).
NFP_HD float nfp_f64_to_f32_rto(double d)
{
    const float f = static_cast<float>(d);
    const uint32_t u = nfp_f32_to_bits(f);
    const uint32_t absu = u & 0x7FFFFFFFu;
    if (absu >= 0x7F800000u) return f; // Inf or NaN (already overflows FP16/BF16 or preserves NaN)
    const double f64 = static_cast<double>(f);
    if (f64 == d) return f;            // Exact in binary32 (also preserves +-0.0)
    if ((u & 1u) != 0u) return f;      // Already odd LSB -> sticky bit is set
    const double af = f64 < 0.0 ? -f64 : f64;
    const double ad = d   < 0.0 ? -d   : d;
    const uint32_t adj = (af > ad) ? (u - 1u) : (u + 1u);
    return nfp_bits_to_f32(adj);
}

// Exact IEEE-754 BF16 <-> FP32 conversion (zero platform header divergence, preserves NaN/Inf/subnormals).
NFP_HD float nfp_bf16_to_f32(uint16_t h)
{
    return nfp_bits_to_f32(static_cast<uint32_t>(h) << 16);
}

NFP_HD uint16_t nfp_f32_to_bf16_rn(float f)
{
    const uint32_t u = nfp_f32_to_bits(f);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u)
        return static_cast<uint16_t>((u >> 16) | 0x0040u); // quiet NaN
    const uint32_t lsb = (u >> 16) & 1u;
    const uint32_t rounding_bias = 0x00007FFFu + lsb;
    return static_cast<uint16_t>((u + rounding_bias) >> 16);
}

NFP_HD uint16_t nfp_f64_to_bf16_rn(double d)
{
    return nfp_f32_to_bf16_rn(nfp_f64_to_f32_rto(d));
}

// Exact E2M1 4-bit decode -> FP32 (zero LUT memory access, zero spill risk).
// Magnitude LUT for code & 7: {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}, sign = (code & 8).
// Preserves -0.0f for code == 8 to match dequant_native_reference bit-for-bit.
NFP_HD float nfp_e2m1_to_f32(uint32_t code)
{
    const uint32_t mag = code & 7u;
    const uint32_t bits =
        (mag <= 1u) ? (mag * 0x3F000000u)
                    : ((((mag >> 1) + 126u) << 23) | ((mag & 1u) << 22));
    return nfp_bits_to_f32(bits | ((code & 8u) << 28));
}

// Exact IEEE-like FP8 E4M3fn decode -> FP32 (zero LUT memory access, exact on all 256 byte values).
// Bias = 7, no Inf, 0x7F and 0xFF are NaN, max finite = 448.0, subnormals = (-1)^s * man * 2^-9.
NFP_HD float nfp_e4m3fn_to_f32(uint8_t b)
{
    const uint32_t sign = static_cast<uint32_t>(b & 0x80u) << 24;
    const uint32_t exp  = (static_cast<uint32_t>(b) >> 3) & 0xFu;
    const uint32_t man  = static_cast<uint32_t>(b) & 0x7u;
    if (exp == 15u && man == 7u)
        return nfp_bits_to_f32(sign | 0x7FC00000u); // NaN
    if (exp != 0u)
        return nfp_bits_to_f32(sign | ((exp + 120u) << 23) | (man << 20));
    if (man == 0u)
        return nfp_bits_to_f32(sign); // +0.0f or -0.0f
    // Subnormal: man in 1..7, value = (-1)^s * man * 2^-9 (exact power-of-2 multiply).
    const float mag = static_cast<float>(man) * 0.001953125f; // 2^-9
    return nfp_bits_to_f32(nfp_f32_to_bits(mag) | sign);
}

// Exact OCP MX UE8M0 decode -> FP32.
// e in [1, 254] -> 2^(e - 127) (exact normal power of 2).
// e == 0        -> 2^-127 (exact FP32 subnormal 0x00400000; preserved with FTZ off).
// e == 0xFF     -> qNaN (0x7FC00000).
NFP_HD float nfp_ue8m0_to_f32(uint8_t e)
{
    if (e == 0xFFu) return nfp_bits_to_f32(0x7FC00000u);
    if (e == 0u)    return nfp_bits_to_f32(0x00400000u);
    return nfp_bits_to_f32(static_cast<uint32_t>(e) << 23);
}

// Exact round-to-nearest-even FP32 -> FP8 E4M3fn with saturation to +/-448.0f (NaN -> 0x7F/0xFF).
NFP_HD uint8_t nfp_f32_to_e4m3fn_rn(float x)
{
    const uint32_t u    = nfp_f32_to_bits(x);
    const uint8_t  sign = static_cast<uint8_t>((u >> 24) & 0x80u);
    const uint32_t absu = u & 0x7FFFFFFFu;
    if (absu > 0x7F800000u) return static_cast<uint8_t>(sign | 0x7Fu); // NaN
    if (absu >= 0x43E00000u) return static_cast<uint8_t>(sign | 0x7Eu); // >= 448.0f -> saturate to 448.0f
    // FP8 E4M3fn smallest normal = 2^-6 (biased f32 exp = 121).
    // Smallest subnormal = 2^-9 = 0x3B000000. Halfway to 2^-9 is 2^-10 = 0x3A800000.
    if (absu < 0x3A800000u) return sign; // rounds to +-0
    const int exp32 = static_cast<int>(absu >> 23);
    const uint32_t man32 = absu & 0x7FFFFFu;
    if (exp32 < 121) {
        // Subnormal regime: exp32 in [117, 120] because absu >= 0x3A800000 (2^-10).
        // Exact value * 2^9 = ((1 << 23) | man32) / 2^(141 - exp32), rounded to nearest even.
        const uint32_t sig = (1u << 23) | man32;
        const uint32_t shift = static_cast<uint32_t>(141 - exp32);
        uint32_t q = sig >> shift;
        const uint32_t half = 1u << (shift - 1u);
        const uint32_t rem = sig & ((1u << shift) - 1u);
        if (rem > half || (rem == half && (q & 1u))) {
            q += 1u;
        }
        if (q >= 8u) return static_cast<uint8_t>(sign | 0x08u);
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(q));
    }
    // Normal regime: exp8 = exp32 - 120 in [1, 15], keep top 3 mantissa bits of 23 (drop 20 bits).
    uint32_t exp8 = static_cast<uint32_t>(exp32 - 120);
    uint32_t man8 = man32 >> 20;
    const uint32_t rem = man32 & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man8 & 1u))) {
        man8 += 1u;
        if (man8 == 8u) {
            man8 = 0u;
            exp8 += 1u;
        }
    }
    if (exp8 > 15u || (exp8 == 15u && man8 >= 7u))
        return static_cast<uint8_t>(sign | 0x7Eu); // saturate to 448.0f
    return static_cast<uint8_t>(sign | (exp8 << 3) | man8);
}

// Exact round-to-nearest-even FP32 -> E2M1 4-bit nibble (saturates at +/-6.0f, NaN -> 0).
NFP_HD uint8_t nfp_f32_to_e2m1_rn(float x)
{
    const uint32_t u = nfp_f32_to_bits(x);
    const uint8_t sign = static_cast<uint8_t>((u >> 28) & 0x8u);
    const uint32_t absu = u & 0x7FFFFFFFu;
    if (absu > 0x7F800000u) return 0u; // NaN -> 0
    const float a = nfp_bits_to_f32(absu);
    uint8_t code;
    if      (a <= 0.25f) code = 0u; // 0.0 (even LSB 0)
    else if (a <  0.75f) code = 1u; // 0.5 (odd LSB 1)
    else if (a <= 1.25f) code = 2u; // 1.0 (even LSB 0)
    else if (a <  1.75f) code = 3u; // 1.5 (odd LSB 1)
    else if (a <= 2.50f) code = 4u; // 2.0 (even LSB 0)
    else if (a <  3.50f) code = 5u; // 3.0 (odd LSB 1)
    else if (a <= 5.00f) code = 6u; // 4.0 (even LSB 0)
    else                 code = 7u; // 6.0 (saturated)
    return static_cast<uint8_t>(sign | code);
}

// Compute OCP MX UE8M0 scale byte for a block amax (smallest power of 2 such that amax / scale <= max_val).
// max_val = 6.0f for MXFP4, 448.0f for MXFP8.
NFP_HD uint8_t nfp_amax_to_ue8m0(float amax, float max_val)
{
    const uint32_t au = nfp_f32_to_bits(amax);
    if (!(amax > 0.0f) || ((au & 0x7F800000u) == 0x7F800000u)) return 127u; // scale = 1.0
    const float ratio = amax / max_val;
    const uint32_t u = nfp_f32_to_bits(ratio);
    int exp = static_cast<int>((u >> 23) & 0xFFu);
    const uint32_t man = u & 0x7FFFFFu;
    if (exp == 0) {
        // Subnormal ratio in [0, 2^-126). UE8M0 e=0 represents 2^-127 (0x00400000).
        // Ratios strictly > 2^-127 require e=1 (2^-126) so amax / 2^(e-127) <= max_val.
        return (man > 0x00400000u) ? 1u : 0u;
    }
    if (man != 0u) exp += 1; // ceil to next power of 2 so amax / 2^(e-127) <= max_val
    if (exp > 254) exp = 254;
    if (exp < 0) exp = 0;
    return static_cast<uint8_t>(exp);
}

NFP_HD bool nfp_fmt_is_packed4(int fmt)
{
    return fmt == kNfpFmtNvfp4 || fmt == kNfpFmtMxfp4;
}

NFP_HD bool nfp_fmt_is_valid_linear(int fmt)
{
    return fmt >= kNfpFmtNvfp4 && fmt <= kNfpFmtMxfp8;
}

NFP_HD bool nfp_fmt_is_valid_moe(int fmt)
{
    return fmt >= kNfpFmtNvfp4 && fmt <= kNfpFmtFp16;
}

NFP_HD int64_t nfp_k_align(int fmt)
{
    if (fmt == kNfpFmtNvfp4) return 16;
    if (fmt == kNfpFmtMxfp4 || fmt == kNfpFmtMxfp8) return 32;
    return 1;
}

// Deterministic ksplit selection for decode GEMV (4 output rows per CTA).
NFP_HD int nfp_choose_ksplit(int64_t n, int64_t k, int sm_count, int fmt)
{
    const int64_t row_ctas = nfp_cdiv64(n, 4);
    const int64_t target_ctas = nfp_imax64(static_cast<int64_t>(sm_count) * 4, 64);
    if (row_ctas >= target_ctas) return 1;
    // Minimum K chunk per split so each warp stays productive (at least 512 cols for 4-bit, 256 for 8-bit).
    const int64_t min_k_chunk = nfp_fmt_is_packed4(fmt) ? 512 : 256;
    const int64_t max_by_k = k / min_k_chunk;
    if (max_by_k <= 1) return 1;
    int64_t want = nfp_cdiv64(target_ctas, row_ctas);
    want = nfp_imin64(want, max_by_k);
    want = nfp_imin64(want, static_cast<int64_t>(kNfpMaxKsplit));
    return static_cast<int>(nfp_imax64(want, 1));
}

// Maximum N strip for strip-mined streaming dequant -> BLAS GEMM (overflow-safe).
// Guarantees n_strip * k * elem_bytes <= kNfpDequantStripBudget (when single row fits) and n_strip >= 1.
NFP_HD int64_t nfp_max_n_strip(int64_t n, int64_t k, int elem_bytes)
{
    if (n <= 0 || k <= 0 || elem_bytes <= 0) return 0;
    const size_t ku = static_cast<size_t>(k);
    const size_t eb = static_cast<size_t>(elem_bytes);
    size_t row_bytes = 0u;
    if (!nfp_checked_mul(ku, eb, row_bytes) || row_bytes > kNfpDequantStripBudget) return 1;
    int64_t strip = static_cast<int64_t>(kNfpDequantStripBudget / row_bytes);
    if (strip < 1) strip = 1;
    if (strip > n) strip = n;
    // Prefer multiples of 128 when stripping so 128x128 FP8 block boundaries & TC tiles align cleanly.
    if (strip < n && strip >= 128) strip = (strip / 128) * 128;
    return strip;
}

// Maximum N strip for dequant_blas when an FP32 C buffer [m, n_strip] is also required (bias epilogue).
// Bounds w_strip + c32 <= kNfpDequantStripBudget (32 MiB) whenever a single row fits.
NFP_HD int64_t nfp_dequant_blas_n_strip(int64_t m, int64_t n, int64_t k, int elem_bytes, bool has_bias)
{
    if (!has_bias) return nfp_max_n_strip(n, k, elem_bytes);
    if (m <= 0 || n <= 0 || k <= 0 || elem_bytes <= 0) return 0;
    size_t w_row = 0u, c_row = 0u, tot_row = 0u;
    if (!nfp_checked_mul(static_cast<size_t>(k), static_cast<size_t>(elem_bytes), w_row)) return 1;
    if (!nfp_checked_mul(static_cast<size_t>(m), sizeof(float), c_row)) return 1;
    if (!nfp_checked_add(w_row, c_row, tot_row) || tot_row > kNfpDequantStripBudget) return 1;
    int64_t strip = static_cast<int64_t>(kNfpDequantStripBudget / tot_row);
    if (strip < 1) strip = 1;
    if (strip > n) strip = n;
    if (strip < n && strip >= 128) strip = (strip / 128) * 128;
    return strip;
}

// Checked backend-aware linear workspace bytes (returns false on invalid dims or arithmetic overflow).
NFP_HD bool nfp_linear_workspace_bytes_checked(
    int64_t m, int64_t n, int64_t k, int fmt, int out_elem_bytes, int backend, size_t& out_bytes)
{
    out_bytes = 0u;
    if (m < 0 || n < 0 || k < 0 || out_elem_bytes <= 0) return false;
    if (m > kNfpI32Max || n > kNfpI32Max || k > kNfpI32Max) return false;
    if (backend < kNfpBackendAuto || backend > kNfpBackendHwFp4) return false;
    if (!nfp_fmt_is_valid_linear(fmt)) return false;
    if (m == 0 || n == 0 || k == 0) return true;

    const size_t mu = static_cast<size_t>(m);
    const size_t nu = static_cast<size_t>(n);
    const size_t ku = static_cast<size_t>(k);
    const size_t eb = static_cast<size_t>(out_elem_bytes);

    auto calc_gemv = [&](size_t& res) -> bool {
        res = 0u;
        if (m > kNfpGemvMaxM) return true;
        size_t t1 = 0u, t2 = 0u, t3 = 0u;
        if (!nfp_checked_mul(static_cast<size_t>(kNfpMaxKsplit), mu, t1)) return false;
        if (!nfp_checked_mul(t1, nu, t2)) return false;
        if (!nfp_checked_mul(t2, sizeof(float), t3)) return false;
        return nfp_checked_align_up(t3, kNfpWsAlign, res);
    };

    auto calc_dequant_blas = [&](size_t& res) -> bool {
        // Unbiased path: w_strip only
        const int64_t ns0 = nfp_dequant_blas_n_strip(m, n, k, out_elem_bytes, false);
        size_t w0 = 0u, w0a = 0u;
        if (!nfp_checked_mul(static_cast<size_t>(ns0), ku, w0)) return false;
        if (!nfp_checked_mul(w0, eb, w0)) return false;
        if (!nfp_checked_align_up(w0, kNfpWsAlign, w0a)) return false;
        // Biased path: w_strip + c32
        const int64_t ns1 = nfp_dequant_blas_n_strip(m, n, k, out_elem_bytes, true);
        size_t w1 = 0u, w1a = 0u, c1 = 0u, c1a = 0u, wc1 = 0u;
        if (!nfp_checked_mul(static_cast<size_t>(ns1), ku, w1)) return false;
        if (!nfp_checked_mul(w1, eb, w1)) return false;
        if (!nfp_checked_align_up(w1, kNfpWsAlign, w1a)) return false;
        if (!nfp_checked_mul(mu, static_cast<size_t>(ns1), c1)) return false;
        if (!nfp_checked_mul(c1, sizeof(float), c1)) return false;
        if (!nfp_checked_align_up(c1, kNfpWsAlign, c1a)) return false;
        if (!nfp_checked_add(w1a, c1a, wc1)) return false;
        const size_t body = (wc1 > w0a) ? wc1 : w0a;
        return nfp_checked_add(body, kNfpBlasWsBytes, res);
    };

    auto calc_hw_fp8 = [&](size_t& res) -> bool {
        res = 0u;
        if (fmt != kNfpFmtFp8Channel) return true;
        size_t x8 = 0u, x8a = 0u, sa = 0u, saa = 0u, c32 = 0u, c32a = 0u, sum = 0u;
        if (!nfp_checked_mul(mu, ku, x8) || !nfp_checked_align_up(x8, kNfpWsAlign, x8a)) return false;
        if (!nfp_checked_add(mu, 4u, sa) || !nfp_checked_mul(sa, sizeof(float), sa) || !nfp_checked_align_up(sa, kNfpWsAlign, saa)) return false;
        if (!nfp_checked_mul(mu, nu, c32) || !nfp_checked_mul(c32, sizeof(float), c32) || !nfp_checked_align_up(c32, kNfpWsAlign, c32a)) return false;
        if (!nfp_checked_add(x8a, saa, sum) || !nfp_checked_add(sum, c32a, sum) || !nfp_checked_add(sum, kNfpBlasWsBytes, res)) return false;
        return true;
    };

    auto calc_hw_fp4 = [&](size_t& res) -> bool {
        res = 0u;
        if (!nfp_fmt_is_packed4(fmt) || k < 32) return true;
        const int64_t gsize = (fmt == kNfpFmtNvfp4) ? 16 : 32;
        int64_t m_tiles = 0, n_tiles = 0, k_tiles = 0;
        if (!nfp_checked_cdiv64(m, 128, m_tiles) || !nfp_checked_cdiv64(n, 128, n_tiles) ||
            !nfp_checked_cdiv64(k / gsize, 4, k_tiles)) return false;
        size_t m_pad = 0u, n_pad = 0u, k_sf_pad = 0u;
        if (!nfp_checked_mul(static_cast<size_t>(m_tiles), 128u, m_pad)) return false;
        if (!nfp_checked_mul(static_cast<size_t>(n_tiles), 128u, n_pad)) return false;
        if (!nfp_checked_mul(static_cast<size_t>(k_tiles), 4u, k_sf_pad)) return false;
        size_t x4 = 0u, x4a = 0u, sfa = 0u, sfaa = 0u, sfb = 0u, sfba = 0u, c32 = 0u, c32a = 0u, sum = 0u;
        if (!nfp_checked_mul(mu, static_cast<size_t>(k / 2), x4) || !nfp_checked_align_up(x4, kNfpWsAlign, x4a)) return false;
        if (!nfp_checked_mul(m_pad, k_sf_pad, sfa) || !nfp_checked_align_up(sfa, kNfpWsAlign, sfaa)) return false;
        if (!nfp_checked_mul(n_pad, k_sf_pad, sfb) || !nfp_checked_align_up(sfb, kNfpWsAlign, sfba)) return false;
        if (!nfp_checked_mul(mu, nu, c32) || !nfp_checked_mul(c32, sizeof(float), c32) || !nfp_checked_align_up(c32, kNfpWsAlign, c32a)) return false;
        if (!nfp_checked_add(x4a, sfaa, sum) || !nfp_checked_add(sum, sfba, sum) ||
            !nfp_checked_add(sum, c32a, sum) || !nfp_checked_add(sum, kNfpWsAlign, sum) ||
            !nfp_checked_add(sum, kNfpBlasWsBytes, res)) return false;
        return true;
    };

    if (backend == kNfpBackendGemv) {
        if (m > kNfpGemvMaxM) return false;
        return calc_gemv(out_bytes);
    }
    if (backend == kNfpBackendDequantBlas) return calc_dequant_blas(out_bytes);
    if (backend == kNfpBackendHwFp8) return calc_hw_fp8(out_bytes);
    if (backend == kNfpBackendHwFp4) return calc_hw_fp4(out_bytes);

    // kNfpBackendAuto: monotone upper bound across eligible backends for (m, fmt)
    if (m <= kNfpGemvMaxM) return calc_gemv(out_bytes);
    size_t blas_b = 0u, fp8_b = 0u, fp4_b = 0u;
    if (!calc_dequant_blas(blas_b) || !calc_hw_fp8(fp8_b) || !calc_hw_fp4(fp4_b)) return false;
    size_t best = blas_b;
    if (fp8_b > best) best = fp8_b;
    if (fp4_b > best) best = fp4_b;
    out_bytes = best;
    return true;
}

NFP_HD size_t nfp_linear_workspace_bytes(int64_t m, int64_t n, int64_t k, int fmt, int out_elem_bytes,
                                         int backend = kNfpBackendAuto)
{
    size_t out = 0u;
    if (!nfp_linear_workspace_bytes_checked(m, n, k, fmt, out_elem_bytes, backend, out)) return 0u;
    return out;
}

// Swizzled 128x4 block scale offset for Blackwell cublasLt VEC16_UE4M3 / VEC32_UE8M0.
// Matrix logical scale shape: [rows, k_blocks], padded to [ceil(rows/128)*128, ceil(k_blocks/4)*4].
NFP_HD int64_t nfp_blackwell_sf_offset(int64_t row, int64_t k_blk, int64_t k_blk_padded)
{
    const int64_t tile_r = row >> 7;        // row / 128
    const int64_t tile_k = k_blk >> 2;      // k_blk / 4
    const int64_t r_in   = row & 127;       // row % 128
    const int64_t sub_r  = r_in & 31;       // r_in % 32
    const int64_t sub_g  = r_in >> 5;       // (r_in / 32) in 0..3
    const int64_t k_in   = k_blk & 3;       // k_blk % 4
    const int64_t tiles_k = k_blk_padded >> 2;
    return ((tile_r * tiles_k + tile_k) << 9) + (sub_r << 4) + (sub_g << 2) + k_in;
}

// Single authoritative MoE workspace layout shared by sizing AND execution (zero drift, zero overlap).
struct NfpMoeLayout {
    // Decode buffers (FP32 inter + FP32 down_out)
    size_t dec_inter_bytes = 0u;
    size_t dec_down_bytes  = 0u;
    size_t dec_total_bytes = 0u;

    // Prefill buffers (FP32 gu_out, x.dtype act_out, FP32 dn_sorted, FP32 dn_slots, strip + BLAS ws)
    size_t pf_route_bytes     = 0u;
    size_t pf_x_sorted_bytes  = 0u;
    size_t pf_gu_out_bytes    = 0u;
    size_t pf_act_out_bytes   = 0u;
    size_t pf_dn_sorted_bytes = 0u;
    size_t pf_dn_slots_bytes  = 0u;
    size_t pf_w_strip_bytes   = 0u;
    size_t pf_total_bytes     = 0u;

    size_t total_bytes        = 0u;
};

NFP_HD bool nfp_compute_moe_layout(
    int64_t m, int64_t h, int64_t i_dim, int64_t e, int64_t topk, int elem_bytes, NfpMoeLayout& L)
{
    L = NfpMoeLayout{};
    if (m < 0 || h <= 0 || i_dim <= 0 || e <= 0 || topk < 0 || elem_bytes <= 0) return false;
    if (m > kNfpI32Max || h > kNfpI32Max || i_dim > (kNfpI32Max / 2) || e > (kNfpI32Max / 4) || topk > kNfpI32Max)
        return false;
    if (m == 0 || topk == 0) return true;

    size_t slots = 0u;
    if (!nfp_checked_mul(static_cast<size_t>(m), static_cast<size_t>(topk), slots)) return false;
    if (slots > static_cast<size_t>(kNfpI32Max)) return false; // counts/offsets/sorted_slots are int32

    const size_t hu = static_cast<size_t>(h);
    const size_t iu = static_cast<size_t>(i_dim);
    const size_t eu = static_cast<size_t>(e);
    const size_t eb = static_cast<size_t>(elem_bytes);

    // 1. Decode buffers: FP32 inter[slots, I] + FP32 down_out[slots, H]
    size_t tmp = 0u;
    if (!nfp_checked_mul(slots, iu, tmp) || !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, L.dec_inter_bytes)) return false;
    if (!nfp_checked_mul(slots, hu, tmp) || !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, L.dec_down_bytes)) return false;
    if (!nfp_checked_add(L.dec_inter_bytes, L.dec_down_bytes, L.dec_total_bytes)) return false;

    // 2. Prefill buffers
    size_t meta_elems = 0u;
    if (!nfp_checked_mul(3u, eu, meta_elems) || !nfp_checked_add(meta_elems, 1u, meta_elems) ||
        !nfp_checked_add(meta_elems, slots, meta_elems) ||
        !nfp_checked_mul(meta_elems, sizeof(int32_t), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, L.pf_route_bytes)) return false;

    if (!nfp_checked_mul(slots, hu, tmp) || !nfp_checked_mul(tmp, eb, tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, L.pf_x_sorted_bytes)) return false;

    if (!nfp_checked_mul(slots, 2u * iu, tmp) || !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, L.pf_gu_out_bytes)) return false;

    if (!nfp_checked_mul(slots, iu, tmp) || !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, L.pf_act_out_bytes)) return false;

    L.pf_dn_sorted_bytes = L.dec_down_bytes; // FP32 [slots, H]
    L.pf_dn_slots_bytes  = L.dec_down_bytes; // FP32 [slots, H]

    // Independent strip byte calculation for every projection shape: (2*I, H), (I, H), (H, I) in eb and (H, I) in FP32.
    auto strip_bytes_for = [&](int64_t proj_n, int64_t proj_k, int strip_eb, size_t& sb) -> bool {
        const int64_t ns = nfp_max_n_strip(proj_n, proj_k, strip_eb);
        size_t b = 0u;
        if (!nfp_checked_mul(static_cast<size_t>(ns), static_cast<size_t>(proj_k), b)) return false;
        if (!nfp_checked_mul(b, static_cast<size_t>(strip_eb), b)) return false;
        return nfp_checked_align_up(b, kNfpWsAlign, sb);
    };
    size_t sb_gu2 = 0u, sb_gu1 = 0u, sb_dn = 0u, sb_dn32 = 0u;
    if (!strip_bytes_for(2 * i_dim, h, elem_bytes, sb_gu2) ||
        !strip_bytes_for(i_dim, h, elem_bytes, sb_gu1) ||
        !strip_bytes_for(h, i_dim, elem_bytes, sb_dn) ||
        !strip_bytes_for(h, i_dim, static_cast<int>(sizeof(float)), sb_dn32)) return false;
    L.pf_w_strip_bytes = sb_gu2;
    if (sb_gu1  > L.pf_w_strip_bytes) L.pf_w_strip_bytes = sb_gu1;
    if (sb_dn   > L.pf_w_strip_bytes) L.pf_w_strip_bytes = sb_dn;
    if (sb_dn32 > L.pf_w_strip_bytes) L.pf_w_strip_bytes = sb_dn32;

    size_t pf = 0u;
    if (!nfp_checked_add(pf, L.pf_route_bytes, pf) ||
        !nfp_checked_add(pf, L.pf_x_sorted_bytes, pf) ||
        !nfp_checked_add(pf, L.pf_gu_out_bytes, pf) ||
        !nfp_checked_add(pf, L.pf_act_out_bytes, pf) ||
        !nfp_checked_add(pf, L.pf_dn_sorted_bytes, pf) ||
        !nfp_checked_add(pf, L.pf_dn_slots_bytes, pf) ||
        !nfp_checked_add(pf, L.pf_w_strip_bytes, pf) ||
        !nfp_checked_add(pf, kNfpBlasWsBytes, pf)) return false;
    L.pf_total_bytes = pf;
    L.total_bytes = (L.pf_total_bytes > L.dec_total_bytes) ? L.pf_total_bytes : L.dec_total_bytes;
    return true;
}

NFP_HD size_t nfp_moe_workspace_bytes(int64_t m, int64_t h, int64_t i_dim, int64_t e, int64_t topk, int elem_bytes)
{
    NfpMoeLayout L{};
    if (!nfp_compute_moe_layout(m, h, i_dim, e, topk, elem_bytes, L)) return 0u;
    return L.total_bytes;
}
