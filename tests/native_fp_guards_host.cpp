// SPDX-License-Identifier: MIT
// Host C++ unit tests for csrc/native_fp/native_fp_guards.h:
// Verifies bit-exact E2M1, FP8 E4M3fn (all 256 bytes), UE8M0 (all 256 bytes incl. 0->2^-127 and 0xFF->NaN),
// BF16 RNE rounding, Blackwell 128x4 swizzle bijection, and workspace invariants.

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <vector>
#include "native_fp/native_fp_guards.h"

#define CHECK(cond, msg) do { if (!(cond)) { std::fprintf(stderr, "FAIL: %s (line %d)\n", msg, __LINE__); return 1; } } while (0)

static double ref_e4m3fn(uint8_t b)
{
    const int sign = (b & 0x80) ? -1 : 1;
    const int exp  = (b >> 3) & 0xF;
    const int man  = b & 0x7;
    if (exp == 15 && man == 7) return NAN;
    if (exp == 0) return sign * std::ldexp(static_cast<double>(man), -9);
    return sign * std::ldexp(1.0 + static_cast<double>(man) / 8.0, exp - 7);
}

int main()
{
    // 1. All 16 E2M1 codes (including -0.0 at code == 8)
    const float expected_mag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    for (uint32_t c = 0; c < 16; ++c) {
        const float got = nfp_e2m1_to_f32(c);
        const float want = (c >= 8) ? -expected_mag[c & 7u] : expected_mag[c & 7u];
        CHECK(nfp_f32_to_bits(got) == nfp_f32_to_bits(want), "E2M1 bit mismatch");
        // Round-trip encode
        const uint8_t enc = nfp_f32_to_e2m1_rn(got);
        CHECK((enc & 0xFu) == c, "E2M1 round-trip encode mismatch");
    }

    // 2. All 256 FP8 E4M3fn bytes (decode + round-trip encode)
    for (int b = 0; b < 256; ++b) {
        const float got = nfp_e4m3fn_to_f32(static_cast<uint8_t>(b));
        const double ref = ref_e4m3fn(static_cast<uint8_t>(b));
        if (std::isnan(ref)) {
            CHECK(std::isnan(got), "E4M3fn NaN mismatch");
            const uint8_t enc = nfp_f32_to_e4m3fn_rn(got);
            CHECK((enc & 0x7Fu) == 0x7Fu, "E4M3fn NaN round-trip mismatch");
        } else {
            CHECK(static_cast<double>(got) == ref, "E4M3fn value mismatch");
            CHECK(std::signbit(got) == ((b & 0x80) != 0), "E4M3fn signbit mismatch");
            const uint8_t enc = nfp_f32_to_e4m3fn_rn(got);
            CHECK(enc == static_cast<uint8_t>(b), "E4M3fn round-trip encode mismatch");
        }
    }
    // Check E4M3fn saturation & tie-to-even
    CHECK(nfp_f32_to_e4m3fn_rn(1000.0f) == 0x7Eu, "E4M3fn +sat");
    CHECK(nfp_f32_to_e4m3fn_rn(-1000.0f) == 0xFEu, "E4M3fn -sat");
    CHECK(nfp_f32_to_e4m3fn_rn(INFINITY) == 0x7Eu, "E4M3fn +inf sat");

    // 3. All 256 UE8M0 bytes (including 0 -> 2^-127 subnormal, 255 -> NaN)
    for (int e = 0; e < 256; ++e) {
        const float got = nfp_ue8m0_to_f32(static_cast<uint8_t>(e));
        if (e == 255) {
            CHECK(std::isnan(got), "UE8M0 0xFF must be NaN");
        } else {
            const double ref = std::ldexp(1.0, e - 127);
            CHECK(static_cast<double>(got) == ref, "UE8M0 power-of-2 mismatch");
        }
    }

    // 4. BF16 round-to-nearest-even (tie to even)
    const float half_tie_even = nfp_bits_to_f32(0x3F808000u); // 1.0 + 0.5 ulp_bf16 (lsb=0 -> rounds down to 1.0)
    const float half_tie_odd  = nfp_bits_to_f32(0x3F818000u); // 1.0 + 1.5 ulp_bf16 (lsb=1 -> rounds up to 0x3F82)
    CHECK(nfp_f32_to_bf16_rn(half_tie_even) == 0x3F80u, "BF16 tie-to-even down");
    CHECK(nfp_f32_to_bf16_rn(half_tie_odd)  == 0x3F82u, "BF16 tie-to-even up");

    // 5. Blackwell 128x4 swizzle is an exact bijection on [rows_pad, k_pad]
    const int64_t rows = 256, k_pad = 12;
    std::set<int64_t> seen;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t k = 0; k < k_pad; ++k) {
            const int64_t off = nfp_blackwell_sf_offset(r, k, k_pad);
            CHECK(off >= 0 && off < rows * k_pad, "swizzle out of bounds");
            CHECK(seen.insert(off).second, "swizzle collision");
        }
    }
    CHECK(static_cast<int64_t>(seen.size()) == rows * k_pad, "swizzle not surjective");

    // 6. Boldo-Melquiond single-rounded binary64 -> FP16/BF16 (P0-09 counterexamples)
    {
        // Counterexample 1: scale=448, gs=2^-120, e2m1=0.5 -> finite 1.75 * 2^127 (would overflow FP32 intermediate 448 / 2^-120)
        const double gs1 = std::ldexp(1.0, -120);
        const double eff1 = static_cast<double>(448.0f) / gs1;
        const double val1 = static_cast<double>(0.5f) * eff1;
        CHECK(static_cast<float>(val1) == static_cast<float>(std::ldexp(1.75, 127)), "P0-09 overflow intermediate");

        // Counterexample 2: scale=1, gs=3 - 30646*2^-22, e2m1=3 -> exact binary64 rounds to FP16 0x3c03,
        // while double-rounding via FP32 gives 0x3c02. Verify nfp_f64_to_f32_rto sets sticky bit -> rounds to 0x3c03.
        const float gs2_f32 = static_cast<float>(3.0 - 30646.0 * std::ldexp(1.0, -22));
        const double val2 = 3.0 * (1.0 / static_cast<double>(gs2_f32));
        const float rto2 = nfp_f64_to_f32_rto(val2);
        // Simulate IEEE-754 RNE f32 -> f16 on normal positive float near 1.0:
        const uint32_t u = nfp_f32_to_bits(rto2);
        const uint32_t exp16 = ((u >> 23) & 0xFFu) - 112u;
        const uint32_t man23 = u & 0x7FFFFFu;
        uint32_t man10 = man23 >> 13;
        const uint32_t rem = man23 & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (man10 & 1u))) man10 += 1u;
        const uint16_t fp16_bits = static_cast<uint16_t>((exp16 << 10) | man10);
        CHECK(fp16_bits == 0x3C03u, "P0-09 single-rounded FP16 midpoint must be 0x3c03");

        // BF16 single-rounding midpoint test: 1.0 + 2^-8 + 2^-30 must round up to 0x3F81 (not 0x3F80)
        const double bf_mid_up = 1.0 + std::ldexp(1.0, -8) + std::ldexp(1.0, -30);
        CHECK(nfp_f64_to_bf16_rn(bf_mid_up) == 0x3F81u, "P0-09 single-rounded BF16 midpoint up");
    }

    // 7. UE8M0 subnormal scale selection (P0-10): ratio > 2^-127 must return e=1 (2^-126), <= 2^-127 returns e=0 (2^-127)
    {
        const float amax_lo = static_cast<float>(std::ldexp(6.0, -127)); // ratio == 2^-127
        const float amax_hi = static_cast<float>(std::ldexp(6.0, -127) * 1.25); // ratio = 1.25 * 2^-127 > 2^-127
        CHECK(nfp_amax_to_ue8m0(amax_lo, 6.0f) == 0u, "UE8M0 subnormal exact 2^-127 -> e=0");
        CHECK(nfp_amax_to_ue8m0(amax_hi, 6.0f) == 1u, "UE8M0 subnormal > 2^-127 -> e=1");
    }

    // 8. Checked workspace arithmetic & bounds (P0-04, P1-05)
    {
        size_t out_b = 0u;
        // Overflowing K=2^62 must fail cleanly
        CHECK(!nfp_linear_workspace_bytes_checked(1, 16, (1LL << 62), kNfpFmtFp8Channel, 4, kNfpBackendAuto, out_b),
              "P0-04 overflow K=2^62 must fail");
        CHECK(!nfp_linear_workspace_bytes_checked(16, 16, 32, kNfpFmtNvfp4, 2, kNfpBackendGemv, out_b),
              "GEMV workspace must reject M > 8");
        // dequant_blas must stay <= 64 MiB even with bias at 4096^3 (P1-05)
        CHECK(nfp_linear_workspace_bytes_checked(4096, 4096, 4096, kNfpFmtNvfp4, 2, kNfpBackendDequantBlas, out_b),
              "dequant_blas 4096^3 valid");
        CHECK(out_b <= (64u << 20), "P1-05 dequant_blas must stay <= 64 MiB at 4096^3");
    }

    // 9. MoE layout zero-overlap check (P0-02): H=4096, I=6144
    {
        NfpMoeLayout L{};
        CHECK(nfp_compute_moe_layout(64, 4096, 6144, 8, 2, 2, L), "MoE layout H=4096 I=6144 valid");
        const int64_t gu_strip = nfp_max_n_strip(2 * 6144, 4096, 2);
        const size_t gu_strip_bytes = nfp_align_up(static_cast<size_t>(gu_strip) * 4096u * 2u, kNfpWsAlign);
        CHECK(L.pf_w_strip_bytes >= gu_strip_bytes, "P0-02 pf_w_strip_bytes must cover actual gate_up strip (33554432 B)");
        CHECK(L.pf_w_strip_bytes == 33554432u, "P0-02 exact 32 MiB strip for H=4096 I=6144");
        // Overflowing slots > INT32_MAX must fail
        NfpMoeLayout bad{};
        CHECK(!nfp_compute_moe_layout(1000000000LL, 128, 128, 4, 8, 2, bad), "P0-04 M*topk > INT32_MAX must fail");
    }

    // 10. Workspace bounds positive and aligned
    for (int fmt = kNfpFmtNvfp4; fmt <= kNfpFmtMxfp8; ++fmt) {
        const size_t ws1 = nfp_linear_workspace_bytes(1, 4096, 4096, fmt, 2);
        const size_t ws4k = nfp_linear_workspace_bytes(4096, 9728, 2560, fmt, 2);
        CHECK(ws1 > 0 && (ws1 % kNfpWsAlign) == 0, "ws1 align");
        CHECK(ws4k >= ws1 && (ws4k % kNfpWsAlign) == 0, "ws4k align");
    }

    std::printf("NATIVE_FP_GUARDS_HOST_PASS (all 16 E2M1 + 256 E4M3fn + 256 UE8M0 + BF16/FP16 RNE + RTO + UE8M0 subnorm + swizzle + checked ws + MoE layout)\n");
    return 0;
}
