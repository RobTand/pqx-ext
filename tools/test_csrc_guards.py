#!/usr/bin/env python3
"""Clean-room host C++17/C++20 tests of csrc/ guards, math, and ring CPU cores (not part of the package; needs g++).
Compiles and runs real sources under csrc/ and tests/:
  urtq_guards        tests/urtq_guards_host.cpp (checked int64 URTQ layouts, launch bounds, target matching)
  urtq_ring          tests/urtq_ring_host.cpp (csrc/trellis_ring.cuh bit-window extraction across all URTQ rates)
  urtq_gfx11_wmma    tests/urtq_gfx11_wmma_host.cpp (RDNA 3 / 3.5 wave32 WMMA lane layout across all 12 rates)
  native_fp_guards  tests/native_fp_guards_host.cpp (bit-exact FP8 E4M3fn, BF16 RNE, workspace invariants)
  uva_gather_guards tests/uva_gather_guards_host.cpp (row bounds, canaries and both FP8 codecs)
  bf16_math         csrc/pqx_bf16_math.cuh compiled whole with x86 FTZ/DAZ off and on (plus positive FTZ control)
  urtq_epi_spans     PqxEpiSpan / pqx_epi_span / pqx_epi_check_spans from csrc/urtq/urtq_guards.h at 64-bit addresses
  ring_cpu          real csrc/ring/ring_cpu.cpp compiled with -DPQX_RING_HOST_TEST:
                    - pqx_ring_hash_core cross-checked bit-for-bit against an independent Python oracle
                    - pqx_ring_gather_sync_core coalesced pread & multithreaded worker pool
                    - pqx_ring_gather_start_core / pqx_ring_gather_wait_core async handles, bounds checks, keepalive, EOF
Usage: python -I -B tools/test_csrc_guards.py [--root REPO]. Exit 0 when every suite passes."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

BF16_MATH_HARNESS = r'''
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <vector>
#include "pqx_bf16_math.cuh"

#if defined(__x86_64__) || defined(_M_X64)
#include <xmmintrin.h>
#define HAS_MXCSR 1
static unsigned int get_mxcsr() { return _mm_getcsr(); }
static void set_mxcsr(unsigned int v) { _mm_setcsr(v); }
#else
#define HAS_MXCSR 0
#endif

static int fails = 0, cases = 0;
static void expect(bool ok, const char* what)
{
    ++cases;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

static uint32_t fbits(float f) { uint32_t u; std::memcpy(&u, &f, 4); return u; }
static float ffrom(uint32_t u) { float f; std::memcpy(&f, &u, 4); return f; }

static bool same_f32_bits(uint32_t a, uint32_t b)
{
    if (pqx_bf16_fnan(a) && pqx_bf16_fnan(b)) return true;
    return a == b;
}

static void run_suite(const char* arm, std::vector<uint32_t>& swiglu_snapshot)
{
    const float sub_a = ffrom(0x00400000u);   // 2^-127 (fp32 subnormal)
    const float sub_b = ffrom(0x00000003u);   // 3 * 2^-149
    const float norm_tiny = ffrom(0x00800000u); // 2^-126 (FLT_MIN)
    const float vals[] = {
        0.0f, -0.0f, 1.0f, -1.0f, 0.5f, -0.5f, 2.0f, -2.0f, 16.635532f, -16.635532f,
        88.72283f, 89.0f, -89.0f, 100.0f, -100.0f, 65504.0f, -65504.0f, 65520.0f,
        norm_tiny, -norm_tiny, sub_a, -sub_a, sub_b, -sub_b,
        std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
        std::numeric_limits<float>::quiet_NaN(),
    };

    for (float a : vals) {
        const double da = static_cast<double>(fbits(a) ? pqx_bf16_f2d(a) : 0.0);
        for (float b : vals) {
            const double db = pqx_bf16_f2d(b);
            const uint32_t m_want = fbits(pqx_d2f_rn_ref(da * db));
            const uint32_t m_got = fbits(pqx_bf16_fmul(a, b));
            expect(same_f32_bits(m_got, m_want), "pqx_bf16_fmul IEEE oracle");

            const uint32_t d_want = fbits(pqx_d2f_rn_ref(da / db));
            const uint32_t d_got = fbits(pqx_bf16_fdiv(a, b));
            expect(same_f32_bits(d_got, d_want), "pqx_bf16_fdiv IEEE oracle");

            const uint32_t s_want = fbits(pqx_d2f_rn_ref(da + db));
            const uint32_t s_got = fbits(pqx_bf16_fadd(a, b));
            expect(same_f32_bits(s_got, s_want), "pqx_bf16_fadd IEEE oracle");
        }
    }

    // Exhaustive all 65536 FP16 round-trip checks
    for (uint32_t h = 0; h < 65536u; ++h) {
        const float f = pqx_f16_to_f32(static_cast<uint16_t>(h));
        const uint16_t rt = pqx_f32_to_f16(f);
        if ((h & 0x7FFFu) > 0x7C00u)
            expect((rt & 0x7FFFu) == 0x7E00u && (rt & 0x8000u) == (h & 0x8000u), "fp16 NaN round-trip");
        else
            expect(rt == static_cast<uint16_t>(h), "fp16 finite/inf/zero round-trip");
    }

    // BF16 ties-to-even and NaN canonicalization
    expect(pqx_f32_to_bf16(ffrom(0x3F808000u)) == 0x3F80u, "bf16 tie-to-even down");
    expect(pqx_f32_to_bf16(ffrom(0x3F818000u)) == 0x3F82u, "bf16 tie-to-even up");
    expect(pqx_f32_to_bf16(std::numeric_limits<float>::quiet_NaN()) == 0x7FC0u, "bf16 canonical NaN");

    // Auto unit-scale boundary
    expect(pqx_bf16_auto_is_unit_scale(0x4580u, 1.0f), "auto unit-scale below bound");
    expect(!pqx_bf16_auto_is_unit_scale(0x4600u, 1.0f), "auto unit-scale above bound");
    expect(!pqx_bf16_auto_is_unit_scale(0x7F80u, 1.0f), "auto unit-scale refuses inf");
    expect(!pqx_bf16_auto_is_unit_scale(0x3F80u, 0.5f), "auto unit-scale refuses suh_max < 1");

    // NaN-preserving clamps
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    expect(pqx_bf16_fnan(fbits(pqx_fclamp_nan(qnan, -1.0f, 1.0f))), "fclamp_nan keeps NaN");
    expect(pqx_bf16_fnan(fbits(pqx_moe_fclamp_max_nan(qnan, 7.0f))), "moe_fclamp_max_nan keeps NaN");
    expect(pqx_moe_fclamp_max_nan(10.0f, 7.0f) == 7.0f, "moe_fclamp_max_nan clamps above");
    expect(pqx_moe_fclamp_max_nan(-10.0f, 7.0f) == -10.0f, "moe_fclamp_max_nan keeps below");

    // pqx_moe_exp accuracy on [-16.6, 88.5]
    for (int i = -166; i <= 885; i += 7) {
        const float x = static_cast<float>(i) * 0.1f;
        const float got = pqx_moe_exp(x);
        const double ref = std::exp(static_cast<double>(x));
        const double rel = std::fabs(static_cast<double>(got) - ref) / ref;
        expect(rel < 1e-6, "pqx_moe_exp relative error < 1e-6");
    }
    expect(pqx_bf16_finf(fbits(pqx_moe_exp(89.0f))), "pqx_moe_exp overflow -> +Inf");

    // pqx_moe_silu and pqx_moe_swiglu_one snapshot (must be bit-identical between FTZ off and FTZ on!)
    swiglu_snapshot.clear();
    const float limits[] = { 0.0f, 7.0f };
    for (float lim : limits) {
        for (float g : vals) {
            for (float u : { -3.5f, 0.0f, sub_a, 2.25f, 10.0f, qnan }) {
                const float r = pqx_moe_swiglu_one(g, u, lim, 0.75f);
                swiglu_snapshot.push_back(fbits(r));
            }
        }
    }
    // Spot check silu(-Inf) -> NaN, silu(+Inf) -> +Inf, silu(20) == 20
    expect(pqx_bf16_fnan(fbits(pqx_moe_silu(-std::numeric_limits<float>::infinity()))), "silu(-Inf) is NaN");
    expect(fbits(pqx_moe_silu(std::numeric_limits<float>::infinity())) == 0x7F800000u, "silu(+Inf) is +Inf");
    expect(pqx_moe_silu(20.0f) == 20.0f, "silu(20) == 20");
    std::printf("BF16_MATH arm=%s cases=%d fails=%d\n", arm, cases, fails);
}

int main()
{
    std::vector<uint32_t> snap_ieee, snap_ftz;
    run_suite("ieee", snap_ieee);
#if HAS_MXCSR
    const unsigned int saved = get_mxcsr();
    set_mxcsr(saved | 0x8040u);   // enable FTZ (bit 15) and DAZ (bit 6)
    // Positive control: raw hardware float multiply MUST flush 2^-126 * 0.5f to 0 under FTZ!
    volatile float va = ffrom(0x00800000u), vb = 0.5f;
    const float hw_prod = va * vb;
    expect(fbits(hw_prod) == 0u, "positive control: x86 FTZ/DAZ flushes raw hardware subnormal");
    // While pqx_bf16_fmul MUST keep the exact subnormal 2^-127!
    expect(fbits(pqx_bf16_fmul(ffrom(0x00800000u), 0.5f)) == 0x00400000u, "pqx_bf16_fmul preserves subnormal under FTZ/DAZ");
    run_suite("ftz_daz", snap_ftz);
    set_mxcsr(saved);
    expect(snap_ieee == snap_ftz, "swiglu outputs bit-identical with FTZ/DAZ off vs on");
#endif
    std::printf("BF16_MATH_DONE cases=%d fail=%d\n", cases, fails);
    return fails == 0 ? 0 : 1;
}
'''

EPI_SPANS_HARNESS = r'''
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include "urtq/urtq_guards.h"

static int fails = 0, cases = 0;
static void expect(bool ok, const char* what)
{
    ++cases;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

int main()
{
    const uintptr_t HI = 0x7f0000000000ull;
    const uintptr_t G4 = uintptr_t(1) << 32;
    const PqxEpiSpan w[2] = {
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x1000), 0x1000, 16, "out"),
        pqx_epi_span(reinterpret_cast<const void*>(HI + G4 + 0x1000), 0x1000, 256, "work"),
    };
    const PqxEpiSpan r[2] = {
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x2000), 0x1000, 16, "x"),
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x2000), 0x1000, 16, "x_alias"),
    };
    expect(pqx_epi_check_spans(w, 2, r, 2) == nullptr, "disjoint 64-bit spans + touching + read-read alias accepted");

    // Written-written overlap
    const PqxEpiSpan w_ov[2] = {
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x1000), 0x1000, 16, "out"),
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x1800), 0x1000, 16, "work"),
    };
    expect(pqx_epi_check_spans(w_ov, 2, r, 2) != nullptr, "written-written overlap refused");

    // Written-read overlap
    const PqxEpiSpan r_ov[1] = {
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x1ff0), 0x100, 16, "x"),
    };
    expect(pqx_epi_check_spans(w, 2, r_ov, 1) != nullptr, "written-read overlap refused");

    // Unaligned non-empty span refused, empty span accepted
    const PqxEpiSpan w_unaligned[1] = {
        pqx_epi_span(reinterpret_cast<const void*>(HI + 0x1008), 0x100, 16, "bad_align"),
    };
    expect(pqx_epi_check_spans(w_unaligned, 1, r, 0) != nullptr, "unaligned written span refused");
    const PqxEpiSpan w_empty[1] = { pqx_epi_span(nullptr, 0, 16, "empty") };
    expect(pqx_epi_check_spans(w_empty, 1, r, 2) == nullptr, "zero-byte null span accepted");

    // Address wrap refused
    const PqxEpiSpan w_wrap[1] = {
        pqx_epi_span(reinterpret_cast<const void*>(std::numeric_limits<uintptr_t>::max() - 15), 32, 1, "wrap"),
    };
    expect(pqx_epi_check_spans(w_wrap, 1, r, 0) != nullptr, "address wrap refused");

    std::printf("URTQ_EPI_SPANS cases=%d fail=%d\n", cases, fails);
    return fails == 0 ? 0 : 1;
}
'''

RING_CPU_HARNESS = r'''
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fcntl.h>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include "ring/ring_plan.h"

extern void (*pqx_ring_test_fault)(const char* point);

static int fails = 0, cases = 0;
static void expect(bool ok, const char* what)
{
    ++cases;
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++fails;
    }
}

static void print_hash_case(
    const char* name,
    const std::vector<int64_t>& ids,
    int64_t B,
    int64_t T,
    int64_t seq_len,
    const std::vector<int64_t>& mult,
    const std::vector<int64_t>& offsets,
    const std::vector<int64_t>& sizes,
    int64_t hpn,
    int64_t eos)
{
    const int64_t L = static_cast<int64_t>(mult.size());
    const int64_t H = (L - 1) * hpn;
    const int64_t N = B * seq_len * H;
    std::vector<int64_t> uids(static_cast<size_t>(N > 0 ? N : 1), -999);
    std::vector<int64_t> inv(static_cast<size_t>(N > 0 ? N : 1), -999);
    std::vector<int32_t> heads(static_cast<size_t>(N > 0 ? N : 1), -999);
    const int64_t U = pqx_ring_hash_core(
        ids.data(), B, T, seq_len, mult.data(), L, offsets.data(), sizes.data(), hpn, eos,
        uids.data(), inv.data(), heads.data());
    std::printf("CASE %s U=%lld\n", name, static_cast<long long>(U));
    std::printf("UIDS");
    for (int64_t i = 0; i < U; ++i) std::printf(" %lld", static_cast<long long>(uids[static_cast<size_t>(i)]));
    std::printf("\nHEADS");
    for (int64_t i = 0; i < U; ++i) std::printf(" %d", heads[static_cast<size_t>(i)]);
    std::printf("\nINV");
    for (int64_t i = 0; i < N; ++i) std::printf(" %lld", static_cast<long long>(inv[static_cast<size_t>(i)]));
    std::printf("\n");
}

struct Injected {};
static const char* fault_point = nullptr;
static int fault_after = 0;
static std::atomic<bool> hold_finish{false}, finishing{false};
static void inject(const char* point)
{
    if (hold_finish && std::strcmp(point, "finish") == 0) {
        finishing = true;
        while (hold_finish) std::this_thread::yield();
    }
    if (fault_point && std::strcmp(point, fault_point) == 0 && fault_after-- == 0) throw Injected{};
}
static long threads_before = 0;  // The main thread, and the thread of a sanitizer.
// join() returns before the kernel removes the thread from /proc/self/task, so the count gets two seconds to become `want`.
static bool pool_threads_are(long want)
{
    namespace fs = std::filesystem;
    const auto end = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while (std::distance(fs::directory_iterator("/proc/self/task"), fs::directory_iterator{}) - threads_before != want) {
        if (std::chrono::steady_clock::now() > end) return false;
        std::this_thread::yield();
    }
    return true;
}

static int run(int argc, char** argv)
{
    if (argc != 2) {
        std::fprintf(stderr, "usage: ring_cpu_test <data_file_path>\n");
        return 2;
    }

    // ---- Part 1: Deterministic hash cases (verified against Python oracle in driver)
    // Case A: Multi-batch with EOS at pos 0, prefix, middle, consecutive EOS, end
    print_hash_case(
        "multi_batch_eos",
        {
            2, 10, 20, 30, 2, 2, 40, 50, 60, 70, 2, 80,
            100, 101, 102, 2, 103, 104, 105, 106, 107, 108, 109, 110,
            5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
        },
        3, 12, 8,
        { 1000003LL, -7919LL, 6364136223846793005LL, -4294967291LL },
        { 0LL, 100LL, 200LL, 300LL, 400LL, 500LL },
        { 97LL, 89LL, 83LL, 79LL, 73LL, 71LL },
        2, 2);

    // Case B: INT64_MIN & negative floor-modulo boundary
    print_hash_case(
        "int64_min_floor_mod",
        {
            1LL, std::numeric_limits<int64_t>::min(), -1LL, -2LL,
        },
        1, 4, 4,
        { 1LL, -1LL, 3LL },
        { 10LL, 10LL },
        { 7LL, 2LL },
        1, 999999LL);

    // Case C: Overlapping head ranges (same row_id across different heads -> sorted by (row_id, head))
    print_hash_case(
        "overlapping_heads",
        { 7, 11, 13, 17, 19, 23 },
        2, 3, 3,
        { 17LL, 31LL, 53LL },
        { 0LL, 0LL, 0LL, 0LL },
        { 3LL, 3LL, 3LL, 3LL },
        2, 0LL);

    // Case D: Single-token decode fast path (B=1, seq_len=1, strictly disjoint ascending ranges)
    print_hash_case(
        "single_tok_fast_path",
        { 9, 2, 15, 25, 35, 45 },
        1, 6, 1,
        { 2654435761LL, -2246822519LL, 3266489917LL },
        { 1000LL, 2000LL, 3000LL, 4000LL },
        { 500LL, 500LL, 500LL, 500LL },
        2, 2LL);

    // Case E: Single-token decode general path (B=1, seq_len=1, non-ascending/overlapping offsets)
    print_hash_case(
        "single_tok_general_path",
        { 9, 2, 15, 25, 35, 45 },
        1, 6, 1,
        { 2654435761LL, -2246822519LL, 3266489917LL },
        { 4000LL, 2000LL, 2000LL, 1000LL },
        { 500LL, 500LL, 500LL, 500LL },
        2, 2LL);

    // Case F: Empty seq_len=0 and B=0
    print_hash_case("empty_seq", { 1, 2, 3 }, 1, 3, 0, { 1, 2 }, { 0 }, { 5 }, 1, 0);
    print_hash_case("empty_batch", { 1 }, 0, 3, 2, { 1, 2 }, { 0 }, { 5 }, 1, 0);

    // ---- Part 2: Coalesced POSIX pread gather (sync and async)
    const int64_t base_offset = 137;
    const int64_t row_bytes = 48;
    const int64_t num_rows = 200;
    const int64_t uid_base = 1000;

    std::vector<uint8_t> file_buf(static_cast<size_t>(base_offset + num_rows * row_bytes), 0xA5u);
    for (int64_t r = 0; r < num_rows; ++r) {
        uint8_t* p = file_buf.data() + base_offset + r * row_bytes;
        for (int64_t j = 0; j < row_bytes; ++j)
            p[j] = static_cast<uint8_t>(((r * 37 + j * 13) ^ 0x5A) & 0xFF);
    }

    const int fd = ::open(argv[1], O_CREAT | O_TRUNC | O_RDWR, 0600);
    expect(fd >= 0, "open temp gather file");
    if (fd >= 0) {
        size_t written = 0;
        while (written < file_buf.size()) {
            const ssize_t n = ::write(fd, file_buf.data() + written, file_buf.size() - written);
            if (n <= 0) break;
            written += static_cast<size_t>(n);
        }
        expect(written == file_buf.size(), "write full temp gather file");

        auto rows_match = [&](const std::vector<int64_t>& uids, const std::vector<uint8_t>& got) {
            for (size_t i = 0; i < uids.size(); ++i) {
                const uint8_t* ref = file_buf.data() + base_offset + (uids[i] - uid_base) * row_bytes;
                if (std::memcmp(got.data() + i * row_bytes, ref, row_bytes) != 0) return false;
            }
            return true;
        };
        auto check_rows = [&](const auto& uids, const auto& got, const char* label) {
            expect(rows_match(uids, got), label);
        };

        // The next cases run before the pool exists, so the thread count shows who read.
        std::vector<int64_t> apart = { 1190, 1100, 1050, 1000 };  // Four runs.
        std::vector<uint8_t> four(apart.size() * static_cast<size_t>(row_bytes), 0);
        const std::vector<uint8_t> untouched = four;
        std::shared_ptr<int> owner = std::make_shared<int>(0);
        auto start = [&](int64_t inline_runs) {
            std::string e;
            bool index = false;
            return pqx_ring_gather_start_core(fd, base_offset, row_bytes, apart.data(), static_cast<int64_t>(apart.size()), uid_base,
                                              num_rows, four.data(), owner, &e, &index, inline_runs);
        };
        auto refused = [&](const char* point, int after, const std::function<void()>& gather, const char* label) {
            fault_point = point;
            fault_after = after;
            bool thrown = false;
            try { gather(); } catch (const Injected&) { thrown = true; }
            fault_point = nullptr;
            expect(thrown && four == untouched && owner.use_count() == 1, label);
        };
        std::string fault_err;
        auto sync = [&]() {
            pqx_ring_gather_sync_core(fd, base_offset, row_bytes, apart.data(), static_cast<int64_t>(apart.size()), uid_base, four.data(), &fault_err);
        };
        pqx_ring_test_fault = inject;
        std::string first;  // A sanitizer starts its own thread with the first one.
        std::thread([&]() { first = std::filesystem::read_symlink("/proc/thread-self").filename(); }).join();
        while (std::filesystem::exists("/proc/self/task/" + first)) std::this_thread::yield();
        threads_before = std::distance(std::filesystem::directory_iterator("/proc/self/task"), std::filesystem::directory_iterator{});

        int64_t inline_handle = start(4);
        expect(pool_threads_are(0) && owner.use_count() == 2, "inline gather creates no pool thread and keeps its owner until wait");
        check_rows(apart, four, "inline gather is complete when start returns");
        expect(pqx_ring_gather_wait_core(inline_handle, &fault_err) && owner.use_count() == 1, "inline gather wait");
        expect(!pqx_ring_gather_wait_core(inline_handle, &fault_err)
                   && fault_err == "unknown, repeated or already completed gather handle", "a repeated handle is refused");
        expect(!pqx_ring_gather_wait_core(inline_handle + 1000, &fault_err) && !pqx_ring_gather_wait_core(-7, &fault_err),
               "a foreign handle is refused");
        std::fill(four.begin(), four.end(), uint8_t{0});

        refused("thread", 0, [&]() { start(3); }, "no pool thread starts: the gather is refused as a whole");
        expect(pool_threads_are(0), "no thread is left after the first thread failed to start");
        const char* depth_text = std::getenv("PQX_RING_IO_DEPTH");
        const int depth = depth_text ? std::atoi(depth_text) : 64;
        refused("thread", depth - 1, [&]() { start(3); }, "the last pool thread fails to start: the gather is refused as a whole");
        expect(pool_threads_are(0), "the started threads were stopped and joined");
        refused("thread", depth - 1, sync, "sync gather: a failed thread start leaves the destination untouched");
        refused("submit", 0, [&]() { start(3); }, "a failed submission is refused as a whole");
        refused("submit", 0, sync, "sync gather: a failed submission leaves the destination untouched");
        expect(pool_threads_are(depth), "the pool has PQX_RING_IO_DEPTH threads");
        std::printf("RING_IO_THREADS %d\n", depth);
        const int64_t pooled = start(3);
        expect(pooled == inline_handle + 1, "refused gathers consume no handles");
        expect(pqx_ring_gather_wait_core(pooled, &fault_err) && owner.use_count() == 1, "the pool works after every refused gather");
        check_rows(apart, four, "bytes after every refused gather");

        std::fflush(stdout);
        auto in_child = [](const char* label, bool normal_exit, auto test) {
            const pid_t pid = ::fork();
            if (pid == 0) {
                ::alarm(5);
                const int rc = test() ? 0 : 1;
                if (normal_exit) std::exit(rc);
                ::_exit(rc);
            }
            int status = -1;
            expect(pid > 0 && ::waitpid(pid, &status, 0) == pid && status == 0, label);
        };
        in_child("child refuses pool submission and exits", true, [&] {
            try { start(3); } catch (const std::runtime_error& e) {
                return std::strstr(e.what(), "forked process") != nullptr;
            }
            return false;
        });

        auto child_wait = [&](int64_t handle, const char* error, bool normal_exit, const char* label) {
            in_child(label, normal_exit, [&] {
                std::string e;
                std::shared_ptr<void> kept;
                const bool ok = pqx_ring_gather_wait_core(handle, &e, &kept);
                return kept == owner && (error ? !ok && e.find(error) != std::string::npos : ok);
            });
        };
        const int64_t complete = start(64);
        child_wait(complete, nullptr, false, "child takes completed inline handle");
        expect(pqx_ring_gather_wait_core(complete, &fault_err), "parent retains its inline handle");
        four = untouched;
        hold_finish = true;
        const int64_t pending = start(0);
        while (!finishing) std::this_thread::yield();  // A worker holds the batch mutex at fork.
        child_wait(pending, "forked process", true, "child refuses pending handle and calls exit");
        child_wait(pending, "forked process", false, "child refuses pending handle and calls _exit");
        hold_finish = false;
        expect(pqx_ring_gather_wait_core(pending, &fault_err) && owner.use_count() == 1, "parent drains after fork");
        check_rows(apart, four, "parent gather bytes after fork");

        for (int64_t i = 1; i <= 256; ++i) {
            four = untouched;
            std::atomic<bool> ready{false}, done{false};
            bool taken = false;
            std::string e;
            std::thread reader([&]() {
                do {
                    taken = pqx_ring_gather_wait_core(pending + i, &e);
                    ready = true;
                } while (!taken && !done);
            });
            while (!ready) std::this_thread::yield();
            const int64_t handle = start(i % 2 ? 64 : 0);
            const bool mine = pqx_ring_gather_wait_core(handle, &fault_err);
            done = true;
            reader.join();
            expect(handle == pending + i && mine != taken && owner.use_count() == 1, "exactly one waiter owns each gather");
            check_rows(apart, four, "gather bytes after competing waits");
        }

        std::vector<std::thread> callers;
        std::atomic<int> wrong{0};
        auto gather = [&](const std::vector<int64_t>& rows, std::vector<uint8_t>& got, int64_t inline_runs) {
            std::fill(got.begin(), got.end(), uint8_t{0});
            std::string e;
            const int64_t h = pqx_ring_gather_start_core(fd, base_offset, row_bytes, rows.data(), rows.size(),
                                                         uid_base, num_rows, got.data(), nullptr, &e, nullptr, inline_runs);
            return h > 0 && pqx_ring_gather_wait_core(h, &e) && rows_match(rows, got);
        };
        for (int c = 0; c < 8; ++c)
            callers.emplace_back([&, c]() {
                std::vector<int64_t> rows;
                for (int64_t r = 0; r < 20; ++r) rows.push_back(uid_base + (r * 7 + c * 3) % num_rows);
                std::vector<uint8_t> got(rows.size() * row_bytes);
                for (int i = 0; i < 50; ++i)
                    if (!gather(rows, got, i % 2 ? 0 : 64)) ++wrong;
            });
        for (auto& caller : callers) caller.join();
        expect(wrong == 0, "eight callers gather at the same time");

        // Fork while other threads add and take pooled handles.
        std::atomic<bool> stop{false};
        std::atomic<int> ready{0};
        callers.clear();
        for (int c = 0; c < 4; ++c)
            callers.emplace_back([&] {
                const std::vector<int64_t> rows = {1000, 1002, 1004, 1006, 1008, 1010, 1012, 1014};
                std::vector<uint8_t> got(rows.size() * row_bytes);
                for (bool first = true; !stop; first = false) {
                    if (!gather(rows, got, 0)) ++wrong;
                    if (first) ++ready;
                }
            });
        while (ready != 4) std::this_thread::yield();
        for (int i = 0; i < 16; ++i) {
            four = untouched;
            const int64_t h = start(0);
            in_child("child waits on parent handle during concurrent gathers", false, [&] {
                std::string e;
                std::shared_ptr<void> kept;
                const bool ok = pqx_ring_gather_wait_core(h, &e, &kept);
                return kept == owner && (ok ? rows_match(apart, four) : e.find("forked process") != std::string::npos);
            });
            expect(pqx_ring_gather_wait_core(h, &fault_err) && rows_match(apart, four), "parent drains during concurrent forks");
            in_child("child reads inline during concurrent gathers", false, [&] { return gather(apart, four, 64); });
        }
        stop = true;
        for (auto& caller : callers) caller.join();
        expect(wrong == 0, "pooled callers read exact bytes during forks");

        // Single coalesced ascending run
        const std::vector<int64_t> u1 = { 1010, 1011, 1012, 1013, 1014, 1015 };
        std::vector<uint8_t> out1(u1.size() * static_cast<size_t>(row_bytes), 0);
        std::string err;
        expect(pqx_ring_gather_sync_core(fd, base_offset, row_bytes, u1.data(), static_cast<int64_t>(u1.size()), uid_base, out1.data(), &err),
               "sync gather single contiguous run");
        check_rows(u1, out1, "sync gather single run bytes match");

        // Multi-run non-contiguous, descending, duplicate UIDs (exercises worker pool)
        std::vector<int64_t> u2;
        for (int64_t block = 190; block >= 0; block -= 10) {
            for (int64_t k = 0; k < 5; ++k) u2.push_back(uid_base + block + k);
        }
        u2.push_back(uid_base + 0);
        u2.push_back(uid_base + 199);
        std::vector<uint8_t> out2(u2.size() * static_cast<size_t>(row_bytes), 0);
        expect(pqx_ring_gather_sync_core(fd, base_offset, row_bytes, u2.data(), static_cast<int64_t>(u2.size()), uid_base, out2.data(), &err),
               "sync gather multi-run pool");
        check_rows(u2, out2, "sync gather multi-run bytes match");

        // Sync error paths: uid < uid_base, EOF past end, empty n=0
        const int64_t bad_lo = uid_base - 1;
        expect(!pqx_ring_gather_sync_core(fd, base_offset, row_bytes, &bad_lo, 1, uid_base, out1.data(), &err), "sync rejects uid < uid_base");
        const int64_t bad_eof = uid_base + num_rows;
        expect(!pqx_ring_gather_sync_core(fd, base_offset, row_bytes, &bad_eof, 1, uid_base, out1.data(), &err), "sync rejects EOF past file");
        expect(pqx_ring_gather_sync_core(fd, base_offset, row_bytes, nullptr, 0, uid_base, nullptr, &err), "sync accepts empty n_uids=0");

        // Async start + wait: concurrent overlapping handles + keepalive lifetime check
        std::atomic<int> alive_count{0};
        auto make_ka = [&]() -> std::shared_ptr<void> {
            alive_count.fetch_add(1);
            return std::shared_ptr<int>(new int(1), [&](int* p) {
                alive_count.fetch_sub(1);
                delete p;
            });
        };

        std::vector<uint8_t> aout1(u2.size() * static_cast<size_t>(row_bytes), 0);
        std::vector<uint8_t> aout2(u1.size() * static_cast<size_t>(row_bytes), 0);
        bool idx_err = false;
        const int64_t h1 = pqx_ring_gather_start_core(
            fd, base_offset, row_bytes, u2.data(), static_cast<int64_t>(u2.size()), uid_base, num_rows,
            aout1.data(), make_ka(), &err, &idx_err);
        const int64_t h2 = pqx_ring_gather_start_core(
            fd, base_offset, row_bytes, u1.data(), static_cast<int64_t>(u1.size()), uid_base, num_rows,
            aout2.data(), make_ka(), &err, &idx_err);
        expect(h1 > 0 && h2 > 0 && h1 != h2, "async start returns distinct positive handles");

        std::shared_ptr<void> ka2, ka1;
        expect(pqx_ring_gather_wait_core(h2, &err, &ka2), "async wait handle 2");
        expect(pqx_ring_gather_wait_core(h1, &err, &ka1), "async wait handle 1");
        expect(alive_count.load() == 2, "keepalive retained until caller releases");
        ka2.reset();
        ka1.reset();
        expect(alive_count.load() == 0, "keepalive destroyed cleanly on release");
        check_rows(u2, aout1, "async gather handle 1 bytes match");
        check_rows(u1, aout2, "async gather handle 2 bytes match");

        // Empty async start -> handle 0, wait(0) succeeds
        expect(pqx_ring_gather_start_core(fd, base_offset, row_bytes, nullptr, 0, uid_base, num_rows, nullptr, nullptr, &err, &idx_err) == 0,
               "async empty start returns 0");
        expect(pqx_ring_gather_wait_core(0, &err), "async wait(0) succeeds");

        // Async bounds errors must set index_err == true and return -1
        const int64_t oob_hi = uid_base + num_rows;
        idx_err = false;
        expect(pqx_ring_gather_start_core(fd, base_offset, row_bytes, &oob_hi, 1, uid_base, num_rows, aout2.data(), nullptr, &err, &idx_err) < 0 && idx_err,
               "async rejects uid == uid_base + num_rows with index_err");
        idx_err = false;
        expect(pqx_ring_gather_start_core(fd, base_offset, row_bytes, &bad_lo, 1, uid_base, num_rows, aout2.data(), nullptr, &err, &idx_err) < 0 && idx_err,
               "async rejects uid < uid_base with index_err");
        idx_err = false;
        expect(pqx_ring_gather_start_core(fd, base_offset, row_bytes, u1.data(), 1, uid_base, -1, aout2.data(), nullptr, &err, &idx_err) < 0 && idx_err,
               "async rejects negative num_rows with index_err");

        // Async EOF surfaced on wait (valid num_rows claim exceeds actual file size)
        const int64_t past_eof = uid_base + num_rows;
        idx_err = false;
        const int64_t h_eof = pqx_ring_gather_start_core(
            fd, base_offset, row_bytes, &past_eof, 1, uid_base, num_rows + 10, aout2.data(), nullptr, &err, &idx_err);
        expect(h_eof > 0 && !idx_err, "async EOF case passes range check");
        err.clear();
        expect(!pqx_ring_gather_wait_core(h_eof, &err) && err == "pread encountered unexpected EOF", "async wait surfaces EOF failure");
        const int64_t h_inline_eof = pqx_ring_gather_start_core(
            fd, base_offset, row_bytes, &past_eof, 1, uid_base, num_rows + 10, aout2.data(), owner, &err, &idx_err, 1);
        child_wait(h_inline_eof, "unexpected EOF", true, "child receives inline EOF");
        err.clear();
        expect(h_inline_eof > 0 && !pqx_ring_gather_wait_core(h_inline_eof, &err) && err == "pread encountered unexpected EOF",
               "an inline failure appears in wait");
        const int64_t h_bad_fd = pqx_ring_gather_start_core(
            -1, base_offset, row_bytes, u2.data(), 7, uid_base, num_rows, aout1.data(), nullptr, &err, &idx_err);
        expect(!pqx_ring_gather_wait_core(h_bad_fd, &err) && err.find("pread failed (errno=9)") == 0, "async wait names the errno");

        ::close(fd);
    }

    std::printf("RING_CPU_DONE cases=%d fail=%d\n", cases, fails);
    return fails == 0 ? 0 : 1;
}

int main(int argc, char** argv)
{
    try {
        return run(argc, argv);
    } catch (const std::invalid_argument& e) {
        std::fprintf(stderr, "refused: %s\n", e.what());
        return 3;
    }
}
'''


def _py_hash_oracle(ids_flat: list[int], B: int, T: int, seq_len: int, mult: list[int],
                    offsets: list[int], sizes: list[int], hpn: int, eos: int) -> tuple[list[int], list[int], list[int]]:
    """Independent pure-Python oracle matching PyTorch int64 wrapping + floor remainder + global unique."""
    L = len(mult)
    H = (L - 1) * hpn
    if B == 0 or seq_len == 0 or H == 0:
        return [], [], []

    def to_s64(x: int) -> int:
        x &= (1 << 64) - 1
        return x - (1 << 64) if x >= (1 << 63) else x

    pairs: list[tuple[int, int]] = []
    p_start = T - seq_len
    for b in range(B):
        row = ids_flat[b * T:(b + 1) * T]
        last_eos = -1
        for p in range(p_start):
            if row[p] == eos:
                last_eos = p
        for s_idx in range(seq_len):
            p = p_start + s_idx
            in_seg = p - last_eos - 1
            mixed = to_s64(row[p] * mult[0])
            for shift in range(1, L):
                tok = row[p - shift] if (p >= shift and in_seg >= shift) else eos
                mixed = to_s64(mixed ^ to_s64(tok * mult[shift]))
                for j in range(hpn):
                    h = (shift - 1) * hpn + j
                    # Python's % on positive divisor is exact floor remainder (same as PyTorch torch.remainder)
                    rem = mixed % sizes[h]
                    pairs.append((offsets[h] + rem, h))
            if row[p] == eos:
                last_eos = p

    uniq = sorted(set(pairs))
    idx_of = {pair: idx for idx, pair in enumerate(uniq)}
    uids = [p[0] for p in uniq]
    heads = [p[1] for p in uniq]
    inv = [idx_of[p] for p in pairs]
    return uids, heads, inv


def compile_and_run(root: Path, td: Path, name: str, sources: list[Path], flags: list[str], args: list[str] = ()) -> str:
    exe = td / name
    cmd = ["g++", *flags, *(str(s) for s in sources), "-o", str(exe)]
    cc = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    if cc.returncode != 0:
        raise RuntimeError(f"compile {name} failed:\n{cc.stderr[-2500:]}")
    run = subprocess.run([str(exe), *args], cwd=root, capture_output=True, text=True, timeout=120)
    if run.returncode != 0:
        raise RuntimeError(f"run {name} rc={run.returncode}:\nstdout:\n{run.stdout[-1500:]}\nstderr:\n{run.stderr[-1500:]}")
    return run.stdout


def parse_ring_cases(stdout: str) -> dict[str, tuple[list[int], list[int], list[int]]]:
    out = {}
    lines = stdout.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("CASE "):
            parts = lines[i].split()
            name = parts[1]
            uids = [int(x) for x in lines[i + 1].split()[1:]]
            heads = [int(x) for x in lines[i + 2].split()[1:]]
            inv = [int(x) for x in lines[i + 3].split()[1:]]
            out[name] = (uids, heads, inv)
            i += 4
        else:
            i += 1
    return out


def verify_ring_hash_oracle(stdout: str) -> None:
    got = parse_ring_cases(stdout)
    expected_specs = {
        "multi_batch_eos": (
            [2, 10, 20, 30, 2, 2, 40, 50, 60, 70, 2, 80,
             100, 101, 102, 2, 103, 104, 105, 106, 107, 108, 109, 110,
             5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5],
            3, 12, 8,
            [1000003, -7919, 6364136223846793005, -4294967291],
            [0, 100, 200, 300, 400, 500],
            [97, 89, 83, 79, 73, 71],
            2, 2,
        ),
        "int64_min_floor_mod": (
            [1, -(1 << 63), -1, -2],
            1, 4, 4,
            [1, -1, 3],
            [10, 10],
            [7, 2],
            1, 999999,
        ),
        "overlapping_heads": (
            [7, 11, 13, 17, 19, 23],
            2, 3, 3,
            [17, 31, 53],
            [0, 0, 0, 0],
            [3, 3, 3, 3],
            2, 0,
        ),
        "single_tok_fast_path": (
            [9, 2, 15, 25, 35, 45],
            1, 6, 1,
            [2654435761, -2246822519, 3266489917],
            [1000, 2000, 3000, 4000],
            [500, 500, 500, 500],
            2, 2,
        ),
        "single_tok_general_path": (
            [9, 2, 15, 25, 35, 45],
            1, 6, 1,
            [2654435761, -2246822519, 3266489917],
            [4000, 2000, 2000, 1000],
            [500, 500, 500, 500],
            2, 2,
        ),
        "empty_seq": ([1, 2, 3], 1, 3, 0, [1, 2], [0], [5], 1, 0),
        "empty_batch": ([1], 0, 3, 2, [1, 2], [0], [5], 1, 0),
    }
    assert set(got) == set(expected_specs), f"missing/extra cases: {sorted(got)} vs {sorted(expected_specs)}"
    for name, spec in expected_specs.items():
        want = _py_hash_oracle(*spec)
        if got[name] != want:
            raise AssertionError(f"ring hash mismatch on {name}:\n  got ={got[name]}\n  want={want}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT)
    root = ap.parse_args().root.resolve()
    csrc_inc = str(root / "csrc")

    failed = []
    with tempfile.TemporaryDirectory() as td_str:
        td = Path(td_str)
        bf16_src = td / "bf16_math_host.cpp"
        bf16_src.write_text(BF16_MATH_HARNESS, encoding="utf-8")
        epi_src = td / "urtq_epi_spans_host.cpp"
        epi_src.write_text(EPI_SPANS_HARNESS, encoding="utf-8")
        ring_src = td / "ring_cpu_host.cpp"
        ring_src.write_text(RING_CPU_HARNESS, encoding="utf-8")
        ring_data = td / "ring_gather.bin"

        suites = [
            ("urtq_guards", [root / "tests/urtq_guards_host.cpp"],
             ["-O3", "-std=c++17", "-DPQX_COMPAT_HOST_TEST", "-DPQX_BF16_HOST_TEST", "-I", csrc_inc], []),
            ("urtq_ring", [root / "tests/urtq_ring_host.cpp"],
             ["-O3", "-std=c++17", "-DPQX_COMPAT_HOST_TEST", "-I", csrc_inc], []),
            ("urtq_k4", [root / "tests/urtq_k4_host.cpp"],
             ["-O3", "-std=c++17", "-DPQX_COMPAT_HOST_TEST", "-I", csrc_inc], []),
            ("mxfp4", [root / "tests/mxfp4_host.cpp"],
             ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DPQX_COMPAT_HOST_TEST", "-I", csrc_inc], []),
            ("urtq_gfx11_wmma", [root / "tests/urtq_gfx11_wmma_host.cpp"],
             ["-O3", "-std=c++20", "-DPQX_COMPAT_HOST_TEST", "-DPQX_BF16_HOST_TEST", "-I", csrc_inc], []),
            ("native_fp_guards", [root / "tests/native_fp_guards_host.cpp"],
             ["-O3", "-std=c++17", "-I", csrc_inc], []),
            ("uva_gather_guards", [root / "tests/uva_gather_guards_host.cpp"],
             ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", csrc_inc], []),
            ("bf16_math", [bf16_src],
             ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DPQX_BF16_HOST_TEST", "-DPQX_COMPAT_HOST_TEST", "-I", csrc_inc], []),
            ("urtq_epi_spans", [epi_src],
             ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-I", csrc_inc], []),
            ("ring_cpu", [root / "csrc/ring/ring_cpu.cpp", ring_src],
             ["-O3", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-DPQX_RING_HOST_TEST", "-pthread", "-I", csrc_inc], [str(ring_data)]),
        ]

        for name, srcs, flags, args in suites:
            try:
                out = compile_and_run(root, td, name, srcs, flags, args)
                if name == "ring_cpu":
                    verify_ring_hash_oracle(out)
                    assert "RING_IO_THREADS 64\n" in out, "the default depth is not 64"
                    for depth in ("1", "8", "256", "0", "257", "8x", "", " 8", "+8", "-1", "18446744073709551624"):
                        run = subprocess.run([str(td / name), *args], capture_output=True, text=True, env={**os.environ, "PQX_RING_IO_DEPTH": depth})
                        want = ((0, f"RING_IO_THREADS {depth}\n", "") if depth in ("1", "8", "256") else
                                (3, "", "refused: PQX_RING_IO_DEPTH must be an integer in 1..256\n"))
                        assert (run.returncode, run.stderr) == (want[0], want[2]) and want[1] in run.stdout, \
                            f"PQX_RING_IO_DEPTH={depth!r}: rc={run.returncode} {run.stderr[-300:]}{run.stdout[-300:]}"
                summary = [ln for ln in out.splitlines() if ln.strip()][-1] if out.strip() else "ok"
                print(f"PASS {name} ({summary})")
            except Exception as exc:
                failed.append(name)
                print(f"FAIL {name}: {exc}")

    passed = len(suites) - len(failed)
    print(f"{passed} passed, {len(failed)} failed ({len(suites)} total)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
