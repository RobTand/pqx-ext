// SPDX-License-Identifier: MIT
// P0-4 (host build): the checked int64 layout of csrc/utq/utq_guards.h at the boundaries of R1, without allocating
// any operand: every accepted shape and row count has a finite layout whose launches fit, and every refused one names
// its rule before any launch. Build: g++ -O2 -std=c++17 -DPQX_COMPAT_HOST_TEST -DPQX_BF16_HOST_TEST -I csrc tests/utq_guards_host.cpp
#include <cstdio>
#include <cstring>
#include <utility>
#include "utq/utq_guards.h"

static int fails = 0;
static void expect(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}

static UtqShape shape(int64_t K, int64_t N, int64_t k2, int leaves = 1, int num_su = 1)
{
    UtqShape s;
    s.K = K;
    s.num_leaves = leaves;
    s.num_su = num_su;
    for (int i = 0; i < leaves; ++i) { s.n[i] = N; s.k2[i] = k2; }
    return s;
}

static bool refuses(const char* why, const char* rule) { return why && std::strstr(why, rule); }

// A layout fits its launches: grid.x and the 1-D launches below kUtqGrid1D blocks, grid.y and grid.z below 65,536
static bool fits(const UtqShape& s, int64_t M, const UtqLayout& l)
{
    const int64_t groups = utq_groups(s);
    return groups <= kUtqGrid1D && l.ksplit >= 1 && l.ksplit <= kUtqMaxSplit && l.total >= 0 &&
           (l.rows ? M <= kUtqMGemv : l.route >= kUtqRouteDense || (l.row_blocks >= 1 && l.bm * l.row_blocks >= M));
}

int main()
{
    UtqLayout l;
    const char* why;
    const UtqSlots s48 = utq_slots_uniform(48, 2);   // 48 SMs, two blocks per SM
    for (int64_t k2 = -1; k2 <= 18; ++k2)
        expect((utq_check_shape(shape(64, 64, k2)) == nullptr) == (k2 >= 2 && k2 <= 16 && k2 != 15), "k2 2..14 and 16 are the rates");
    // R1: K = 2,147,483,632, N = 16, k2 = 4 has 2,147,483,632 words: accepted, and every row count has a layout
    const UtqShape big_k = shape(2147483632, 16, 4);
    expect(utq_check_shape(big_k) == nullptr, "K 2147483632 N 16 k2 4 accepted (words fit int32)");
    for (int64_t M : {1, 8, 9, 64, 4096})
        expect(utq_layout(big_k, M, s48, l) == nullptr && fits(big_k, M, l), "K 2147483632: layout of M fits its launches");
    // R2 P0-4: MMA row offset r * K crossing 2^31 halves must stay positive int64 (M = 9, K = 2^28, r = 8 -> 2^31)
    const UtqShape r2_p04 = shape(268435456, 16, 6);
    expect(utq_check_shape(r2_p04) == nullptr && utq_layout(r2_p04, 9, s48, l) == nullptr && l.bm == 16 && fits(r2_p04, 9, l),
           "R2 P0-4: M 9 K 268435456 N 16 k2 6 accepted on utq_mma_small");
    expect(utq_a16_row_offset(7, 268435456) == 1879048192LL &&
           utq_a16_row_offset(8, 268435456) == 2147483648LL &&
           utq_a16_row_offset(15, 268435456) == 4026531840LL &&
           utq_a16_row_offset(127, 2147483632) == 127LL * 2147483632LL,
           "R2 P0-4: utq_a16_row_offset widens r * K past 2^31");
    expect(refuses(utq_check_shape(shape(2147483648LL, 16, 4)), "K must be a positive multiple of 16 that fits int32"),
           "K 2^31 refused");
    expect(refuses(utq_check_shape(shape(2147483632, 16, 5)), "a trellis word count must fit int32"), "K 2147483632 k2 5: words refused");
    // N whose 64-column groups exceed one launch; the sum of N must fit int32
    expect(refuses(utq_check_shape(shape(16, 1LL << 30, 4)), "exceed one launch"), "N 2^30: groups refused");
    expect(refuses(utq_check_shape(shape(16, 1LL << 29, 4, 4)), "the sum of N must fit int32"), "4 x N 2^29 refused");
    // rows: M = 2^31 refused; M * N past the reduce limit refused with its rule, by the query as by the launch layout
    const UtqShape wide = shape(4096, 4096, 8);
    expect(refuses(utq_layout(wide, 1LL << 31, s48, l), "M must be in [0, 2^31)"), "M 2^31 refused");
    expect(refuses(utq_layout(wide, (1LL << 31) - 1, s48, l), "M * N is too large"), "M 2^31-1 x N 4096 refused");
    expect(utq_workspace_bytes(wide, (1LL << 31) - 1, s48, &why) == -1 && refuses(why, "M * N is too large"),
           "workspace query refuses the same rows");
    // MMA: num_su * M must fit int32
    const UtqShape four = shape(1024, 64, 8, 4, 4);
    expect(utq_check_shape(four) == nullptr && refuses(utq_layout(four, 1LL << 30, s48, l), "num_su * M must fit int32"),
           "num_su 4 x M 2^30 refused");
    // the route of a row count on both targets (including RDNA 3 / 3.5 via utq_target_is_hip), and the parts each route has
    const UtqSlots r32 = utq_slots_uniform(32, 2, kUtqTargetGfx1201);
    const UtqSlots r1151 = utq_slots_uniform(20, 2, kUtqTargetGfx1151);
    const UtqSlots r1100 = utq_slots_uniform(48, 2, kUtqTargetGfx1100);
    const auto route = [&](const UtqSlots& t, int64_t K, int64_t M) { UtqLayout r; utq_layout(shape(K, 2560, 8), M, t, r); return r.route * 10 + r.tile; };
    const int tile = 10 * kUtqRouteTile, dense = 10 * kUtqRouteDense, blas = 10 * kUtqRouteBlas;
    expect(route(s48, 2560, 16) / 10 == kUtqRouteSmall && route(s48, 2560, 17) == tile && route(s48, 2560, 33) == tile + 1 &&
           route(s48, 2560, 65) == tile + 2 && route(s48, 2560, 160) == tile + 1 && route(s48, 2560, 256) == tile + 2 && route(s48, 2560, 384) == tile + 2 &&
           route(s48, 2560, 385) == tile + 3 && route(s48, 2560, 2560) == tile + 3 && route(s48, 2560, 2561) / 10 * 10 == dense &&
           route(s48, 9728, 4096) == tile + 3 && route(s48, 128, 256) == tile + 2 && route(s48, 128, 257) / 10 * 10 == dense,
           "sm_121a routes: tiles while M <= K, then dequant-once");
    expect(route(r32, 9728, 32) == tile && route(r32, 9728, 128) == tile + 2 && route(r32, 9728, 256) == tile + 3 &&
           route(r32, 9728, 384) == tile + 2 && route(r32, 9728, 512) == tile + 3 && route(r32, 9728, 513) / 10 * 10 == blas &&
           route(r1151, 9728, 512) == tile + 3 && route(r1151, 9728, 513) / 10 * 10 == blas &&
           route(r1100, 9728, 512) == tile + 3 && route(r1100, 9728, 513) / 10 * 10 == blas,
           "HIP (gfx1201/gfx1151/gfx1100) routes: tiles to 512 rows, then hipBLASLt");
    expect(utq_layout(shape(4096, 2560, 8), 32, s48, l) == nullptr && l.a16 == 0 && utq_layout(shape(4096, 2560, 8), 64, s48, l) == nullptr &&
           l.partials - l.a16 == utq_align(64 * 4224 * 2), "17 to 32 rows: no a16; K 4096: a16 rows of 4,224");
    // fused tile splits: 5 loaded CU pairs on gfx1201, one wave on sm_121a; none past two fills, or past one but for a very deep K
    expect(utq_tile_split(20, 256, 96, 96) == 4 && utq_tile_split(48, 160, 96, 96) == 2 && utq_tile_split(40, 608, 48, 48) == 1 &&
           utq_tile_split(20, 256, 32, 160) == 8 && utq_tile_split(48, 160, 32, 160) == 2 && utq_tile_split(152, 160, 32, 160) == 1 &&
           utq_tile_split(192, 100000, 96, 96) == 1, "tile_split values");
    // split-K without a byte floor (Amendment D): the narrow 5120 x 48 projection splits in both routes
    const UtqShape narrow = shape(5120, 48, 12);
    expect(utq_layout(narrow, 1, s48, l) == nullptr && l.ksplit > 1 && l.partials >= 0 && l.total > 0, "5120x48 GEMV M=1 splits");
    expect(utq_layout(narrow, 16, s48, l) == nullptr && l.ksplit > 1 && l.total > 0, "5120x48 MMA M=16 splits");
    const UtqShape control = shape(256, 16384, 8);
    expect(utq_layout(control, 1, s48, l) == nullptr && l.ksplit == 1 && l.total == 0, "256x16384 M=1 (two waves) does not split");
    // wave tail & calibrated cost model: underfilled projections split to fill waves without pathological oversplitting
    expect(utq_layout(shape(9728, 2560, 8), 1, s48, l) == nullptr && l.ksplit >= 2 && l.ksplit <= 6,
           "9728x2560 M=1: wave-tail splits cleanly without oversplitting");
    expect(utq_choose_split(1, 320, 96, 8) >= 8 && utq_choose_split(1, 320, 96, 8) <= 40 &&
           utq_choose_split(40, 152, 128, 8) >= 2 && utq_choose_split(40, 152, 128, 8) <= 8 &&
           utq_choose_split(160, 160, 128, 8) <= 2 && utq_choose_split(256, 160, 128, 8) == 1,
           "choose_split calibrated values");
    // anti-oversplit guards on high-SM CUDA (RTX 3080 sm_86) and RDNA4 (RX 9070 XT gfx1201)
    expect(utq_choose_split(104, 1248, 272, 32, kUtqTargetSm86) >= 2 &&
           utq_choose_split(104, 1248, 272, 32, kUtqTargetSm86) <= 8,
           "sm_86 down_proj (104 blocks, 1248 k-tiles, 272 slots) avoids ks=34 oversplit");
    expect(utq_choose_split(32, 256, 128, 32, kUtqTargetGfx1201) >= 2 &&
           utq_choose_split(32, 256, 128, 32, kUtqTargetGfx1201) <= 4,
           "gfx1201 gdn_out (32 blocks, 256 k-tiles, 128 slots) avoids ks=8..32 oversplit");
    // a saturated grid (two or more blocks per SM) keeps slices of 256 k tiles: a shallow K does not split
    expect(utq_choose_split(160, 160, 128, 256) == 1 && utq_choose_split(152, 160, 256, 256) == 1, "saturated grid");
    expect(utq_choose_split(128, 1792, 384, 32) == 3, "GEMV 128 groups over 1792 k tiles splits");
    // both routes on a saturated grid split only a deep K: 70B down splits, 2560x9728 not
    const UtqSlots s64 = utq_slots_uniform(64, 4);
    expect(utq_layout(shape(28672, 8192, 8), 1, s64, l) == nullptr && l.ksplit >= 2 && l.ksplit <= 4,
           "28672x8192 M=1 (128 groups, 256 slots) splits cleanly");
    expect(utq_layout(shape(2560, 9728, 8), 1, s64, l) == nullptr && l.ksplit == 1, "2560x9728 M=1 (152 groups, 256 slots) does not split");
    // Saturated-grid GEMV guard: groups >= gslots uses kUtqSliceTilesSat (256), preventing M=4/8 oversplits on sm_121a
    {
        UtqSlots s121{};
        s121.sms = 48; s121.target = kUtqTargetSm121a;
        s121.gemv[0] = 192; s121.gemv[1] = 144; s121.gemv[2] = 96; s121.gemv[3] = 96; s121.small = 96;
        const UtqSlots r32_occ8 = utq_slots_uniform(32, 8, kUtqTargetGfx1201);
        const bool sat_ok =
            utq_layout(shape(4096, 6656, 5), 1, s121, l) == nullptr && l.ksplit >= 2 &&
            utq_layout(shape(4096, 6656, 5), 4, s121, l) == nullptr && l.ksplit == 1 &&
            utq_layout(shape(4096, 6656, 5), 8, s121, l) == nullptr && l.ksplit == 1 &&
            utq_layout(shape(19968, 6656, 5), 4, s121, l) == nullptr && l.ksplit == 4 &&
            utq_layout(shape(19968, 6656, 5), 1, r32_occ8, l) == nullptr && l.ksplit == 2;
        expect(sat_ok, "saturated-grid GEMV guard prevents M=4/8 oversplits on sm_121a and keeps gfx1201 down_proj ks=2");
    }
    for (const int64_t m : {16, 64})
    {
        expect(utq_layout(shape(28672, 8192, 8), m, s48, l) == nullptr && l.ksplit >= 2 && l.ksplit <= 4,
               "28672x8192 MMA (128 blocks on 96 slots) splits cleanly");
        expect(utq_layout(shape(2560, 9728, 8), m, s48, l) == nullptr && l.ksplit == 1, "2560x9728 MMA (152 blocks) does not split");
    }
    // the workspace query bounds every layout up to its rows (monotone) on narrow and wide shapes
    bool mono = true;
    for (const UtqSlots& t : {s48, r32, r1151})
        for (const UtqShape& s : {narrow, control, shape(2560, 9728, 6), shape(1024, 64, 4, 4, 2)})
        {
            int64_t prev = 0;
            for (int64_t rows = 0; rows <= 5200; rows += rows < 700 ? 1 : 37)
            {
                const int64_t w = utq_workspace_bytes(s, rows, t, &why);
                mono = mono && w >= prev && (rows == 0 || (utq_layout(s, rows, t, l) == nullptr && l.total <= w));
                prev = w;
            }
        }
    expect(mono, "workspace_bytes is monotone and bounds every layout up to its rows");
    // Stage B: split_cols preserves whole-plan tile split-K factor on A16 sub-plans while sizing partials to sub-plan width
    {
        const UtqShape whole_s = shape(4096, 64, 8, 2, 2);
        const UtqShape sub_s = shape(4096, 64, 8, 1, 1);
        const int64_t whole_tc = utq_tile_cols(whole_s);
        UtqLayout lw, ls;
        const bool ok_sc =
            utq_layout(whole_s, 400, s48, lw) == nullptr &&
            utq_layout(sub_s, 400, s48, ls, whole_tc) == nullptr &&
            lw.route == kUtqRouteTile && ls.route == kUtqRouteTile &&
            ls.ksplit == lw.ksplit && ls.ksplit > 1 &&
            (ls.total - ls.partials) == utq_align(static_cast<int64_t>(ls.ksplit) * 400 * 64 * 4) &&
            utq_workspace_bytes(sub_s, 512, s48, &why, whole_tc) >= ls.total && why == nullptr;
        expect(ok_sc, "Stage B: split_cols keeps whole-plan ksplit and exact sub-plan partials size");
    }
    // R1 P0-1: the dequant-once workspace must bound every contiguous su_idx span even when n_total crosses kUtqDenseWCapBytes
    {
        UtqShape p01{};
        p01.K = 4096;
        p01.num_leaves = 2;
        p01.num_su = 2;
        p01.n[0] = 6144; p01.k2[0] = 8;
        p01.n[1] = 16;   p01.k2[1] = 8;
        const int64_t lda = utq_lda(p01.K);
        bool p01_ok = utq_check_shape(p01) == nullptr;
        for (const auto& [t, M] : {std::make_pair(s48, 4097), std::make_pair(r32, 513), std::make_pair(r32, 1024), std::make_pair(r32, 4096)})
        {
            p01_ok = p01_ok && utq_layout(p01, M, t, l) == nullptr && l.route >= kUtqRouteDense;
            const bool b = l.route == kUtqRouteBlas;
            const int64_t w_cap = (b ? l.c32 : l.total) - l.w16, c_cap = l.blas_ws - l.c32;
            p01_ok = p01_ok && (!b || l.total - l.blas_ws >= kUtqBlasWsBytes);
            for (int64_t n_span : {16LL, 256LL, 3088LL, 6144LL, 6160LL})
            {
                int64_t ns = 0, ms = 0;
                utq_dense_strips(M, p01.K, n_span, ns, ms);
                p01_ok = p01_ok && utq_align(ns * lda * 2) <= w_cap && (!b || utq_align(ms * ns * 4) <= c_cap);
            }
        }
        expect(p01_ok, "R1 P0-1: dequant-once workspace bounds every su_idx span across the 48 MiB W16 cap");
    }
    // WS-13: fail-closed CUDA target matching across Ampere/Ada/Hopper/Blackwell + native cubin provenance + target code mapping
    {
        auto eq = [](const char* a, const char* b) { return a && b && std::strcmp(a, b) == 0; };
        const char* all_cubins = "sm_80:sm_86:sm_89:sm_90:sm_120:sm_121a";
        const bool pos_ok =
            eq(utq_cuda_target_name(8, 0, 80, all_cubins), "sm_80") &&
            eq(utq_cuda_target_name(8, 6, 86, all_cubins), "sm_86") &&
            eq(utq_cuda_target_name(8, 9, 89, all_cubins), "sm_89") &&
            eq(utq_cuda_target_name(9, 0, 90, all_cubins), "sm_90") &&
            eq(utq_cuda_target_name(12, 0, 120, all_cubins), "sm_120") &&
            eq(utq_cuda_target_name(12, 1, 121, all_cubins), "sm_121a") &&
            eq(utq_cuda_target_name(8, 6, 86, "sm_86"), "sm_86") &&
            eq(utq_cuda_target_name(12, 1, 121, "sm_121a"), "sm_121a");
        const bool neg_ok =
            eq(utq_cuda_target_name(7, 5, 75, "sm_75"), "") &&          // Turing unsupported even if listed
            eq(utq_cuda_target_name(8, 7, 87, "sm_87"), "") &&          // Orin unlisted even if listed
            eq(utq_cuda_target_name(10, 0, 100, "sm_100"), "") &&       // sm_100 unlisted
            eq(utq_cuda_target_name(8, 6, 80, all_cubins), "") &&       // binary mismatch
            eq(utq_cuda_target_name(8, 9, 86, all_cubins), "") &&       // binary mismatch
            eq(utq_cuda_target_name(12, 1, 120, all_cubins), "") &&     // sm_120 binary on sm_121 device
            eq(utq_cuda_target_name(12, 0, 121, all_cubins), "") &&     // sm_121 binary on sm_120 device
            eq(utq_cuda_target_name(8, 6, 0, all_cubins), "") &&        // no binary
            eq(utq_cuda_target_name(12, 1, 121, "sm_121"), "") &&       // plain sm_121 (missing 'a' suffix) refused!
            eq(utq_cuda_target_name(12, 1, 121, "sm_80,sm_121"), "") && // plain sm_121 in list refused!
            eq(utq_cuda_target_name(8, 6, 86, "sm_80"), "") &&          // PTX JIT fallback (binaryVersion=86 without sm_86 cubin) refused!
            eq(utq_cuda_target_name(8, 6, 86, ""), "") &&               // empty cubin inventory refused!
            eq(utq_cuda_target_name(8, 6, 86, nullptr), "") &&          // null cubin inventory refused!
            eq(utq_cuda_target_name(8, 0, 80, "sm_800"), "") &&         // substring trap refused!
            eq(utq_cuda_target_name(12, 1, 121, "sm_121aa"), "") &&     // substring trap refused!
            eq(utq_cuda_target_name(8, 6, 86, "xsm_86"), "");           // prefix trap refused!
        const bool code_ok =
            utq_target_code(nullptr) == kUtqTargetNone &&
            utq_target_code("") == kUtqTargetNone &&
            utq_target_code("sm_75") == kUtqTargetNone &&
            utq_target_code("sm_121") == kUtqTargetNone &&
            utq_target_code("sm_121a") == kUtqTargetSm121a &&
            utq_target_code("gfx1201") == kUtqTargetGfx1201 &&
            utq_target_code("sm_80") == kUtqTargetSm80 &&
            utq_target_code("sm_86") == kUtqTargetSm86 &&
            utq_target_code("sm_89") == kUtqTargetSm89 &&
            utq_target_code("sm_90") == kUtqTargetSm90 &&
            utq_target_code("sm_120") == kUtqTargetSm120 &&
            utq_target_code("gfx1151") == kUtqTargetGfx1151 && kUtqTargetGfx1151 == 8 &&
            utq_target_code("gfx1100") == kUtqTargetGfx1100 && kUtqTargetGfx1100 == 9;
        expect(pos_ok && neg_ok && code_ok, "WS-13: utq_cuda_target_name and utq_target_code fail closed across targets and cubin inventory");
    }
    std::printf("%s\n", fails ? "UTQ_GUARDS_FAIL" : "UTQ_GUARDS_PASS");
    return fails ? 1 : 0;
}
