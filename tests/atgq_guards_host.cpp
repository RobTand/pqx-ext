// SPDX-License-Identifier: MIT
// P0-4 (host build): the checked int64 layout of csrc/atgq/atgq_guards.h at the boundaries of R1, without allocating
// any operand: every accepted shape and row count has a finite layout whose launches fit, and every refused one names
// its rule before any launch. Build: g++ -O2 -std=c++17 -DPQX_COMPAT_HOST_TEST -DPQX_BF16_HOST_TEST -I csrc tests/atgq_guards_host.cpp
#include <cstdio>
#include <cstring>
#include "atgq/atgq_guards.h"

static int fails = 0;
static void expect(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}

static AtgqShape shape(int64_t K, int64_t N, int64_t k2, int leaves = 1, int num_su = 1)
{
    AtgqShape s;
    s.K = K;
    s.num_leaves = leaves;
    s.num_su = num_su;
    for (int i = 0; i < leaves; ++i) { s.n[i] = N; s.k2[i] = k2; }
    return s;
}

static bool refuses(const char* why, const char* rule) { return why && std::strstr(why, rule); }

// A layout fits its launches: grid.x and the 1-D launches below kAtgqGrid1D blocks, grid.y and grid.z below 65,536
static bool fits(const AtgqShape& s, int64_t M, const AtgqLayout& l)
{
    const int64_t groups = atgq_groups(s);
    return groups <= kAtgqGrid1D && l.ksplit >= 1 && l.ksplit <= kAtgqMaxSplit && l.total >= 0 &&
           (l.rows ? M <= kAtgqMGemv : (l.row_blocks >= 1 && l.bm * l.row_blocks >= M));
}

int main()
{
    AtgqLayout l;
    const char* why;
    const AtgqSlots s48 = atgq_slots_uniform(48, 2);   // 48 SMs, two blocks per SM
    // R1: K = 2,147,483,632, N = 16, k2 = 4 has 2,147,483,632 words: accepted, and every row count has a layout
    const AtgqShape big_k = shape(2147483632, 16, 4);
    expect(atgq_check_shape(big_k) == nullptr, "K 2147483632 N 16 k2 4 accepted (words fit int32)");
    for (int64_t M : {1, 8, 9, 64, 4096})
        expect(atgq_layout(big_k, M, s48, l) == nullptr && fits(big_k, M, l), "K 2147483632: layout of M fits its launches");
    // R2 P0-4: MMA row offset r * K crossing 2^31 halves must stay positive int64 (M = 9, K = 2^28, r = 8 -> 2^31)
    const AtgqShape r2_p04 = shape(268435456, 16, 6);
    expect(atgq_check_shape(r2_p04) == nullptr && atgq_layout(r2_p04, 9, s48, l) == nullptr && l.bm == 16 && fits(r2_p04, 9, l),
           "R2 P0-4: M 9 K 268435456 N 16 k2 6 accepted on atgq_mma_small");
    expect(atgq_a16_row_offset(7, 268435456) == 1879048192LL &&
           atgq_a16_row_offset(8, 268435456) == 2147483648LL &&
           atgq_a16_row_offset(15, 268435456) == 4026531840LL &&
           atgq_a16_row_offset(127, 2147483632) == 127LL * 2147483632LL,
           "R2 P0-4: atgq_a16_row_offset widens r * K past 2^31");
    expect(refuses(atgq_check_shape(shape(2147483648LL, 16, 4)), "K must be a positive multiple of 16 that fits int32"),
           "K 2^31 refused");
    expect(refuses(atgq_check_shape(shape(2147483632, 16, 5)), "a trellis word count must fit int32"), "K 2147483632 k2 5: words refused");
    // N whose 64-column groups exceed one launch; the sum of N must fit int32
    expect(refuses(atgq_check_shape(shape(16, 1LL << 30, 4)), "exceed one launch"), "N 2^30: groups refused");
    expect(refuses(atgq_check_shape(shape(16, 1LL << 29, 4, 4)), "the sum of N must fit int32"), "4 x N 2^29 refused");
    // rows: M = 2^31 refused; M * N past the reduce limit refused with its rule, by the query as by the launch layout
    const AtgqShape wide = shape(4096, 4096, 8);
    expect(refuses(atgq_layout(wide, 1LL << 31, s48, l), "M must be in [0, 2^31)"), "M 2^31 refused");
    expect(refuses(atgq_layout(wide, (1LL << 31) - 1, s48, l), "M * N is too large"), "M 2^31-1 x N 4096 refused");
    expect(atgq_workspace_bytes(wide, (1LL << 31) - 1, s48, &why) == -1 && refuses(why, "M * N is too large"),
           "workspace query refuses the same rows");
    // MMA: num_su * M must fit int32
    const AtgqShape four = shape(1024, 64, 8, 4, 4);
    expect(atgq_check_shape(four) == nullptr && refuses(atgq_layout(four, 1LL << 30, s48, l), "num_su * M must fit int32"),
           "num_su 4 x M 2^30 refused");
    // split-K without a byte floor (Amendment D): the narrow 5120 x 48 projection splits in both routes
    const AtgqShape narrow = shape(5120, 48, 12);
    expect(atgq_layout(narrow, 1, s48, l) == nullptr && l.ksplit > 1 && l.partials >= 0 && l.total > 0, "5120x48 GEMV M=1 splits");
    expect(atgq_layout(narrow, 16, s48, l) == nullptr && l.ksplit > 1 && l.total > 0, "5120x48 MMA M=16 splits");
    const AtgqShape control = shape(256, 16384, 8);
    expect(atgq_layout(control, 1, s48, l) == nullptr && l.ksplit == 1 && l.total == 0, "256x16384 M=1 (two waves) does not split");
    // wave tail: 40 groups over 96 slots (one 42 % wave) split to fill whole waves
    expect(atgq_layout(shape(9728, 2560, 8), 1, s48, l) == nullptr && l.ksplit == 12, "9728x2560 M=1: 12 slices, 5 full waves");
    expect(atgq_choose_split(1, 320, 96, 8) == 40 && atgq_choose_split(40, 152, 128, 8) == 16 &&
           atgq_choose_split(160, 160, 128, 8) == 4 && atgq_choose_split(256, 160, 128, 8) == 1, "choose_split values");
    // a saturated grid (two or more blocks per SM) keeps slices of 256 k tiles: a shallow K does not split
    expect(atgq_choose_split(160, 160, 128, 256) == 1 && atgq_choose_split(152, 160, 256, 256) == 1, "saturated grid");
    expect(atgq_choose_split(128, 1792, 384, 32) == 3, "GEMV 128 groups over 1792 k tiles splits");
    // both routes on a saturated grid split only a deep K: 70B down splits, 2560x9728 not
    const AtgqSlots s64 = atgq_slots_uniform(64, 6);
    expect(atgq_layout(shape(28672, 8192, 8), 1, s64, l) == nullptr && l.ksplit == 3, "28672x8192 M=1 (128 groups) splits in 3");
    expect(atgq_layout(shape(2560, 9728, 8), 1, s64, l) == nullptr && l.ksplit == 1, "2560x9728 M=1 (152 groups) does not split");
    for (const int64_t m : {16, 64})
    {
        expect(atgq_layout(shape(28672, 8192, 8), m, s48, l) == nullptr && l.ksplit == 3, "28672x8192 MMA (128 blocks on 96 slots) splits in 3");
        expect(atgq_layout(shape(2560, 9728, 8), m, s48, l) == nullptr && l.ksplit == 1, "2560x9728 MMA (152 blocks) does not split");
    }
    // the workspace query bounds every layout up to its rows (monotone) on narrow and wide shapes
    bool mono = true;
    for (const AtgqShape& s : {narrow, control, shape(2560, 9728, 6), shape(1024, 64, 4, 4, 2)})
    {
        int64_t prev = 0;
        for (int64_t rows = 0; rows <= 700; ++rows)
        {
            const int64_t w = atgq_workspace_bytes(s, rows, s48, &why);
            mono = mono && w >= prev && (rows == 0 || (atgq_layout(s, rows, s48, l) == nullptr && l.total <= w));
            prev = w;
        }
    }
    expect(mono, "workspace_bytes is monotone and bounds every layout up to its rows");
    std::printf("%s\n", fails ? "ATGQ_GUARDS_FAIL" : "ATGQ_GUARDS_PASS");
    return fails ? 1 : 0;
}
