// SPDX-License-Identifier: MIT
// P0-4 (host build): the checked int64 layout of csrc/urtq/urtq_guards.h at the boundaries of R1, without allocating
// any operand: every accepted shape and row count has a finite layout whose launches fit, and every refused one names
// its rule before any launch. Build: g++ -O2 -std=c++17 -DPQX_COMPAT_HOST_TEST -DPQX_BF16_HOST_TEST -I csrc tests/urtq_guards_host.cpp
#include <cstdio>
#include <cstring>
#include <utility>
#include "pqx_bf16_math.cuh"
#include "urtq/urtq_guards.h"

static int fails = 0;
static void expect(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    fails += !ok;
}

static UrtqShape shape(int64_t K, int64_t N, int64_t k2, int leaves = 1, int num_su = 1)
{
    UrtqShape s;
    s.K = K;
    s.num_leaves = leaves;
    s.num_su = num_su;
    for (int i = 0; i < leaves; ++i) { s.n[i] = N; s.k4[i] = urtq_valid_k2(k2) ? 2 * k2 : 0; }
    return s;
}

static bool refuses(const char* why, const char* rule) { return why && std::strstr(why, rule); }

// A layout fits its launches: grid.x and the 1-D launches below kUrtqGrid1D blocks, grid.y and grid.z below 65,536
static bool fits(const UrtqShape& s, int64_t M, const UrtqLayout& l)
{
    const int64_t groups = urtq_groups(s);
    return groups <= kUrtqGrid1D && l.ksplit >= 1 && l.ksplit <= kUrtqMaxSplit && l.total >= 0 &&
           (l.rows ? M <= kUrtqMGemv : l.route >= kUrtqRouteDense || (l.row_blocks >= 1 && l.bm * l.row_blocks >= M));
}

static void moe_rules()
{
    struct { int64_t rows, local; bool legacy, reference; } t[] = {                      // 384 global experts, topk 6
        {8, 384, false, false}, {8, 1, false, false}, {128, 384, false, false}, {129, 384, false, false}, {192, 384, false, false},
        {193, 384, false, true}, {256, 384, false, true}, {257, 384, true, true}, {128, 192, false, false}, {129, 192, true, false},
        {192, 192, true, false}, {193, 192, true, true}, {256, 192, true, true}, {257, 192, true, true}};
    for (const auto& c : t)
        expect(urtq_moe_h16(c.rows, 6, c.local, 384, false) == c.legacy && urtq_moe_h16(c.rows, 6, c.local, 384, true) == c.reference,
               "H16: 4 slots per local expert without reference boundaries, 3 per global expert with them");
    int mode = -1;
    expect(!urtq_moe_reference(false, true, false, mode) && mode == 0 && !urtq_moe_reference(true, true, true, mode) && mode == 1 &&
           !urtq_moe_reference(true, false, true, mode) && mode == 2, "reference modes 0, 1 and 2");
    mode = -1;
    expect(refuses(urtq_moe_reference(false, false, true, mode), "needs reference=True") &&
           refuses(urtq_moe_reference(true, true, false, mode), "need silu") && mode == -1, "refused reference options set no mode");
    // Two rank parts 1 + 2^-9 and -1 of one expert output: a BF16 cast of each part loses the sum
    const float a = 1.0f + 0x1p-9f, w = 0.75f;
    expect(pqx_moe_term(1, w, a) + pqx_moe_term(1, w, -1.0f) == 0.0f && pqx_moe_term(2, w, a) + pqx_moe_term(2, w, -1.0f) == 0x1p-9f,
           "cancellation: mode 1 rounds each term, mode 2 none");
    expect(pqx_moe_term(0, w, a) == w * a && pqx_moe_term(1, w, a) == 1.0f && pqx_moe_term(2, w, a) == a, "only mode 0 applies w after down");
    // g 20 has silu 20 without a clamp. The clamp acts above on the gate and on both sides of up
    const float g = 20.0f + 0x1p-6f, u = 1.0f + 0x1p-9f;
    expect(pqx_moe_slot_act(0, g, u, 0.0f, w) == g * u && pqx_moe_slot_act(1, g, u, 0.0f, w) == 15.0f && pqx_moe_slot_act(2, g, u, 0.0f, w) == 15.0f,
           "modes 1 and 2 round gate and up to BF16; mode 0 leaves w to the term");
    // SiLU(20) = 20. Adjacent BF16 values here differ by 1/8.
    const auto rounded = [](float weight, float want) {
        return want != weight * 20.0f && pqx_moe_slot_act(0, 20.0f, 1.0f, 0.0f, weight) == 20.0f &&
               pqx_moe_slot_act(1, 20.0f, 1.0f, 0.0f, weight) == want && pqx_moe_slot_act(2, 20.0f, 1.0f, 0.0f, weight) == want;
    };
    expect(rounded(1.0f + 0x1p-9f, 20.0f), "weighted activation 20.0390625 rounds down to BF16");
    expect(rounded(1.0f + 0x1p-8f, 20.125f), "weighted activation 20.078125 rounds up to BF16");
    expect(rounded(1.0f + 0x1p-6f, 20.25f), "weighted activation 20.3125 rounds down to even");
    expect(rounded(1.0f - 0x1p-6f, 19.75f), "weighted activation 19.6875 rounds up to even");
    expect(pqx_moe_slot_act(1, -20.0f, 1.0f, 10.0f, 1.0f) == pqx_moe_slot_act(1, -20.0f, 1.0f, 0.0f, 1.0f) &&
           pqx_moe_slot_act(1, 20.0f, 1.0f, 10.0f, 1.0f) == pqx_moe_slot_act(1, 10.0f, 1.0f, 0.0f, 1.0f) &&
           pqx_moe_slot_act(1, 20.0f, -30.0f, 10.0f, 1.0f) == -pqx_moe_slot_act(1, 20.0f, 10.0f, 10.0f, 1.0f), "the gate clamp is one-sided");
}

// Independent byte counts in units of 256 B. Gate and up may extend past both y and the down operand.
static bool moe_offsets(const UrtqMoeShape& s, int64_t m, int64_t cap, const UrtqMoeLayout& l)
{
    if (!m) return !l.pass && !l.total && !l.S;
    const int64_t p = m < cap ? m : cap, slots = p * s.topk;
    const int64_t ia = (s.I + 127) / 128, hp = (s.H + 127) / 128;
    const int64_t sorted = (s.E + 64) / 64, ex = sorted + (slots + 63) / 64, act = ex + (slots + 31) / 32;
    const int64_t y = act + 2 * slots * ia, down = y + (slots * s.H + 63) / 64;
    const bool h16 = m > 8 && m * s.topk > (s.reference ? 3 * s.global_E : 4 * s.E);
    const int64_t gu_end = y + hp * (s.shared_su_mode == 2 ? p : slots * (s.shared_su_mode ? 1 : s.R - 1));
    const int64_t dn_end = down + slots * ia;
    return l.pass == p && l.S == slots && l.h16 == h16 && l.off == 0 && l.sorted == sorted * 256 &&
           l.ex == ex * 256 && l.act == act * 256 && l.y == y * 256 && l.a16 == down * 256 &&
           l.total == 256 * (!h16 ? down : gu_end > dn_end ? gu_end : dn_end);
}

static bool moe_matrix(const UrtqMoeShape& s)
{
    UrtqMoeLayout l;
    const char* why;
    int64_t prev = 0;
    for (int64_t m = 0; m <= 8193; ++m)
    {
        const int64_t bytes = urtq_moe_workspace_bytes(s, m, &why);
        if (why || bytes < prev || urtq_moe_layout(s, m, 2048, l) || l.total != bytes || !moe_offsets(s, m, 2048, l)) return false;
        if (m <= 2048 && (urtq_moe_choose_pass(s, m, bytes, l) || l.pass != m)) return false;
        prev = bytes;
    }
    for (int64_t m : {1, 511, 512, 513, 1024, 1025, 2048, 2049, 4095, 4096, 4097, 8192, 8193})
        for (int64_t cap : {512, 700, 1024, 2048, 4096})
        {
            if (urtq_moe_layout(s, m, cap, l) || !moe_offsets(s, m, cap, l)) return false;
            const int64_t bytes = l.total, passes = 1 + (m - 1) / cap;
            if (cap == 512 && !urtq_moe_choose_pass(s, m, bytes - 1, l)) return false;
            if (urtq_moe_choose_pass(s, m, bytes, l) || l.total > bytes || !moe_offsets(s, m, l.pass, l) ||
                l.pass * passes < m || (l.pass - 1) * passes >= m || l.pass * (passes - 1) >= m) return false;
        }
    const int64_t limit = kUrtqI32Max / s.topk;
    return urtq_moe_workspace_bytes(s, limit, &why) > 0 && !why &&
           urtq_moe_workspace_bytes(s, limit + 1, &why) == -1 && refuses(why, "topk") &&
           urtq_moe_choose_pass(s, -1, 0, l) && urtq_moe_layout(s, 1, 0, l) && urtq_moe_layout(s, 1, 4097, l) &&
           !urtq_moe_choose_pass(s, 8192, INT64_MAX, l) && l.pass == 4096;
}

constexpr UrtqMoeShape qwen{2048, 512, 8, 256, 256, 3, 0, false};

static void moe_workspace()
{
    static_assert(kUrtqMoeMinPassRows == 512 && kUrtqMoePassRows == 2048 && kUrtqMoeMaxPassRows == 4096);
    const UrtqMoeShape cases[] = {qwen, {7168, 2048, 6, 384, 384, 3, 0, false}, {7168, 2048, 6, 192, 384, 3, 0, true},
        {2048, 1792, 4, 32, 32, 3, 0, false}, {256, 512, 4, 32, 32, 2, 0, false}, {192, 192, 4, 32, 32, 3, 0, false},
        {16, 16, 4, 16, 16, 3, 0, false}, {16, 16, 1, 1024, 1024, 3, 0, false}, {16, 16, 1, 128, 1024, 3, 0, true}};
    for (auto s : cases)
    {
        bool ok = true;
        for (s.shared_su_mode = 0; s.shared_su_mode <= 2; ++s.shared_su_mode) ok &= moe_matrix(s);
        std::printf("MoE H=%lld I=%lld topk=%lld E=%lld/%lld R=%lld reference=%d ", (long long)s.H, (long long)s.I,
                    (long long)s.topk, (long long)s.E, (long long)s.global_E, (long long)s.R, s.reference);
        expect(ok, "offsets, monotonicity, minimum buffer, balanced passes and upgrades");
    }
    UrtqMoeLayout l;
    auto s = qwen;
    s.topk = 0;
    expect(urtq_moe_layout(s, 1, 512, l), "refuse zero topk before division");
    s = {kUrtqI32Max - 255, 16, 32, 1024, INT64_MAX, 3, 0, true};
    expect(!urtq_moe_layout(s, kUrtqI32Max / 32, 4096, l) && !l.h16 && l.total > kUrtqI32Max,
           "wide operands and a large global count do not wrap");
    s.reference = false;
    expect(!urtq_moe_layout(s, kUrtqI32Max / 32, 4096, l) && l.h16 && l.total > l.a16, "H16 bytes at the largest pass and topk");
    s.H = INT64_MAX;
    expect(urtq_moe_layout(s, 1, 512, l), "refuse H before padding can overflow");
}

static void qkv_workspace()
{
    // Qwen4-35B-A3B, three distinct su. The CUDA A16 query at 4096 rows reproduces #25.
    const UrtqShape s{2048, {8192, 512, 512}, {16, 16, 16}, 3, 3};
    const int ids[] = {0, 1, 2};
    UrtqLeaf leaf[3]{};
    leaf[1].su_idx = 1;
    leaf[2].su_idx = 2;
    const struct { int target, m, a16, fp8, i8, four; } cases[] = {
        {kUrtqTargetSm121a, 2048, 26763264, 31481856, 32071936, 13000704},
        {kUrtqTargetSm121a, 4096, 93634560, 44089344, 45269248, 15384576},
        {kUrtqTargetGfx1201, 2048, 142368768, 31481856, 32071936, 16343296},
        {kUrtqTargetGfx1201, 4096, 169132032, 44089344, 45269248, 23249152}};
    for (const auto& c : cases)
    {
        const bool hip = c.target == kUrtqTargetGfx1201;
        const auto slots = urtq_slots_uniform(hip ? 32 : 48, 2, c.target);
        const int four = hip ? kActInt4 : kActNvfp4;
        const char* why;
        const int64_t moe = urtq_moe_workspace_bytes(qwen, c.m, &why);
        int64_t a16 = -1, low;
        expect(!why && moe == 184747264 && !urtq_linear_workspace_bytes(s, slots, leaf, nullptr, 0, c.m, -1, a16) && a16 == c.a16,
               "#25: MoE reserves a full 2048-row pass independently of QKV");
        const auto pool_ok = [&](int64_t linear) {
            UrtqMoeLayout l;
            return !urtq_moe_choose_pass(qwen, c.m, linear > moe ? linear : moe, l) && l.pass == 2048 && l.total == moe;
        };
        const UrtqLinearRun mixed[] = {{four, ids, 1}, {kActFp8, ids + 1, 1}, {kActInt8, ids + 2, 1}};
        expect(pool_ok(a16) && !urtq_linear_workspace_bytes(s, slots, leaf, mixed, 3, c.m, -1, low) && low < a16 && pool_ok(low),
               "#25: separate low-bit Q, K and V runs reduce linear bytes and keep the same MoE passes");
        for (const auto& [mode, bytes] : {std::pair<int, int>{kActFp8, c.fp8}, {kActInt8, c.i8}, {four, c.four}})
        {
            const UrtqLinearRun r{mode, ids, 3};
            // At M == K the CUDA A16 tile needs no decoded weights. A single FP8 or INT8 run holds all three weights.
            const bool smaller = hip || c.m > s.K || mode == four;
            std::printf("#25 target=%d M=%d %s ", c.target, c.m, kActNames[mode]);
            expect(!urtq_linear_workspace_bytes(s, slots, leaf, &r, 1, c.m, -1, low) && low == bytes &&
                   (low < a16) == smaller && pool_ok(low), "exact QKV bytes and 2048 rows per MoE pass");
        }
    }
}

static void activation_workspace()
{
    const UrtqShape s{192, {16, 144, 272}, {8, 8, 8}, 3, 2};
    const int ids[] = {0, 1, 2};
    UrtqLeaf leaf[3]{};
    leaf[1].su_idx = 1;
    UrtqActLayout l;
    int64_t bytes;
    for (bool hip : {false, true})
    {
        const auto slots = urtq_slots_uniform(hip ? 32 : 48, 2, hip ? kUrtqTargetGfx1201 : kUrtqTargetSm121a);
        const int four = urtq_act_kernel_mode(3, hip);
        expect(urtq_act_kernel_mode(1, hip) == kActFp8 && urtq_act_kernel_mode(2, hip) == kActInt8 &&
               four == (hip ? kActInt4 : kActNvfp4) && urtq_act_is4(four) && urtq_act_is_int(four) == hip &&
               urtq_act_bn(four, hip) == 128, "kernel slots 1 to 3 select FP8, INT8 and the target's 128-column 4-bit tile");
        for (int mode : {int(kActFp8), int(kActInt8), four})
        {
            const UrtqLinearRun r{mode, ids, 3};
            const bool nv = mode == kActNvfp4, integer = mode == kActInt8 || mode == kActInt4;
            const int tiles = hip ? 8 : 6, grid = hip ? (integer ? 24 : 12) : mode == kActInt8 ? 36 : 18;
            const int w = nv ? 36352 : mode == kActInt4 ? 69120 : 134912;
            const int sa = w + tiles * (mode == four ? 16384 : 32768), sw = sa + (nv || integer ? 6144 : 0);
            const int exp = sw + (nv ? 12288 : 0), flag = exp + (integer ? 3072 : 0);
            expect(!urtq_act_layout(s, leaf, r, slots.target, 257, l) && l.ld == 256 && l.tiles_n == tiles && l.grid == grid &&
                   l.tile[0] == 0 && l.tile[1] == (hip ? 2 : 1) && l.tile[2] == (hip ? 4 : 3) && l.num_a == (nv ? 1 : 2) &&
                   !l.su[0] && l.su[1] == !nv && !l.su[2] && l.a == 3328 && l.w == w && l.sa == sa && l.sw == sw &&
                   l.sa_exp == exp && l.wide_flag == flag && l.total == flag + (integer ? 256 : 0),
                   "257 rows: exact padded operand, tile, group scale, exponent and flag offsets");
            const char* why;
            int64_t prev = 0, floor = 0;
            bool ok = true;
            for (int m = 0; m <= 8193; ++m)
            {
                if (m <= 256) floor = urtq_workspace_bytes(s, m, slots, &why);
                if (why || urtq_act_layout(s, leaf, r, slots.target, m, l) ||
                    urtq_linear_workspace_bytes(s, slots, leaf, &r, 1, m, -1, bytes) || bytes < prev ||
                    bytes != (m <= 256 || floor > l.total ? floor : l.total) || bytes % 256) { ok = false; break; }
                prev = bytes;
            }
            expect(ok, "monotone activation workspace with the whole A16 floor through 256 rows");
        }
        const UrtqLinearRun other{hip ? kActNvfp4 : kActInt4, ids, 3};
        expect(urtq_act_layout(s, leaf, other, slots.target, 257, l), "refuse the other target's 4-bit kernel");
        const UrtqShape sub = shape(192, 144, 4);
        const UrtqLinearRun mixed[] = {{kActA16, ids + 1, 1, &sub, &slots}, {kActFp8, ids, 1}, {kActInt8, ids + 2, 1}};
        const char* why;
        const int64_t a16 = urtq_workspace_bytes(sub, 4096, slots, &why, 6);
        expect(!why && !urtq_linear_workspace_bytes(s, slots, leaf, mixed, 3, 4096, -1, bytes) && bytes == a16,
               "mixed plan reuses the largest run's bytes, including the A16 span");
    }
    const auto slots = urtq_slots_uniform(48, 2);
    const UrtqLinearRun r{kActFp8, ids, 1};
    const auto wide = shape(16, 32768, 4);
    expect(urtq_act_layout(s, leaf, r, slots.target, -1, l) && urtq_act_layout(s, leaf, r, slots.target, INT64_MAX, l) &&
           !urtq_act_layout(wide, leaf, r, slots.target, 8388480, l) &&
           refuses(urtq_act_layout(wide, leaf, r, slots.target, 8388481, l), "grid"), "low-bit row and grid limits");
    expect(!urtq_linear_workspace_bytes(wide, slots, leaf, nullptr, 0, 9, 1, bytes) && !bytes &&
           refuses(urtq_linear_workspace_bytes(wide, slots, leaf, nullptr, 0, 9, 1, bytes, true), "not supported on a grouped plan") &&
           refuses(urtq_linear_workspace_bytes(s, slots, leaf, nullptr, 0, 9, 1, bytes, true), "not supported on a grouped plan") &&
           urtq_linear_workspace_bytes(wide, slots, leaf, nullptr, 0, 9, kUrtqI32Max + 1, bytes) &&
           refuses(urtq_linear_workspace_bytes(s, slots, leaf, nullptr, 0, 9, 1, bytes), "single-leaf plan") &&
           urtq_linear_workspace_bytes(s, slots, leaf, nullptr, 0, -1, -1, bytes) &&
           urtq_linear_workspace_bytes(s, slots, leaf, nullptr, 0, 9, -2, bytes), "selected columns use registers and require one leaf and int32 width");
}

int main()
{
    moe_rules();
    moe_workspace();
    qkv_workspace();
    activation_workspace();
    UrtqLayout l;
    const char* why;
    const UrtqSlots s48 = urtq_slots_uniform(48, 2);   // 48 SMs, two blocks per SM
    static_assert(offsetof(UrtqMoeEntry, k4) == 24 && offsetof(UrtqMoeEntry, codec) == 28);
    const UrtqMoeEntry entry{nullptr, nullptr, nullptr, 3, 1, 0, 32, 48, 1};
    const int32_t fields[] = {3, 1, 0, 32, 48, 1};
    expect(!std::memcmp(&entry.k4, fields, sizeof fields), "ABI 2 role has k4, codec, rot, kp, np, scale_bf16");
    for (int q = -1; q <= 35; ++q)
    {
        const bool old = q >= 4 && (q <= 28 || q == 32) && !(q & 1);
        const bool valid = old || q == 2 || q == 3 || q == 5 || q == 7;
        auto leaf = shape(64, 64, 2);
        leaf.k4[0] = q;
        expect(urtq_valid_k4(q) == valid && (urtq_check_shape(leaf) == nullptr) == valid, "ABI 2 rate");
        for (int w = 0; w <= 129; ++w)
        {
            if (urtq_leaf_k4(q, true, 1, w) != (valid && w == 4*q ? q : 0)) expect(false, "ABI 2 tile width");
            if (urtq_leaf_k4(q, true, 0, w) != (old && w == 4*q ? q : 0)) expect(false, "legacy codec width");
            if (urtq_leaf_k4(q, false, 1, w) != (q >= 2 && q <= 16 && q != 15 && w == 8*q ? 2*q : 0)) expect(false, "ABI 1 tile width");
        }
    }
    expect(!urtq_leaf_k4(INT64_MAX, false, 1, 8) && !urtq_leaf_k4(INT64_MIN, true, 1, 8), "refuse before narrowing");
    for (int64_t k2 = -1; k2 <= 18; ++k2)
        expect((urtq_check_shape(shape(64, 64, k2)) == nullptr) == (k2 >= 2 && k2 <= 16 && k2 != 15), "k2 2..14 and 16 are the rates");
    // R1: K = 2,147,483,632, N = 16, k2 = 4 has 2,147,483,632 words: accepted, and every row count has a layout
    const UrtqShape big_k = shape(2147483632, 16, 4);
    expect(urtq_check_shape(big_k) == nullptr, "K 2147483632 N 16 k2 4 accepted (words fit int32)");
    for (int64_t M : {1, 8, 9, 64, 4096})
        expect(urtq_layout(big_k, M, s48, l) == nullptr && fits(big_k, M, l), "K 2147483632: layout of M fits its launches");
    // R2 P0-4: MMA row offset r * K crossing 2^31 halves must stay positive int64 (M = 9, K = 2^28, r = 8 -> 2^31)
    const UrtqShape r2_p04 = shape(268435456, 16, 6);
    expect(urtq_check_shape(r2_p04) == nullptr && urtq_layout(r2_p04, 9, s48, l) == nullptr && l.bm == 16 && fits(r2_p04, 9, l),
           "R2 P0-4: M 9 K 268435456 N 16 k2 6 accepted on urtq_mma_small");
    expect(urtq_a16_row_offset(7, 268435456) == 1879048192LL &&
           urtq_a16_row_offset(8, 268435456) == 2147483648LL &&
           urtq_a16_row_offset(15, 268435456) == 4026531840LL &&
           urtq_a16_row_offset(127, 2147483632) == 127LL * 2147483632LL,
           "R2 P0-4: urtq_a16_row_offset widens r * K past 2^31");
    expect(refuses(urtq_check_shape(shape(2147483648LL, 16, 4)), "K must be a positive multiple of 16 that fits int32"),
           "K 2^31 refused");
    expect(refuses(urtq_check_shape(shape(2147483632, 16, 5)), "a trellis word count must fit int32"), "K 2147483632 k2 5: words refused");
    // N whose 64-column groups exceed one launch; the sum of N must fit int32
    expect(refuses(urtq_check_shape(shape(16, 1LL << 30, 4)), "exceed one launch"), "N 2^30: groups refused");
    expect(refuses(urtq_check_shape(shape(16, 1LL << 29, 4, 4)), "the sum of N must fit int32"), "4 x N 2^29 refused");
    // rows: M = 2^31 refused; M * N past the reduce limit refused with its rule, by the query as by the launch layout
    const UrtqShape wide = shape(4096, 4096, 8);
    expect(refuses(urtq_layout(wide, 1LL << 31, s48, l), "M must be in [0, 2^31)"), "M 2^31 refused");
    expect(refuses(urtq_layout(wide, (1LL << 31) - 1, s48, l), "M * N is too large"), "M 2^31-1 x N 4096 refused");
    expect(urtq_workspace_bytes(wide, (1LL << 31) - 1, s48, &why) == -1 && refuses(why, "M * N is too large"),
           "workspace query refuses the same rows");
    // MMA: num_su * M must fit int32
    const UrtqShape four = shape(1024, 64, 8, 4, 4);
    expect(urtq_check_shape(four) == nullptr && refuses(urtq_layout(four, 1LL << 30, s48, l), "num_su * M must fit int32"),
           "num_su 4 x M 2^30 refused");
    // the route of a row count on both targets (including RDNA 3 / 3.5 via urtq_target_is_hip), and the parts each route has
    const UrtqSlots r32 = urtq_slots_uniform(32, 2, kUrtqTargetGfx1201);
    const UrtqSlots r1151 = urtq_slots_uniform(20, 2, kUrtqTargetGfx1151);
    const UrtqSlots r1100 = urtq_slots_uniform(48, 2, kUrtqTargetGfx1100);
    const auto route = [&](const UrtqSlots& t, int64_t K, int64_t M) { UrtqLayout r; urtq_layout(shape(K, 2560, 8), M, t, r); return r.route * 10 + r.tile; };
    const int tile = 10 * kUrtqRouteTile, dense = 10 * kUrtqRouteDense, blas = 10 * kUrtqRouteBlas;
    expect(route(s48, 2560, 16) / 10 == kUrtqRouteSmall && route(s48, 2560, 17) == tile && route(s48, 2560, 33) == tile + 1 &&
           route(s48, 2560, 65) == tile + 2 && route(s48, 2560, 160) == tile + 1 && route(s48, 2560, 256) == tile + 2 && route(s48, 2560, 384) == tile + 2 &&
           route(s48, 2560, 385) == tile + 3 && route(s48, 2560, 2560) == tile + 3 && route(s48, 2560, 2561) / 10 * 10 == dense &&
           route(s48, 9728, 4096) == tile + 3 && route(s48, 128, 256) == tile + 2 && route(s48, 128, 257) / 10 * 10 == dense,
           "sm_121a routes: tiles while M <= K, then dequant-once");
    expect(route(r32, 9728, 32) == tile && route(r32, 9728, 128) == tile + 2 && route(r32, 9728, 256) == tile + 3 &&
           route(r32, 9728, 384) == tile + 2 && route(r32, 9728, 512) == tile + 3 && route(r32, 9728, 513) / 10 * 10 == blas &&
           route(r1151, 9728, 512) == tile + 3 && route(r1151, 9728, 513) / 10 * 10 == blas &&
           route(r1100, 9728, 512) == tile + 3 && route(r1100, 9728, 513) / 10 * 10 == blas,
           "HIP (gfx1201/gfx1151/gfx1100) routes: tiles to 512 rows, then hipBLASLt");
    expect(urtq_layout(shape(4096, 2560, 8), 32, s48, l) == nullptr && l.a16 == 0 && urtq_layout(shape(4096, 2560, 8), 64, s48, l) == nullptr &&
           l.partials - l.a16 == urtq_align(64 * 4224 * 2), "17 to 32 rows: no a16; K 4096: a16 rows of 4,224");
    // fused tile splits: 5 loaded CU pairs on gfx1201, one wave on sm_121a; none past two fills, or past one but for a very deep K
    expect(urtq_tile_split(20, 256, 96, 96) == 4 && urtq_tile_split(48, 160, 96, 96) == 2 && urtq_tile_split(40, 608, 48, 48) == 1 &&
           urtq_tile_split(20, 256, 32, 160) == 8 && urtq_tile_split(48, 160, 32, 160) == 2 && urtq_tile_split(152, 160, 32, 160) == 1 &&
           urtq_tile_split(192, 100000, 96, 96) == 1, "tile_split values");
    // split-K without a byte floor (Amendment D): the narrow 5120 x 48 projection splits in both routes
    const UrtqShape narrow = shape(5120, 48, 12);
    expect(urtq_layout(narrow, 1, s48, l) == nullptr && l.ksplit > 1 && l.partials >= 0 && l.total > 0, "5120x48 GEMV M=1 splits");
    expect(urtq_layout(narrow, 16, s48, l) == nullptr && l.ksplit > 1 && l.total > 0, "5120x48 MMA M=16 splits");
    const UrtqShape control = shape(256, 16384, 8);
    expect(urtq_layout(control, 1, s48, l) == nullptr && l.ksplit == 1 && l.total == 0, "256x16384 M=1 (two waves) does not split");
    // wave tail & calibrated cost model: underfilled projections split to fill waves without pathological oversplitting
    expect(urtq_layout(shape(9728, 2560, 8), 1, s48, l) == nullptr && l.ksplit >= 2 && l.ksplit <= 6,
           "9728x2560 M=1: wave-tail splits cleanly without oversplitting");
    expect(urtq_choose_split(1, 320, 96, 8) >= 8 && urtq_choose_split(1, 320, 96, 8) <= 40 &&
           urtq_choose_split(40, 152, 128, 8) >= 2 && urtq_choose_split(40, 152, 128, 8) <= 8 &&
           urtq_choose_split(160, 160, 128, 8) <= 2 && urtq_choose_split(256, 160, 128, 8) == 1,
           "choose_split calibrated values");
    // anti-oversplit guards on high-SM CUDA (RTX 3080 sm_86) and RDNA4 (RX 9070 XT gfx1201)
    expect(urtq_choose_split(104, 1248, 272, 32, kUrtqTargetSm86) >= 2 &&
           urtq_choose_split(104, 1248, 272, 32, kUrtqTargetSm86) <= 8,
           "sm_86 down_proj (104 blocks, 1248 k-tiles, 272 slots) avoids ks=34 oversplit");
    expect(urtq_choose_split(32, 256, 128, 32, kUrtqTargetGfx1201) >= 2 &&
           urtq_choose_split(32, 256, 128, 32, kUrtqTargetGfx1201) <= 4,
           "gfx1201 gdn_out (32 blocks, 256 k-tiles, 128 slots) avoids ks=8..32 oversplit");
    // a saturated grid (two or more blocks per SM) keeps slices of 256 k tiles: a shallow K does not split
    expect(urtq_choose_split(160, 160, 128, 256) == 1 && urtq_choose_split(152, 160, 256, 256) == 1, "saturated grid");
    expect(urtq_choose_split(128, 1792, 384, 32) == 3, "GEMV 128 groups over 1792 k tiles splits");
    // both routes on a saturated grid split only a deep K: 70B down splits, 2560x9728 not
    const UrtqSlots s64 = urtq_slots_uniform(64, 4);
    expect(urtq_layout(shape(28672, 8192, 8), 1, s64, l) == nullptr && l.ksplit >= 2 && l.ksplit <= 4,
           "28672x8192 M=1 (128 groups, 256 slots) splits cleanly");
    expect(urtq_layout(shape(2560, 9728, 8), 1, s64, l) == nullptr && l.ksplit == 1, "2560x9728 M=1 (152 groups, 256 slots) does not split");
    // Saturated-grid GEMV guard: groups >= gslots uses kUrtqSliceTilesSat (256), preventing M=4/8 oversplits on sm_121a
    {
        UrtqSlots s121{};
        s121.sms = 48; s121.target = kUrtqTargetSm121a;
        s121.gemv[0] = 192; s121.gemv[1] = 144; s121.gemv[2] = 96; s121.gemv[3] = 96; s121.small = 96;
        const UrtqSlots r32_occ8 = urtq_slots_uniform(32, 8, kUrtqTargetGfx1201);
        const bool sat_ok =
            urtq_layout(shape(4096, 6656, 5), 1, s121, l) == nullptr && l.ksplit >= 2 &&
            urtq_layout(shape(4096, 6656, 5), 4, s121, l) == nullptr && l.ksplit == 1 &&
            urtq_layout(shape(4096, 6656, 5), 8, s121, l) == nullptr && l.ksplit == 1 &&
            urtq_layout(shape(19968, 6656, 5), 4, s121, l) == nullptr && l.ksplit == 4 &&
            urtq_layout(shape(19968, 6656, 5), 1, r32_occ8, l) == nullptr && l.ksplit == 2;
        expect(sat_ok, "saturated-grid GEMV guard prevents M=4/8 oversplits on sm_121a and keeps gfx1201 down_proj ks=2");
    }
    for (const int64_t m : {16, 64})
    {
        expect(urtq_layout(shape(28672, 8192, 8), m, s48, l) == nullptr && l.ksplit >= 2 && l.ksplit <= 4,
               "28672x8192 MMA (128 blocks on 96 slots) splits cleanly");
        expect(urtq_layout(shape(2560, 9728, 8), m, s48, l) == nullptr && l.ksplit == 1, "2560x9728 MMA (152 blocks) does not split");
    }
    // the workspace query bounds every layout up to its rows (monotone) on narrow and wide shapes
    bool mono = true;
    for (const UrtqSlots& t : {s48, r32, r1151})
        for (const UrtqShape& s : {narrow, control, shape(2560, 9728, 6), shape(1024, 64, 4, 4, 2)})
        {
            int64_t prev = 0;
            for (int64_t rows = 0; rows <= 5200; rows += rows < 700 ? 1 : 37)
            {
                const int64_t w = urtq_workspace_bytes(s, rows, t, &why);
                mono = mono && w >= prev && (rows == 0 || (urtq_layout(s, rows, t, l) == nullptr && l.total <= w));
                prev = w;
            }
        }
    expect(mono, "workspace_bytes is monotone and bounds every layout up to its rows");
    {
        const auto whole = shape(4096, 64, 8, 2, 2), sub = shape(4096, 64, 8);
        const int64_t cols = urtq_tile_cols(whole), need = urtq_workspace_bytes(sub, 512, s48, &why, cols);
        int64_t bytes;
        UrtqLayout lw, ls;
        expect(!why && !urtq_layout(whole, 400, s48, lw) && !urtq_layout(sub, 400, s48, ls, cols) &&
               lw.route == kUrtqRouteTile && ls.route == kUrtqRouteTile && ls.ksplit == lw.ksplit && ls.ksplit == 12 &&
               ls.total - ls.partials == 12 * 400 * 64 * 4 && need >= ls.total && !urtq_layout(sub, 400, s48, l) && l.ksplit == 24 &&
               !urtq_linear_workspace_bytes(sub, s48, nullptr, nullptr, 0, 512, -1, bytes, false, cols) && bytes == need &&
               bytes == 512 * (4 + 4224 * 2 + 12 * 64 * 4), "A16 span uses the whole plan's split count and its own width for partials");
    }
    // R1 P0-1: the dequant-once workspace must bound every contiguous su_idx span even when n_total crosses kUrtqDenseWCapBytes
    {
        UrtqShape p01{};
        p01.K = 4096;
        p01.num_leaves = 2;
        p01.num_su = 2;
        p01.n[0] = 6144; p01.k4[0] = 16;
        p01.n[1] = 16;   p01.k4[1] = 16;
        const int64_t lda = urtq_lda(p01.K);
        bool p01_ok = urtq_check_shape(p01) == nullptr;
        for (const auto& [t, M] : {std::make_pair(s48, 4097), std::make_pair(r32, 513), std::make_pair(r32, 1024), std::make_pair(r32, 4096)})
        {
            p01_ok = p01_ok && urtq_layout(p01, M, t, l) == nullptr && l.route >= kUrtqRouteDense;
            const bool b = l.route == kUrtqRouteBlas;
            const int64_t w_cap = (b ? l.c32 : l.total) - l.w16, c_cap = l.blas_ws - l.c32;
            p01_ok = p01_ok && (!b || l.total - l.blas_ws >= kUrtqBlasWsBytes);
            for (int64_t n_span : {16LL, 256LL, 3088LL, 6144LL, 6160LL})
            {
                int64_t ns = 0, ms = 0;
                urtq_dense_strips(M, p01.K, n_span, ns, ms);
                p01_ok = p01_ok && urtq_align(ns * lda * 2) <= w_cap && (!b || urtq_align(ms * ns * 4) <= c_cap);
            }
        }
        expect(p01_ok, "R1 P0-1: dequant-once workspace bounds every su_idx span across the 48 MiB W16 cap");
    }
    // WS-13: fail-closed CUDA target matching across Ampere/Ada/Hopper/Blackwell + native cubin provenance + target code mapping
    {
        auto eq = [](const char* a, const char* b) { return a && b && std::strcmp(a, b) == 0; };
        const char* all_cubins = "sm_80:sm_86:sm_89:sm_90:sm_120:sm_121a";
        const bool pos_ok =
            eq(urtq_cuda_target_name(8, 0, 80, all_cubins), "sm_80") &&
            eq(urtq_cuda_target_name(8, 6, 86, all_cubins), "sm_86") &&
            eq(urtq_cuda_target_name(8, 9, 89, all_cubins), "sm_89") &&
            eq(urtq_cuda_target_name(9, 0, 90, all_cubins), "sm_90") &&
            eq(urtq_cuda_target_name(12, 0, 120, all_cubins), "sm_120") &&
            eq(urtq_cuda_target_name(12, 1, 121, all_cubins), "sm_121a") &&
            eq(urtq_cuda_target_name(8, 6, 86, "sm_86"), "sm_86") &&
            eq(urtq_cuda_target_name(12, 1, 121, "sm_121a"), "sm_121a");
        const bool neg_ok =
            eq(urtq_cuda_target_name(7, 5, 75, "sm_75"), "") &&          // Turing unsupported even if listed
            eq(urtq_cuda_target_name(8, 7, 87, "sm_87"), "") &&          // Orin unlisted even if listed
            eq(urtq_cuda_target_name(10, 0, 100, "sm_100"), "") &&       // sm_100 unlisted
            eq(urtq_cuda_target_name(8, 6, 80, all_cubins), "") &&       // binary mismatch
            eq(urtq_cuda_target_name(8, 9, 86, all_cubins), "") &&       // binary mismatch
            eq(urtq_cuda_target_name(12, 1, 120, all_cubins), "") &&     // sm_120 binary on sm_121 device
            eq(urtq_cuda_target_name(12, 0, 121, all_cubins), "") &&     // sm_121 binary on sm_120 device
            eq(urtq_cuda_target_name(8, 6, 0, all_cubins), "") &&        // no binary
            eq(urtq_cuda_target_name(12, 1, 121, "sm_121"), "") &&       // plain sm_121 (missing 'a' suffix) refused!
            eq(urtq_cuda_target_name(12, 1, 121, "sm_80,sm_121"), "") && // plain sm_121 in list refused!
            eq(urtq_cuda_target_name(8, 6, 86, "sm_80"), "") &&          // PTX JIT fallback (binaryVersion=86 without sm_86 cubin) refused!
            eq(urtq_cuda_target_name(8, 6, 86, ""), "") &&               // empty cubin inventory refused!
            eq(urtq_cuda_target_name(8, 6, 86, nullptr), "") &&          // null cubin inventory refused!
            eq(urtq_cuda_target_name(8, 0, 80, "sm_800"), "") &&         // substring trap refused!
            eq(urtq_cuda_target_name(12, 1, 121, "sm_121aa"), "") &&     // substring trap refused!
            eq(urtq_cuda_target_name(8, 6, 86, "xsm_86"), "");           // prefix trap refused!
        const bool code_ok =
            urtq_target_code(nullptr) == kUrtqTargetNone &&
            urtq_target_code("") == kUrtqTargetNone &&
            urtq_target_code("sm_75") == kUrtqTargetNone &&
            urtq_target_code("sm_121") == kUrtqTargetNone &&
            urtq_target_code("sm_121a") == kUrtqTargetSm121a &&
            urtq_target_code("gfx1201") == kUrtqTargetGfx1201 &&
            urtq_target_code("sm_80") == kUrtqTargetSm80 &&
            urtq_target_code("sm_86") == kUrtqTargetSm86 &&
            urtq_target_code("sm_89") == kUrtqTargetSm89 &&
            urtq_target_code("sm_90") == kUrtqTargetSm90 &&
            urtq_target_code("sm_120") == kUrtqTargetSm120 &&
            urtq_target_code("gfx1151") == kUrtqTargetGfx1151 && kUrtqTargetGfx1151 == 8 &&
            urtq_target_code("gfx1100") == kUrtqTargetGfx1100 && kUrtqTargetGfx1100 == 9;
        expect(pos_ok && neg_ok && code_ok, "WS-13: urtq_cuda_target_name and urtq_target_code fail closed across targets and cubin inventory");
    }
    std::printf("%s\n", fails ? "URTQ_GUARDS_FAIL" : "URTQ_GUARDS_PASS");
    return fails ? 1 : 0;
}
