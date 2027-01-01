// SPDX-License-Identifier: MIT
// Host symbolic verifier of the RDNA 3 / 3.5 (__GFX11__) wave32 WMMA lane layout in csrc/urtq/urtq_mma.cuh and
// csrc/urtq/urtq_moe.cuh: verifies every (lane, j) -> (row, col, k) index of the half16 A load (16 B aligned uint4
// pairs over kUrtqMmaLd = 72), half-wave trellis B decode + shfl_xor(16) exchange, exact AMD RDNA 3/3.5
// v_wmma_f32_16x16x16_f16 contraction (including half-wave operand duplication), and interleaved urtq_acc_pos
// (r = 2 * j + (lane >> 4), c = lane & 15) D store across all 12 URTQ rates (k2 = 4..14, 16) on dense and MoE,
// the value pairs of the six MXL1 rates (csrc/urtq/mxfp4_decode.cuh), plus negative controls.
// Build: g++ -O2 -std=c++20 -DPQX_COMPAT_HOST_TEST -DPQX_BF16_HOST_TEST -I csrc tests/urtq_gfx11_wmma_host.cpp

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#include "trellis_ring.cuh"
#include "urtq/urtq_wmma_layout.h"

static int g_fails = 0;

static void expect(bool ok, const char* what)
{
    std::printf("%s %s\n", ok ? "PASS" : "FAIL", what);
    g_fails += !ok;
}

// Exact IEEE-754 binary16 <-> float conversion for host simulation (normal, subnormal, zero)
static float f16_to_f32(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0u;
    if (exp == 0u)
    {
        if (mant == 0u)
            bits = sign;
        else
        {
            uint32_t m = mant;
            int e = -14;
            while ((m & 0x400u) == 0u) { m <<= 1; --e; }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((m & 0x3FFu) << 13);
        }
    }
    else if (exp == 31u)
        bits = sign | 0x7F800000u | (mant << 13);
    else
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

static uint16_t f32_to_f16_rn(float f)
{
    uint32_t b;
    std::memcpy(&b, &f, sizeof b);
    const uint16_t sign = static_cast<uint16_t>((b >> 16) & 0x8000u);
    const uint32_t absb = b & 0x7FFFFFFFu;
    if (absb >= 0x7F800000u)
        return static_cast<uint16_t>(sign | 0x7C00u | ((absb & 0x7FFFFFu) ? 0x200u : 0u));
    const int exp = static_cast<int>(absb >> 23) - 127;
    const uint32_t mant = absb & 0x7FFFFFu;
    if (exp > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    if (exp >= -14)
    {
        uint32_t r = (static_cast<uint32_t>(exp + 15) << 10) | (mant >> 13);
        const uint32_t rem = mant & 0x1FFFu;
        if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) ++r;
        return static_cast<uint16_t>(sign | r);
    }
    const int shift = -14 - exp + 13;
    if (shift >= 25) return sign;
    const uint32_t sig = 0x800000u | mant;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rem = sig & ((half << 1) - 1u);
    uint32_t r = sig >> shift;
    if (rem > half || (rem == half && (r & 1u))) ++r;
    return static_cast<uint16_t>(sign | r);
}

// Host twin of urtq_cw2(s0, s1) -> packed pair of IEEE FP16 codewords using exact urtq1_cubic hash + byte sum
static uint16_t urtq_cw1_host(uint32_t s)
{
    const uint32_t h = (s & 0xFFFFu) * 0x83DCD12Du;
    const uint32_t z = pqx_bytesum_add_ref(h, 0u);
    const float a = f16_to_f32(static_cast<uint16_t>(0x6400u + z));
    const float g = f16_to_f32(0x16EEu);
    const float b = f16_to_f32(0xC131u);
    const uint16_t th = f32_to_f16_rn(std::fma(a, g, b));
    const float t = f16_to_f32(th);
    const uint16_t qh = f32_to_f16_rn(std::fma(t, t, 1.0f));
    return f32_to_f16_rn(t * f16_to_f32(qh));
}

static uint32_t urtq_cw2_host(uint32_t s0, uint32_t s1)
{
    return static_cast<uint32_t>(urtq_cw1_host(s0)) | (static_cast<uint32_t>(urtq_cw1_host(s1)) << 16);
}

// Independent AMD RDNA 3 / 3.5 (gfx1100, gfx1151) wave32 WMMA instruction oracle derived directly from the
// inverse AMD ISA §7.9 lane mapping (does NOT reuse production urtq_acc_pos_arch):
//   v_wmma_f32_16x16x16_f16 D, A, B, C
//   - A (src0): 16x16 FP16, lane L holds row (L % 16), k = 0..15; lanes L and L+16 MUST match.
//   - B (src1): 16x16 FP16, lane L holds col (L % 16), k = 0..15; lanes L and L+16 MUST match.
//   - C / D:    matrix entry (row, col) maps to inverse coordinates lane = col + 16 * (row & 1), j = row >> 1.
// Returns false if the RDNA3 half-wave operand duplication invariant is violated.
static bool sim_wmma_gfx11(const uint16_t A[32][16], const uint16_t B[32][16], float C[32][8])
{
    for (int i = 0; i < 16; ++i)
        for (int k = 0; k < 16; ++k)
            if (A[i][k] != A[i + 16][k] || B[i][k] != B[i + 16][k])
                return false;
    for (int row = 0; row < 16; ++row)
    {
        for (int col = 0; col < 16; ++col)
        {
            const int lane = col + 16 * (row & 1);
            const int j = row >> 1;
            float sum = C[lane][j];
            for (int k = 0; k < 16; ++k)
                sum += f16_to_f32(A[row][k]) * f16_to_f32(B[col][k]);
            C[lane][j] = sum;
        }
    }
    return true;
}

// Build a deterministic valid packed trellis tile [4 * K2] words for rate K2
static std::vector<uint32_t> make_tile(int k2, uint32_t seed)
{
    std::vector<uint32_t> words(static_cast<size_t>(4 * k2));
    uint32_t x = seed ^ static_cast<uint32_t>(k2 * 0x9E3779B9u);
    for (uint32_t& w : words)
    {
        x ^= x << 13; x ^= x >> 17; x ^= x << 5;
        w = x;
    }
    return words;
}

// Reference decode of a 16x16 trellis tile W[k][n] using canonical pqx_ring_extract8 (matching urtq_decode_tiles)
template <int K2>
static void ref_decode_tile(const uint32_t* tile, float W[16][16])
{
    for (int lane = 0; lane < 32; ++lane)
    {
        uint32_t win[8];
        pqx_ring_extract8<K2>(tile, pqx_ring_lane_meta(K2, lane), win,
                              K2 >= 14 ? pqx_ring_lane_meta(K2, lane, 3) : 0u);
        const int c = lane >> 2, r = 2 * (lane & 3);
        W[r + 0][c + 0] = f16_to_f32(urtq_cw1_host(win[0]));
        W[r + 1][c + 0] = f16_to_f32(urtq_cw1_host(win[1]));
        W[r + 8][c + 0] = f16_to_f32(urtq_cw1_host(win[2]));
        W[r + 9][c + 0] = f16_to_f32(urtq_cw1_host(win[3]));
        W[r + 0][c + 8] = f16_to_f32(urtq_cw1_host(win[4]));
        W[r + 1][c + 8] = f16_to_f32(urtq_cw1_host(win[5]));
        W[r + 8][c + 8] = f16_to_f32(urtq_cw1_host(win[6]));
        W[r + 9][c + 8] = f16_to_f32(urtq_cw1_host(win[7]));
    }
}

// Calls production urtq_hip_wmma_b_stream_pos + urtq_gfx11_combine_b16 from csrc/urtq/urtq_wmma_layout.h
template <int K2>
static void gfx11_decode_and_exchange_b(const uint32_t* tile, uint16_t B[32][16], bool do_shfl = true)
{
    uint32_t bh[32][4];
    for (int lane = 0; lane < 32; ++lane)
    {
        for (int j = 0; j < 4; ++j)
        {
            const uint32_t meta = pqx_ring_pair_meta(K2, urtq_hip_wmma_b_stream_pos(lane, j));
            const uint32_t u0 = tile[meta & 63u];
            const uint32_t u1 = tile[(meta >> 6) & 63u];
            uint32_t wa, wb;
            pqx_ring_pair_words<K2>(u0, u1, meta, wa, wb);
            bh[lane][j] = urtq_cw2_host(wa, wb);
        }
    }
    for (int lane = 0; lane < 32; ++lane)
    {
        uint32_t peer[4], b16[8];
        for (int j = 0; j < 4; ++j)
            peer[j] = do_shfl ? bh[lane ^ 16][j] : bh[lane][j];
        urtq_gfx11_combine_b16(lane, bh[lane], peer, b16);
        std::memcpy(B[lane], b16, sizeof(B[lane]));
    }
}

// Calls production urtq_gfx11_a_row + urtq_gfx11_a_col from csrc/urtq/urtq_wmma_layout.h
template <int BM>
static bool gfx11_load_a_from_lds(const uint16_t abuf[BM][72], int m, int ks, uint16_t A[32][16])
{
    for (int lane = 0; lane < 32; ++lane)
    {
        const uint16_t* row_ptr = &abuf[urtq_gfx11_a_row(m, lane)][urtq_gfx11_a_col(ks)];
        if ((reinterpret_cast<uintptr_t>(row_ptr) & 15u) != 0u) return false;   // verify 16 B alignment!
        uint32_t a2[8];
        std::memcpy(a2, row_ptr, 32);
        std::memcpy(A[lane], a2, 32);
    }
    return true;
}

// Test 1: Exact non-symmetric 16x16x16 contraction + negative controls
static void test_single_tile_and_negative_controls()
{
    alignas(32) uint16_t abuf[16][72] = {};
    uint16_t B_mat[16][16] = {};
    for (int r = 0; r < 16; ++r)
        for (int k = 0; k < 16; ++k)
            abuf[r][k] = f32_to_f16_rn(static_cast<float>((r + 1) * 3 - k) * 0.25f);
    for (int k = 0; k < 16; ++k)
        for (int c = 0; c < 16; ++c)
            B_mat[k][c] = f32_to_f16_rn(static_cast<float>((c + 2) * 5 - 2 * k) * 0.125f);

    float ref[16][16] = {};
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            for (int k = 0; k < 16; ++k)
                ref[r][c] += f16_to_f32(abuf[r][k]) * f16_to_f32(B_mat[k][c]);

    uint16_t A_wave[32][16] = {}, B_wave[32][16] = {};
    const bool aligned = gfx11_load_a_from_lds<16>(abuf, 0, 0, A_wave);
    for (int lane = 0; lane < 32; ++lane)
        for (int k = 0; k < 16; ++k)
            B_wave[lane][k] = B_mat[k][lane & 15];

    float C_wave[32][8] = {};
    const bool isa_ok = sim_wmma_gfx11(A_wave, B_wave, C_wave);
    float out[16][16] = {};
    for (int lane = 0; lane < 32; ++lane)
        for (int j = 0; j < 8; ++j)
        {
            int r, c;
            urtq_acc_pos_arch<true, true>(lane, j, r, c);
            out[r][c] = C_wave[lane][j];
        }
    float max_err = 0.0f;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            max_err = std::fmax(max_err, std::fabs(out[r][c] - ref[r][c]));
    expect(aligned && isa_ok && max_err == 0.0f, "Test 1: exact 16x16x16 non-symmetric gfx11 WMMA contraction (0.0 error)");

    // Negative control A: using gfx12 urtq_acc_pos on gfx11 WMMA output MUST fail
    float bad_out[16][16] = {};
    for (int lane = 0; lane < 32; ++lane)
        for (int j = 0; j < 8; ++j)
        {
            int r, c;
            urtq_acc_pos_arch<true, false>(lane, j, r, c);
            bad_out[r][c] = C_wave[lane][j];
        }
    float neg_err_pos = 0.0f;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            neg_err_pos = std::fmax(neg_err_pos, std::fabs(bad_out[r][c] - ref[r][c]));
    expect(neg_err_pos > 1.0f, "Negative control A: gfx12 urtq_acc_pos fails on gfx11 WMMA output");

    // Negative control B: swapped operands (B, A) MUST fail
    float C_swap[32][8] = {};
    sim_wmma_gfx11(B_wave, A_wave, C_swap);
    float swap_out[16][16] = {};
    for (int lane = 0; lane < 32; ++lane)
        for (int j = 0; j < 8; ++j)
        {
            int r, c;
            urtq_acc_pos_arch<true, true>(lane, j, r, c);
            swap_out[r][c] = C_swap[lane][j];
        }
    float neg_err_swap = 0.0f;
    for (int r = 0; r < 16; ++r)
        for (int c = 0; c < 16; ++c)
            neg_err_swap = std::fmax(neg_err_swap, std::fabs(swap_out[r][c] - ref[r][c]));
    expect(neg_err_swap > 1.0f, "Negative control B: swapped WMMA operands (B, A) fail");

    // Negative control C: violating half-wave duplication invariant MUST be caught
    uint16_t B_bad[32][16];
    std::memcpy(B_bad, B_wave, sizeof(B_bad));
    B_bad[16][0] ^= 1u;
    float C_dummy[32][8] = {};
    expect(!sim_wmma_gfx11(A_wave, B_bad, C_dummy), "Negative control C: half-wave mismatch caught by ISA contract");
}

// Test 2: Full Dense MMA 8-warp block (BM = 16 and BM = 64, N = 64, K = 128, wk=0/1 reduction) for one K2
template <int K2, int BM>
static bool run_dense_block_rate()
{
    constexpr int MT = BM / 16;
    constexpr int K = 128;
    constexpr int N = 64;
    // Build A [BM, K] FP16 and trellis [K/16, N/16, 4*K2]
    std::vector<std::array<uint16_t, K>> A_full(BM);
    for (int r = 0; r < BM; ++r)
        for (int k = 0; k < K; ++k)
            A_full[r][k] = f32_to_f16_rn(static_cast<float>(((r * 7 + k * 3 + K2) % 19) - 9) * 0.125f);

    std::vector<uint32_t> tiles[8][4];
    float W_ref[K][N] = {};
    for (int kt = 0; kt < 8; ++kt)
        for (int wn = 0; wn < 4; ++wn)
        {
            tiles[kt][wn] = make_tile(K2, static_cast<uint32_t>(1000u + kt * 17u + wn * 5u));
            float tw[16][16];
            ref_decode_tile<K2>(tiles[kt][wn].data(), tw);
            for (int kk = 0; kk < 16; ++kk)
                for (int cc = 0; cc < 16; ++cc)
                    W_ref[16 * kt + kk][16 * wn + cc] = tw[kk][cc];
        }

    // Simulate 8 warps: wn = warp & 3, wk = warp >> 2; 2 k-steps of 64 (kt0 = 0, 4)
    float acc[8][32][MT][8] = {};
    alignas(32) uint16_t abuf[BM][72] = {};
    for (int kt0 = 0; kt0 < 8; kt0 += 4)
    {
        for (int r = 0; r < BM; ++r)
            for (int k = 0; k < 64; ++k)
                abuf[r][k] = A_full[r][16 * kt0 + k];
        for (int warp = 0; warp < 8; ++warp)
        {
            const int wn = warp & 3, wk = warp >> 2;
            for (int h = 0; h < 2; ++h)
            {
                const int ks = 2 * wk + h;
                const int kt = kt0 + ks;
                uint16_t B_wave[32][16];
                gfx11_decode_and_exchange_b<K2>(tiles[kt][wn].data(), B_wave, true);
                for (int m = 0; m < MT; ++m)
                {
                    uint16_t A_wave[32][16];
                    if (!gfx11_load_a_from_lds<BM>(abuf, m, ks, A_wave)) return false;
                    float C_wave[32][8];
                    for (int l = 0; l < 32; ++l)
                        for (int j = 0; j < 8; ++j)
                            C_wave[l][j] = acc[warp][l][m][j];
                    if (!sim_wmma_gfx11(A_wave, B_wave, C_wave)) return false;
                    for (int l = 0; l < 32; ++l)
                        for (int j = 0; j < 8; ++j)
                            acc[warp][l][m][j] = C_wave[l][j];
                }
            }
        }
    }

    // Shared-memory k-half reduction using urtq_acc_pos_gfx11 (exact mirror of urtq_mma_body)
    float sm_red[BM][N] = {};
    for (int warp = 4; warp < 8; ++warp)
    {
        const int wn = warp & 3;
        for (int lane = 0; lane < 32; ++lane)
            for (int m = 0; m < MT; ++m)
                for (int j = 0; j < 8; ++j)
                {
                    int r, c;
                    urtq_acc_pos_arch<true, true>(lane, j, r, c);
                    sm_red[16 * m + r][16 * wn + c] = acc[warp][lane][m][j];
                }
    }
    float out[BM][N] = {};
    for (int warp = 0; warp < 4; ++warp)
    {
        const int wn = warp & 3;
        for (int lane = 0; lane < 32; ++lane)
            for (int m = 0; m < MT; ++m)
                for (int j = 0; j < 8; ++j)
                {
                    int r, c;
                    urtq_acc_pos_arch<true, true>(lane, j, r, c);
                    const int rr = 16 * m + r, cc = 16 * wn + c;
                    out[rr][cc] = acc[warp][lane][m][j] + sm_red[rr][cc];
                }
    }

    // Reference matmul matching the exact k-half reduction order (k=0..31, 64..95 + k=32..63, 96..127)
    for (int r = 0; r < BM; ++r)
        for (int c = 0; c < N; ++c)
        {
            float s0 = 0.0f, s1 = 0.0f;
            for (int kt0 = 0; kt0 < 8; kt0 += 4)
            {
                for (int k = 16 * kt0; k < 16 * kt0 + 32; ++k) s0 += f16_to_f32(A_full[r][k]) * W_ref[k][c];
                for (int k = 16 * kt0 + 32; k < 16 * kt0 + 64; ++k) s1 += f16_to_f32(A_full[r][k]) * W_ref[k][c];
            }
            const float ref = s0 + s1;
            if (std::fabs(out[r][c] - ref) > 1e-5f) return false;
        }
    return true;
}

// Host Sylvester 128-point Hadamard matching urtq_had128 in csrc/urtq/urtq_moe.cuh
static void ref_had128(float v[128])
{
    for (int len = 1; len < 128; len <<= 1)
        for (int i = 0; i < 128; i += 2 * len)
            for (int j = 0; j < len; ++j)
            {
                const float a = v[i + j], b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
    for (int i = 0; i < 128; ++i) v[i] *= 0.088388347648f;
}

// Test 3: Full MoE MMA 8-warp block (32 slots x 128 cols, K = 128) + legacy rot&2 output had128 transpose for one K2
template <int K2>
static bool run_moe_block_rate(bool rot_out_had128)
{
    constexpr int ROWS = 32;
    constexpr int COLS = 128;
    constexpr int K = 128;
    std::vector<std::array<uint16_t, K>> A_full(ROWS);
    for (int r = 0; r < ROWS; ++r)
        for (int k = 0; k < K; ++k)
            A_full[r][k] = f32_to_f16_rn(static_cast<float>(((r * 11 + k * 5 + K2) % 17) - 8) * 0.125f);

    std::vector<uint32_t> tiles[8][8];
    float W_ref[K][COLS] = {};
    for (int kt = 0; kt < 8; ++kt)
        for (int nt = 0; nt < 8; ++nt)
        {
            tiles[kt][nt] = make_tile(K2, static_cast<uint32_t>(5000u + kt * 31u + nt * 7u));
            float tw[16][16];
            ref_decode_tile<K2>(tiles[kt][nt].data(), tw);
            for (int kk = 0; kk < 16; ++kk)
                for (int cc = 0; cc < 16; ++cc)
                    W_ref[16 * kt + kk][16 * nt + cc] = tw[kk][cc];
        }

    // 8 warps: warp w owns n-tile w and both m-tiles (m = 0, 1) across ascending k = 0..7
    float acc[8][32][2][8] = {};
    alignas(32) uint16_t abuf[ROWS][72] = {};
    for (int jstep = 0; jstep < 2; ++jstep)
    {
        for (int r = 0; r < ROWS; ++r)
            for (int k = 0; k < 64; ++k)
                abuf[r][k] = A_full[r][64 * jstep + k];
        for (int warp = 0; warp < 8; ++warp)
        {
            for (int ks = 0; ks < 4; ++ks)
            {
                const int kt = 4 * jstep + ks;
                uint16_t B_wave[32][16];
                gfx11_decode_and_exchange_b<K2>(tiles[kt][warp].data(), B_wave, true);
                for (int m = 0; m < 2; ++m)
                {
                    uint16_t A_wave[32][16];
                    if (!gfx11_load_a_from_lds<ROWS>(abuf, m, ks, A_wave)) return false;
                    float C_wave[32][8];
                    for (int l = 0; l < 32; ++l)
                        for (int i = 0; i < 8; ++i)
                            C_wave[l][i] = acc[warp][l][m][i];
                    if (!sim_wmma_gfx11(A_wave, B_wave, C_wave)) return false;
                    for (int l = 0; l < 32; ++l)
                        for (int i = 0; i < 8; ++i)
                            acc[warp][l][m][i] = C_wave[l][i];
                }
            }
        }
    }

    if (rot_out_had128)
    {
        // Exact mirror of urtq_moe_mma_out (E.rot & 2) using urtq_acc_pos_gfx11
        float sm_y[ROWS][COLS] = {};
        for (int warp = 0; warp < 8; ++warp)
            for (int lane = 0; lane < 32; ++lane)
                for (int m = 0; m < 2; ++m)
                    for (int i = 0; i < 8; ++i)
                    {
                        int r, c;
                        urtq_acc_pos_arch<true, true>(lane, i, r, c);
                        sm_y[16 * m + r][16 * warp + c] = acc[warp][lane][m][i];
                    }
        for (int rr = 0; rr < ROWS; ++rr) ref_had128(sm_y[rr]);
        for (int warp = 0; warp < 8; ++warp)
            for (int lane = 0; lane < 32; ++lane)
                for (int m = 0; m < 2; ++m)
                    for (int i = 0; i < 8; ++i)
                    {
                        int r, c;
                        urtq_acc_pos_arch<true, true>(lane, i, r, c);
                        acc[warp][lane][m][i] = sm_y[16 * m + r][16 * warp + c];
                    }
    }

    float out[ROWS][COLS] = {};
    for (int warp = 0; warp < 8; ++warp)
        for (int lane = 0; lane < 32; ++lane)
            for (int m = 0; m < 2; ++m)
                for (int i = 0; i < 8; ++i)
                {
                    int r, c;
                    urtq_acc_pos_arch<true, true>(lane, i, r, c);
                    out[16 * m + r][16 * warp + c] = acc[warp][lane][m][i];
                }

    for (int r = 0; r < ROWS; ++r)
    {
        float ref_row[COLS] = {};
        for (int c = 0; c < COLS; ++c)
            for (int k = 0; k < K; ++k)
                ref_row[c] += f16_to_f32(A_full[r][k]) * W_ref[k][c];
        if (rot_out_had128) ref_had128(ref_row);
        for (int c = 0; c < COLS; ++c)
            if (std::fabs(out[r][c] - ref_row[c]) > 1e-4f) return false;
    }
    return true;
}

template <int K2>
static bool run_rate_suite()
{
    return run_dense_block_rate<K2, 16>() &&
           run_dense_block_rate<K2, 64>() &&
           run_moe_block_rate<K2>(false) &&
           run_moe_block_rate<K2>(true);
}

// Negative control D: missing shfl_xor(16) exchange fails on real trellis B decode
static void test_missing_shfl_negative_control()
{
    const auto tile = make_tile(8, 0xCAFEBABEu);
    uint16_t B_noshfl[32][16];
    gfx11_decode_and_exchange_b<8>(tile.data(), B_noshfl, false);
    alignas(32) uint16_t abuf[16][72] = {};
    uint16_t A_wave[32][16];
    gfx11_load_a_from_lds<16>(abuf, 0, 0, A_wave);
    float C_wave[32][8] = {};
    expect(!sim_wmma_gfx11(A_wave, B_noshfl, C_wave),
           "Negative control D: missing shfl_xor(16) breaks half-wave B equality on trellis tile");
}

// Test 4: the value pairs of MXL1 (MxPairs in csrc/urtq/mxfp4_decode.cuh). Lane L holds column L % 16: inputs 8 (L / 16) .. + 7, and all
// 16 after the exchange. The four pairs of a lane have one distance between their two windows.
static bool run_mxl1_pairs(int q)
{
    const auto tile = make_tile(q / 2 + 1, 0x4D584C31u + q);
    uint32_t state[256], half[32][4], full[8];
    for (int s = 0; s < 256; s += 2) pqx_pair_k4(tile.data(), pqx_pair_meta_k4(q, s), state[s], state[s + 1]);
    for (int lane = 0; lane < 32; ++lane)
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t m = pqx_pair_meta_k4(q, urtq_hip_wmma_b_stream_pos(lane, i));
            uint32_t a, b;
            pqx_pair_k4(tile.data(), m, a, b);
            half[lane][i] = a | b << 16;
            if (m >> 17 != pqx_pair_meta_k4(q, urtq_hip_wmma_b_stream_pos(lane, 0)) >> 17) return false;
        }
    for (int lane = 0; lane < 32; ++lane)
    {
        urtq_gfx11_combine_b16(lane, half[lane], half[lane ^ 16], full);
        for (int k = 0; k < 16; ++k)
        {
            const int n = lane & 15, slot = 32 * (n & 7) + 4 * (n >> 3) + 8 * (k / 2 % 4) + 2 * (k / 8) + k % 2;
            if (((full[k / 2] >> 16 * (k % 2)) & 65535u) != state[slot]) return false;
        }
    }
    return true;
}

int main()
{
    test_single_tile_and_negative_controls();
    test_missing_shfl_negative_control();
    bool mxl1 = true;
    for (int q : {8, 10, 12, 13, 14, 15}) mxl1 = mxl1 && run_mxl1_pairs(q);
    expect(mxl1, "Test 4: all six MXL1 rates give each lane the 16 inputs of its column");
    const bool all14 =
        run_rate_suite<2>() && run_rate_suite<3>() &&
        run_rate_suite<4>() && run_rate_suite<5>() && run_rate_suite<6>() && run_rate_suite<7>() &&
        run_rate_suite<8>() && run_rate_suite<9>() && run_rate_suite<10>() && run_rate_suite<11>() &&
        run_rate_suite<12>() && run_rate_suite<13>() && run_rate_suite<14>() && run_rate_suite<16>();
    expect(all14, "All 14 URTQ rates (k2=2..14,16): Dense BM=16/64 + MoE (rot=0 & rot=2 had128) exact match");
    std::printf("%s\n", g_fails ? "URTQ_GFX11_WMMA_FAIL" : "URTQ_GFX11_WMMA_PASS");
    return g_fails ? 1 : 0;
}
