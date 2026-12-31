#pragma once

// SPDX-License-Identifier: MIT
// MXL1 serving kernels. The rate and the element type are template parameters, and one exponent lookup serves a whole
// 32 x 16 block. mx_linear keeps one FP32 accumulator chain per output in K order, so the result does not depend on the
// grid, the block shape or the row count, and no partial sums or workspace exist.
#include "urtq/mxfp4_codeword.cuh"

struct MxDecode
{
    const uint32_t* tiles;
    const uint16_t *plane, *pages, *rows;   // the whole plane, its first page and its first exception row
    int k, n, q, bf16;
    int lo, span, common;                   // plane[2] and plane[3]: lowest exponent, table entries, the two exponents
};

constexpr int kMxRows = 16, kMxWideRows = 128;      // rows of one block of mx_linear and mx_linear_wide
constexpr int kMxWideCall = 32;                     // mx_linear serves calls of up to 32 rows faster
constexpr int kMxThreads = 320;                     // 8 warps decode and multiply, 2 warps copy
// Two blocks per SM leave 96 registers per thread. The wide kernel would spill there on SM80 and SM90, which never launch it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
constexpr int kMxWideBlocks = 1;
#else
constexpr int kMxWideBlocks = 2;
#endif

#define MX_K4_SWITCH(q, ...) switch (q) { URTQ_K4_CASE(8, __VA_ARGS__) URTQ_K4_CASE(10, __VA_ARGS__) \
    URTQ_K4_CASE(12, __VA_ARGS__) URTQ_K4_CASE(13, __VA_ARGS__) URTQ_K4_CASE(14, __VA_ARGS__) URTQ_K4_CASE(15, __VA_ARGS__) }

#if PQX_NATIVE_PTX
// One source exponent: its stretch, the bits of its unit 2^(e-127) and the packed FP16 codeword limit at level 6.
// Every limit between levels 5 and 7 rounds to 6, so the approximate quotient gives exact results.
struct MxScale
{
    float stretch;
    uint32_t unit, limit;
};

__device__ __forceinline__ MxScale mx_scale(const MxDecode& p, int e)
{
    const uint32_t unit = uint32_t(e) << 23;
    const float s = reinterpret_cast<const float*>(p.plane + mx4::header_words)[e - p.lo];
    return {s, unit, __half_as_ushort(__float2half_rn(__fdividef(6 * __uint_as_float(unit), s))) * 0x10001u};
}

__device__ __forceinline__ __half2 mx_half2(uint32_t v) { __half2 h; __builtin_memcpy(&h, &v, sizeof h); return h; }
__device__ __forceinline__ uint32_t mx_bits(__half2 h) { uint32_t v; __builtin_memcpy(&v, &h, sizeof v); return v; }

// mx4::rounded without a division: 1.5 * 2^23 pitches added and subtracted round once, ties to even, to a positive zero.
// The pitch is half the binade of x, at least half a unit. fmaf keeps the FP32 rounding of x itself.
__device__ __forceinline__ float mx_round(float x, uint32_t unit)
{
    const uint32_t b = __float_as_uint(x) & 0x7f800000u;
    const float m = __uint_as_float(b > unit ? b : unit);
    return fmaf(m, -0x1.8p22f, fmaf(m, 0x1.8p22f, x));
}

// urtq_cw2_e2m1 of two packed byte sums, as FP16 or BF16 bits. Both types hold every level exactly.
template <bool BF16>
__device__ __forceinline__ uint32_t mx_cw2(uint32_t bits, const MxScale& s)
{
    const __half2 lim = mx_half2(s.limit), h = __hmax2(__hmin2(urtq_cw2_p(bits), lim), __hneg2(lim));
    const float a = mx_round(__low2float(h) * s.stretch, s.unit), b = mx_round(__high2float(h) * s.stretch, s.unit);
    if constexpr (BF16) return __byte_perm(__float_as_uint(a), __float_as_uint(b), 0x7632u);
    else return mx_bits(__floats2half2_rn(a, b));
}

// A packed form of mx_cw2. The magnitude is scaled to units of 2^-126. There bits 22 .. 24 of an FP32 value count the
// levels 0, 1/2, 1 .. 6, so one permute truncates and packs a pair and one addition rounds it. gain scales the code
// back. Truncation sends every tie up, and gain overflows above exponent 128. Thus mx_rows compares both forms over all
// byte sums first, and uses the exact form if one value differs.
struct MxFast
{
    float mul;
    uint32_t limit, gain;
};

template <bool BF16>
__device__ __forceinline__ MxFast mx_fast(const MxScale& s)
{
    const uint32_t e = s.unit >> 23;
    return {s.stretch * __uint_as_float((254 - e) << 23) * 0x1p-126f, s.limit, (BF16 ? (e + 126) << 7 : (e - 98) << 10) * 0x10001u};
}

template <bool BF16>
__device__ __forceinline__ uint32_t mx_cw2(uint32_t bits, const MxFast& s)
{
    const __half2 h = urtq_cw2_p(bits), a = __hmin2(__habs2(h), mx_half2(s.limit));
    const uint32_t v = __byte_perm(__float_as_uint(__low2float(a) * s.mul), __float_as_uint(__high2float(a) * s.mul), 0x7632u);
    const uint32_t g = s.gain | (mx_bits(h) & 0x80008000u);
    if constexpr (BF16) return pqx_fma_bf16x2((v + 0x00200020u) & 0x01c001c0u, g, 0u);
    else return mx_bits(__hfma2(mx_half2((v * 8 + 0x01000100u) & 0x0e000e00u), mx_half2(g), mx_half2(0u)));
}

// Slots 8L + 4h .. + 3 of lane L: the m16n8k16 B fragment of column half h. The four windows span at most 27 bits, so
// two ring words and one funnel shift hold them.
template <int K4>
struct MxLane
{
    uint32_t lo, hi, shift;
    __device__ __forceinline__ MxLane(int lane, int half)
    {
        const int end = (2 * lane + half + 1) * K4;
        hi = (end - 1) >> 5;
        lo = hi ? hi - 1 : 2 * K4 - 1;
        shift = -end & 31;
    }
    template <bool BF16, class Scale>
    __device__ __forceinline__ static void fragment(uint32_t v, const Scale& s, uint32_t (&b)[2])
    {
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const uint32_t x = (v >> (K4 - pqx_k4_end(K4, 2*i + 1))) & 65535u, y = (v >> (K4 - pqx_k4_end(K4, 2*i + 2))) & 65535u;
            b[i] = mx_cw2<BF16>(pqx_bytesum2(urtq_hash(x), urtq_hash(y), 0x64006400u), s);
        }
    }
};

// The staging of one block in two slots, for steps of E exponent rows of 32 inputs by 4 column tiles
template <int BM>
struct MxSmem
{
    static constexpr int E = BM > 16 ? 2 : 4;
    uint16_t a[2][BM][32*E + 8];
    uint32_t tile[2][2*E][4][32];
    uint32_t rare[2][E][4][4];          // the 16 exponent bytes of an exception
    uint32_t head[2][E][4][3];          // exceptions before the page, the page mask, the selectors of blocks t & ~1 and t | 1
    MxScale scale[mx4::max_e - mx4::min_e + 1];
};

// One block: BM rows by 4 column tiles. Warps 0 .. 7 decode and multiply: two serve a tile, one per column half, and
// take every k tile in order. The last S threads copy the inputs and the words of the next step. Warps 8 and 9 also copy
// the page words of the step after it, because the address of an exception row depends on them. No thread copies or reads
// a tile, an input group or a page word outside the matrix. Rows outside the call are zero in both slots.
template <int BM, int K4, bool BF16>
__device__ __forceinline__ void mx_rows(const MxDecode& p, const uint16_t* x, float* out, int m, MxSmem<BM>& sm)
{
    constexpr int E = MxSmem<BM>::E, C = urtq_chunks<K4>, W = K4 % 2 ? 8 : 16;      // C chunks of W bytes per tile
    constexpr int S = BM > 16 ? 256 : 64;                                           // copy threads
    constexpr int AC = 4*E, AR = S / AC, T = 8*E, TC = S / T;                       // each takes every AR-th row and TC-th chunk
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const bool copies = tid >= kMxThreads - S, pages = warp >= 8;
    const int st = copies ? tid - (kMxThreads - S) : 0, pt = pages ? tid - 256 : 0;
    const int tiles_n = p.n / 16, nt0 = blockIdx.x * 4, nt = nt0 + (warp & 3), row0 = blockIdx.y * BM, rows_k = p.k / 32;
    const bool active = !pages && nt < tiles_n;                                     // this warp owns outputs
    const auto count = [&](bool valid, int kb) { return valid ? (rows_k + E - 1 - kb) / E : 0; };       // steps that hold exponent row kb
    const auto shared = [](const void* q) { return uint32_t(__cvta_generic_to_shared(q)); };
    const int steps = count(true, 0);

    const int ac = st & (AC - 1), ar = st / AC, an = count(copies, ac / 4), ts = st & (T - 1), tc = st / T;
    const int tn = count(copies && nt0 + ts%4 < tiles_n, ts / 8);
    const int64_t xo = int64_t(row0 + ar) * p.k + 8*ac, to = ((int64_t(ts / 4) * tiles_n + nt0 + ts%4) * C + tc) * W;
    const int hb = pt / 3, hn = count(pages && pt < 12*E && nt0 + hb%4 < tiles_n, hb / 4);
    const int eb = pt / 4, en = count(pages && pt < 16*E && nt0 + eb%4 < tiles_n, eb / 4);
    const auto head = [&](int j)
    {
        if (j >= hn) return;
        const uint32_t t = uint32_t(E*j + hb/4) * tiles_n + nt0 + hb%4;
        const int w = pt % 3;
        pqx_cp4_u32(shared(&sm.head[j & 1][hb/4][hb%4][w]), p.pages + (t >> 5) * mx4::page_words + (w < 2 ? 2*w : 4 + (t & 30)));
    };
    const auto rare = [&](int j)
    {
        if (j >= en) return;
        const uint32_t* h = sm.head[j & 1][eb/4][eb%4];
        const uint32_t bit = 1u << ((uint32_t(E*j + eb/4) * tiles_n + nt0 + eb%4) & 31);
        if (h[1] & bit) pqx_cp4_u32(shared(&sm.rare[j & 1][eb/4][eb%4][pt & 3]), p.rows + size_t(h[0] + __popc(h[1] & (bit - 1))) * 8 + 2*(pt & 3));
    };
    const auto data = [&](int j)
    {
        #pragma unroll
        for (int i = 0; i < BM / AR; ++i)
            if (j < an && row0 + ar + AR*i < m)
                pqx_cp16z_u32(shared(&sm.a[j & 1][ar + AR*i][8*ac]), x + (xo + int64_t(AR*i) * p.k + 32*E*j), true);
        #pragma unroll
        for (int i = 0; i < C; i += TC)
            if (j < tn && tc + i < C)
            {
                const void* q = reinterpret_cast<const char*>(p.tiles) + (to + int64_t(j) * tiles_n * (2*E * C * W) + i*W);
                const uint32_t d = shared(sm.tile[j & 1][ts / 4][ts % 4]) + (tc + i) * W;
                if constexpr (W == 8) pqx_cp8z_u32(d, q, true);
                else pqx_cp16z_u32(d, q, true);
            }
    };
    if (copies)
    {
        head(0);
        head(1);
        data(0);
        pqx_cp_commit();
        pqx_cp_wait<0>();
    }
    if (tid < p.span) sm.scale[tid] = mx_scale(p, p.lo + tid);
    for (int c = (m - row0) * AC + tid; c < BM * AC; c += kMxThreads)
        #pragma unroll
        for (int i = 0; i < 2; ++i) *reinterpret_cast<uint4*>(&sm.a[i][c / AC][8 * (c % AC)]) = make_uint4(0, 0, 0, 0);
    __syncthreads();
    if (copies)
    {
        rare(0);
        pqx_cp_commit();
    }

    const MxScale ea = sm.scale[(p.common & 255) - p.lo], ec = sm.scale[(p.common >> 8) - p.lo];
    const MxFast fa = mx_fast<BF16>(ea), fb = mx_fast<BF16>(ec);
    int differ = 0;
    #pragma unroll
    for (int i = tid * 2; i < 1024; i += 512)       // warps 0 .. 7 cover every byte sum at both common exponents
    {
        const uint32_t bits = 0x64016400u + uint32_t(i) * 0x10001u;
        differ |= mx_cw2<BF16>(bits, ea) != mx_cw2<BF16>(bits, fa) || mx_cw2<BF16>(bits, ec) != mx_cw2<BF16>(bits, fb);
    }
    const bool exact = __syncthreads_or(differ);

    // The loop constants of a lane stay in registers.
    const MxLane<K4> ring(lane, (warp >> 2) & 1);
    uint32_t col = (warp & 4) * 2 + lane/4, wn = warp & 3, sa = shared(&sm.a[0][lane & 15][(lane & 16)/2]);
    uint32_t lo = ring.lo, hi = ring.hi, shift = ring.shift;
    pqx_reg_fence(lo, hi);
    pqx_reg_fence(shift, col);
    pqx_reg_fence(sa, wn);
    // Bit kb selects the second common exponent of exponent row kb of step j, and bit E + kb marks an exception.
    const auto look = [&](int j)
    {
        uint32_t f = 0;
        const auto row = [&](int kb)
        {
            const uint32_t* h = sm.head[j & 1][kb][wn];
            const uint32_t t = uint32_t(E*j + kb) * tiles_n + nt;
            f |= (((h[2] >> ((t & 1) * 16 + col)) & 1) | (((h[1] >> (t & 31)) & 1) << E)) << kb;
        };
        if (E*(j + 1) <= rows_k)
            #pragma unroll
            for (int kb = 0; kb < E; ++kb) row(kb);
        else
            #pragma unroll 1
            for (int kb = 0; E*j + kb < rows_k; ++kb) row(kb);
        return f;
    };
    float acc[BM / 16][4]{};
    uint32_t next = active ? look(0) : 0;
    #pragma unroll 1
    for (int j = 0; j < steps; ++j)
    {
        if (copies) pqx_cp_wait<0>();
        __syncthreads();                // the copies of the last step have landed, and the slots of step j - 1 are free
        if (copies)
        {
            data(j + 1);
            rare(j + 1);
            head(j + 2);
            pqx_cp_commit();
        }
        if (!active) continue;
        const uint32_t flags = next;
        next = look(j + 1);
        const auto word = [&](int ks) { const auto& t = sm.tile[j & 1][ks][wn]; return pqx_ring_fshr(t[hi], t[lo], shift); };
        const auto tile = [&](int ks, uint32_t w, const auto& scale)
        {
            uint32_t v[2];
            MxLane<K4>::template fragment<BF16>(w, scale, v);
            #pragma unroll
            for (int r = 0; r < BM / 16; ++r)
            {
                uint32_t a[4];              // rows 16 r .. + 15 by the 16 inputs of tile ks
                pqx_ldmatrix_x4_u32(a[0], a[1], a[2], a[3], sa + (j & 1) * sizeof sm.a[0] + r * 16 * sizeof sm.a[0][0] + 32*ks);
                float (&d)[4] = acc[r];
                if constexpr (BF16) pqx_mma_m16n8k16_bf16(d, a, v);
                else pqx_mma_m16n8k16_f32(d[0], d[1], d[2], d[3], a[0], a[1], a[2], a[3], v[0], v[1]);
            }
        };
        const auto slow = [&](int kb)
        {
            const int e = (flags >> (E + kb)) & 1 ? reinterpret_cast<const uint8_t*>(sm.rare[j & 1][kb][wn])[col]
                                                  : (p.common >> ((flags >> kb) & 1) * 8) & 255;
            return sm.scale[e - p.lo];
        };
        // One basic block per full step: the products run while the next fragments decode.
        const auto step = [&](const auto& scale)
        {
            uint32_t w[2*E];
            #pragma unroll
            for (int ks = 0; ks < 2*E; ++ks) w[ks] = word(ks);
            #pragma unroll
            for (int ks = 0; ks < 2*E; ++ks) tile(ks, w[ks], scale(ks / 2));
        };
        if (E*(j + 1) > rows_k)
            #pragma unroll 1
            for (int ks = 0; ks < 2*(rows_k - E*j); ++ks) tile(ks, word(ks), slow(ks / 2));
        else if ((flags >> E) || exact) step(slow);
        else step([&](int kb) { return (flags >> kb) & 1 ? fb : fa; });
    }
    if (!active) return;
    #pragma unroll
    for (int i = 0; i < BM / 8; ++i)
    {
        const int r = row0 + 8*i + lane/4;
        if (r < m) *reinterpret_cast<float2*>(out + int64_t(r)*p.n + 16*nt + (warp & 4) * 2 + 2*(lane & 3)) = make_float2(acc[i/2][i%2*2], acc[i/2][i%2*2 + 1]);
    }
}

template <int BM>
__device__ __forceinline__ void mx_linear_body(const MxDecode& p, const uint32_t* x, float* out, int m)
{
    __shared__ MxSmem<BM> sm;
    const auto* v = reinterpret_cast<const uint16_t*>(x);
    MX_K4_SWITCH(p.q, if (p.bf16) mx_rows<BM, K4, true>(p, v, out, m, sm); else mx_rows<BM, K4, false>(p, v, out, m, sm));
}

// One warp decodes one 32 x 16 block.
template <int K4, bool BF16>
__device__ __forceinline__ void mx_store(const MxDecode& p, int t, uint16_t* out)
{
    const int lane = threadIdx.x & 31, tiles_n = p.n / 16, kb = t / tiles_n, nt = t % tiles_n;
    uint32_t w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)                 // every load precedes the first store
    {
        const MxLane<K4> ring(lane, i/2);
        const uint32_t* tile = p.tiles + (int64_t(2*kb + i%2) * tiles_n + nt) * 2 * K4;
        w[i] = pqx_ring_fshr(tile[ring.hi], tile[ring.lo], ring.shift);
    }
    const uint16_t* h = p.pages + t/32 * mx4::page_words;
    const uint32_t mask = reinterpret_cast<const uint32_t*>(h)[1], bit = 1u << (t & 31);
    const uint32_t sel = h[4 + (t & 31)];
    const uint8_t* e = nullptr;
    if (mask & bit) e = reinterpret_cast<const uint8_t*>(p.rows + size_t(*reinterpret_cast<const uint32_t*>(h) + __popc(mask & (bit - 1))) * 8);
    MxScale s[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) s[i] = mx_scale(p, e ? e[8*i + lane/4] : (p.common >> ((sel >> (8*i + lane/4)) & 1) * 8) & 255);
    #pragma unroll
    for (int i = 0; i < 4; ++i)
    {
        uint32_t b[2];
        MxLane<K4>::template fragment<BF16>(w[i], s[i/2], b);
        auto* dst = reinterpret_cast<uint32_t*>(out + int64_t(16*nt + 8*(i/2) + lane/4) * p.k + 32*kb + 16*(i%2) + 2*(lane & 3));
        dst[0] = b[0];
        dst[4] = b[1];
    }
}
#endif

__global__ __launch_bounds__(256) void mx_decode(MxDecode p, uint16_t* out)
{
#if PQX_NATIVE_PTX
    const int64_t t = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (t >= int64_t(p.k / 32) * (p.n / 16)) return;
    MX_K4_SWITCH(p.q, if (p.bf16) mx_store<K4, true>(p, int(t), out); else mx_store<K4, false>(p, int(t), out));
#endif
}

__global__ __launch_bounds__(kMxThreads, 2) void mx_linear(MxDecode p, const uint32_t* x, float* out, int m)
{
#if PQX_NATIVE_PTX
    mx_linear_body<kMxRows>(p, x, out, m);
#endif
}

__global__ __launch_bounds__(kMxThreads, kMxWideBlocks) void mx_linear_wide(MxDecode p, const uint32_t* x, float* out, int m)
{
#if PQX_NATIVE_PTX
    mx_linear_body<kMxWideRows>(p, x, out, m);
#endif
}
