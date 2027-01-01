#pragma once

// SPDX-License-Identifier: MIT
// MXL1 serving kernels. The rate and the element type are template parameters, and one exponent lookup serves a whole
// 32 x 16 block. mx_rows keeps one FP32 accumulator chain per output in K order, so the result does not depend on the
// grid, the block shape or the row count, and no partial sums or workspace exist.
#include "urtq/mxfp4_codeword.cuh"
#include "urtq/urtq_mma.cuh"

constexpr int kMxRows = 16, kMxWideRows = 128;      // rows of one block of mx_linear and mx_linear_wide
constexpr int kMxWideCall = 32;                     // mx_linear serves calls of up to 32 rows faster
constexpr int kMxThreads = PQX_HIP ? 128 : 320;     // HIP: a wave for each column tile. CUDA: 8 warps decode and multiply, 2 copy
// Two blocks per SM leave 96 registers per thread. The wide kernel would spill there on SM80 and SM90, which never launch it.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 1000
constexpr int kMxWideBlocks = 1;
#else
constexpr int kMxWideBlocks = 2;
#endif

#if PQX_NATIVE_PTX || PQX_HIP
// A dense call. Row r of a call reads input row row(r), or nothing if that is negative.
struct MxDense
{
    static constexpr bool dense = true;
    float* out;
    int m;
    __device__ __forceinline__ int row(int r) const { return r < m ? r : -1; }
};

// The place of sum i of a lane: the row in its block and the output column. False if the thread has no sums.
__device__ __forceinline__ bool mx_place(int n, int i, int& r, int& c)
{
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
#if PQX_HIP
    const int nt = blockIdx.x * 4 + warp;
    urtq_acc_pos(lane, i & 7, r, c);
    r += 16 * (i >> 3);
#else
    const int nt = blockIdx.x * 4 + (warp & 3);
    r = 8 * (i >> 1) + lane/4;
    c = (warp & 4) * 2 + 2*(lane & 3) + (i & 1);
    if (warp >= 8) return false;
#endif
    c += 16*nt;
    return c < n;
}

__device__ __forceinline__ MxScale mx_scale(const MxDecode& p, int e)
{
    const uint32_t unit = uint32_t(e) << 23;
    return mx_scale(reinterpret_cast<const float*>(p.plane + mx4::header_words)[e - p.lo], unit);
}

#if !PQX_HIP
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

#endif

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

#if PQX_HIP
// A block has one wave for each of its 4 column tiles. A step has one exponent row: two tiles of 16 inputs. A wave decodes the words
// from global memory into registers, one step ahead. The waves share the inputs of a step in one of two buffers.
constexpr int kMxChunks = 4;                        // 16 B chunks of a row in a step
template <int BM>
struct MxSmem
{
    pqx_v4u a[2][BM][kMxChunks];
    MxScale scale[mx4::max_e - mx4::min_e + 1];
};

// The place of chunk c of row r: the loads of one WMMA use all banks evenly
__device__ __forceinline__ int mx_bank(int r, int c) { return c ^ ((r >> 1) & 3); }

// Loads at a 32-bit byte offset from an address that is the same for the whole block: no 64-bit addition for each lane
template <class T>
__device__ __forceinline__ T mx_at(const void* base, uint32_t byte) { return *reinterpret_cast<const T*>(static_cast<const char*>(base) + byte); }

// The page words of block t of the group of four blocks that starts at block first. The address of an exception row depends on them, so they
// load one step before the exponent.
struct MxHead
{
    uint32_t before, mask, select;
};

__device__ __forceinline__ MxHead mx_head(const MxDecode& p, int first, int t)
{
    const uint16_t* page = p.pages + size_t(first >> 5) * mx4::page_words;
    const uint32_t at = uint32_t((t >> 5) - (first >> 5)) * (2 * mx4::page_words);
    return {mx_at<uint32_t>(page, at), mx_at<uint32_t>(page, at + 4), mx_at<uint16_t>(page, at + 8 + 2 * (t & 31))};
}

__device__ __forceinline__ int mx_exponent(const MxDecode& p, const MxHead& h, int t, int c)
{
    const uint32_t bit = 1u << (t & 31);
    if (h.mask & bit) return reinterpret_cast<const uint8_t*>(p.rows + size_t(h.before + __popc(h.mask & (bit - 1))) * 8)[c];
    return (p.common >> ((h.select >> c) & 1) * 8) & 255;
}

// The four value pairs of a lane in column lane % 16 of its tile: the offsets of two words from the first tile of the block, and the shifts
template <int K4>
struct MxPairs
{
    uint32_t lo[4], hi[4], shift[4], gap;
    __device__ __forceinline__ MxPairs(int lane, int wave)
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t m = pqx_pair_meta_k4(K4, urtq_hip_wmma_b_stream_pos(lane, i));
            lo[i] = 8*K4 * wave + 4 * (m & 63u);
            hi[i] = 8*K4 * wave + 4 * ((m >> 6) & 63u);
            shift[i] = (m >> 12) & 31u;
            gap = m >> 17;                          // the same for all four
        }
    }
    __device__ __forceinline__ void load(const uint32_t* tile, uint32_t (&w)[8]) const
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i) { w[2*i] = mx_at<uint32_t>(tile, lo[i]); w[2*i + 1] = mx_at<uint32_t>(tile, hi[i]); }
    }
    template <bool BF16>
    __device__ __forceinline__ void values(const uint32_t (&w)[8], const MxScale& s, uint32_t (&b)[4]) const
    {
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t v = pqx_ring_fshr(w[2*i + 1], w[2*i], shift[i]);
            b[i] = mx_cw2<BF16>(pqx_bytesum2(urtq_hash((v >> gap) & 65535u), urtq_hash(v & 65535u), 0x64006400u), s);
        }
    }
};

// acc += the 16 inputs of tile ks of a buffer times the pairs of the lane, for 16 rows from row0
template <bool BF16>
__device__ __forceinline__ pqx_v8f mx_wmma(const pqx_v4u (*a)[kMxChunks], int row0, int ks, const uint32_t (&b)[4], pqx_v8f acc)
{
    const int lane = threadIdx.x & 31, r = row0 + (lane & 15);
#if defined(__GFX11__)
    uint32_t peer[4], full[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) peer[i] = pqx_shfl_xor(b[i], 16);
    urtq_gfx11_combine_b16(lane, b, peer, full);
    const pqx_v4u in[2] = {a[r][mx_bank(r, 2*ks)], a[r][mx_bank(r, 2*ks + 1)]};
    using V = std::conditional_t<BF16, pqx_v16y, pqx_v16h>;
#else
    const uint32_t (&full)[4] = b;
    const pqx_v4u in[1] = {a[r][mx_bank(r, 2*ks + (lane >> 4))]};
    using V = std::conditional_t<BF16, pqx_v8y, pqx_v8h>;
#endif
    V u, v;
    __builtin_memcpy(&u, in, sizeof u);
    __builtin_memcpy(&v, full, sizeof v);
    if constexpr (BF16) return pqx_wmma_bf16(u, v, acc);
    else return pqx_wmma_f16(u, v, acc);
}

// The products of the BM rows of a block over all K
template <int BM, int K4, bool BF16, class Rows>
__device__ __forceinline__ void mx_rows(const MxDecode& p, const uint16_t* x, const Rows& in, MxSmem<BM>& sm)
{
    constexpr int NA = (BM * kMxChunks + kMxThreads - 1) / kMxThreads;                      // chunks of a thread
    int tid = threadIdx.x;
    if constexpr (!Rows::dense) tid = in.tid;
    const int lane = tid & 31, tiles_n = p.n / 16, steps = p.k / 32, nt = blockIdx.x * 4 + tid / 32, row0 = blockIdx.y * BM;
    const bool active = nt < tiles_n;
    const MxPairs<K4> pairs(lane, tid / 32);
    if (tid < p.span) sm.scale[tid] = mx_scale(p, p.lo + tid);
    const uint16_t* row[NA];
    #pragma unroll
    for (int i = 0; i < NA; ++i)
    {
        const int c = tid + kMxThreads*i, r = c / kMxChunks < BM ? in.row(row0 + c / kMxChunks) : -1;
        row[i] = r < 0 ? nullptr : x + int64_t(r) * p.k + 8 * (c % kMxChunks);
    }
    const auto tiles = [&](int j) { return p.tiles + (int64_t(2*j) * tiles_n + int64_t(blockIdx.x) * 4) * 2*K4; };     // the first tile of step j
    // In pass j the products of step j run. The pass loads the inputs of step j + 2 and the words of step j + 1, and copies the inputs of
    // step j + 1 from registers to the other buffer. So no pass waits for its own loads.
    pqx_v4u a[NA]{};
    uint32_t w0[8]{}, w1[8]{};
    MxHead head{};
    int e = p.lo;
    pqx_v8f acc[BM / 16]{};
    #pragma unroll 1
    for (int j = -2; j < steps; ++j)
    {
        uint32_t b0[4], b1[4];
        if (j >= 0)
        {
            const MxScale s = sm.scale[e - p.lo];
            pairs.template values<BF16>(w0, s, b0);
            pairs.template values<BF16>(w1, s, b1);
        }
        const int n = j + 1;
        if (n >= 0 && n < steps)
            #pragma unroll
            for (int i = 0; i < NA; ++i)
            {
                const int c = tid + kMxThreads*i, r = c / kMxChunks;
                if (r < BM) sm.a[n & 1][r][mx_bank(r, c % kMxChunks)] = a[i];
            }
        const int f = j + 2;
        if (f < steps)
            #pragma unroll
            for (int i = 0; i < NA; ++i) a[i] = row[i] ? *reinterpret_cast<const pqx_v4u*>(row[i] + 32*f) : pqx_v4u{};
        if (active && n >= 0 && n < steps)
        {
            e = mx_exponent(p, head, n*tiles_n + nt, lane & 15);
            const uint32_t* t = tiles(n);
            pairs.load(t, w0);
            pairs.load(t + int64_t(tiles_n) * 2*K4, w1);
        }
        if (active && f < steps) head = mx_head(p, f*tiles_n + blockIdx.x * 4, f*tiles_n + nt);
        if (j >= 0 && active)
        {
            #pragma unroll
            for (int i = 0; i < BM / 16; ++i) acc[i] = mx_wmma<BF16>(sm.a[j & 1], 16*i, 0, b0, acc[i]);
            #pragma unroll
            for (int i = 0; i < BM / 16; ++i) acc[i] = mx_wmma<BF16>(sm.a[j & 1], 16*i, 1, b1, acc[i]);
        }
        __syncthreads();                            // the next buffer is complete, and this one is free
    }
    if (!active) return;
    #pragma unroll
    for (int i = 0; i < BM / 2; ++i)
        if constexpr (Rows::dense)
        {
            int r, c;
            mx_place(p.n, i, r, c);
            if (row0 + r < in.m) in.out[int64_t(row0 + r)*p.n + c] = acc[i >> 3][i & 7];
        }
        else in.sums[i] = acc[i >> 3][i & 7];
}
#else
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
template <int BM, int K4, bool BF16, class Rows>
__device__ __forceinline__ void mx_rows(const MxDecode& p, const uint16_t* x, const Rows& in, MxSmem<BM>& sm)
{
    constexpr int E = MxSmem<BM>::E, C = urtq_chunks<K4>, W = K4 % 2 ? 8 : 16;      // C chunks of W bytes per tile
    constexpr int S = BM > 16 ? 256 : 64;                                           // copy threads
    constexpr int AC = 4*E, AR = S / AC, T = 8*E, TC = S / T;                       // each takes every AR-th row and TC-th chunk
    int tid = threadIdx.x;
    if constexpr (!Rows::dense) tid = in.tid;
    const int lane = tid & 31, warp = tid >> 5;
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
    int64_t routed[BM / AR];                        // the first input of each row of a copy thread, or -1
    if constexpr (!Rows::dense)
        #pragma unroll
        for (int i = 0; AR*i < Rows::rows && i < BM / AR; ++i)
        {
            const int r = copies ? in.row(row0 + ar + AR*i) : -1;
            routed[i] = r < 0 ? -1 : int64_t(r) * p.k + 8*ac;
        }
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
            if constexpr (Rows::dense)
            {
                if (j < an && row0 + ar + AR*i < in.m)
                    pqx_cp16z_u32(shared(&sm.a[j & 1][ar + AR*i][8*ac]), x + (xo + int64_t(AR*i) * p.k + 32*E*j), true);
            }
            else if (AR*i < Rows::rows && j < an && routed[i] >= 0)
                pqx_cp16z_u32(shared(&sm.a[j & 1][ar + AR*i][8*ac]), x + (routed[i] + 32*E*j), true);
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
    int c = tid;
    if constexpr (Rows::dense) c = (in.m - row0) * AC + tid;
    for (; c < BM * AC; c += kMxThreads)
        if (Rows::dense || in.row(row0 + c / AC) < 0)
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
    if constexpr (Rows::dense)
        #pragma unroll
        for (int i = 0; i < BM / 8; ++i)
        {
            const int r = row0 + 8*i + lane/4;
            if (r < in.m) *reinterpret_cast<float2*>(in.out + int64_t(r)*p.n + 16*nt + (warp & 4) * 2 + 2*(lane & 3)) = make_float2(acc[i/2][i%2*2], acc[i/2][i%2*2 + 1]);
        }
    else
        #pragma unroll
        for (int i = 0; i < BM / 4; ++i) in.sums[i] = acc[i >> 2][i & 3];
}
#endif

template <int BM>
__device__ __forceinline__ void mx_linear_body(const MxDecode& p, const uint32_t* x, float* out, int m)
{
    __shared__ MxSmem<BM> sm;
    const auto* v = reinterpret_cast<const uint16_t*>(x);
    const MxDense in{out, m};
    MX_K4_SWITCH(p.q, if (p.bf16) mx_rows<BM, K4, true>(p, v, in, sm); else mx_rows<BM, K4, false>(p, v, in, sm));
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
#if PQX_NATIVE_PTX || PQX_HIP
    const int64_t t = int64_t(blockIdx.x) * 8 + threadIdx.x / 32;
    if (t >= int64_t(p.k / 32) * (p.n / 16)) return;
    MX_K4_SWITCH(p.q, if (p.bf16) mx_store<K4, true>(p, int(t), out); else mx_store<K4, false>(p, int(t), out));
#endif
}

__global__ __launch_bounds__(kMxThreads, 2) void mx_linear(MxDecode p, const uint32_t* x, float* out, int m)
{
#if PQX_NATIVE_PTX || PQX_HIP
    mx_linear_body<kMxRows>(p, x, out, m);
#endif
}

__global__ __launch_bounds__(kMxThreads, kMxWideBlocks) void mx_linear_wide(MxDecode p, const uint32_t* x, float* out, int m)
{
#if PQX_NATIVE_PTX || PQX_HIP
    mx_linear_body<kMxWideRows>(p, x, out, m);
#endif
}
