#pragma once

// SPDX-License-Identifier: MIT
// The tail-biting trellis search of MXL1: two passes of 256 slots over the 65,536 states. The cost of a state is the FP32 value
// fma(d, d, cost before it) with d = fma(level, gain, -(x * gain)), and the first of equal candidates wins. These costs and ties
// define the output. The order of the work and the storage do not. The first pass starts at slot 128 and gives the boundary state.
// The second pass starts at slot 0 in this state and must end in it.
#include "urtq_encode/urtq_viterbi.cuh"
#include "urtq/mxfp4_codeword.cuh"

struct MxSearch
{
    const float *x, *gain;
    const uint8_t* exponents;
    uint32_t* packed;
    float* values;
    uint32_t* history;                      // the winners of one pass, or of two if a block has more tiles: [256 slots, 512 threads, 2]
    uint32_t* status;
    const uint16_t* plane;
    int64_t words;
    int tiles;
};

// Each of the 512 threads owns 128 states: hi (H bits, the widest symbol of the rate), the thread (9 bits), lo (L bits).
constexpr int kMxOwners = 512, kMxOwned = 7, kMxPage = 2 * kMxOwners, kMxRegion = 4 * kMxOwners + 16;
constexpr int mx_high(int q) { return (q + 3) / 4; }
// Words of the costs before the even slots and before the odd ones. Rate 8 has no room for both and updates one array.
constexpr int mx_even(int q) { return (65536 >> (q / 4)) / (4 * kMxOwners) * kMxRegion; }
constexpr int mx_odd(int q) { return q == 8 ? 0 : 8192 / (4 * kMxOwners) * kMxRegion; }

#if PQX_NATIVE_PTX && PQX_ACT_NATIVE
// The encoder only reads the stretch table. Check its extent before reading an entry.
__device__ __forceinline__ bool mx_has_stretch(const MxSearch& p, int e)
{
    const int lo = p.plane[2] & 255, span = p.plane[2] >> 8;
    if (p.plane[0] != 0x584d || p.plane[1] != 0x314c || lo < mx4::min_e || lo + span > mx4::max_e + 1 ||
        e < lo || e >= lo + span || mx4::header_words + 2*span > p.words) return false;
    const float u = __uint_as_float(uint32_t(e) << 23), s = mx4::stretch(p.plane, e);
    return s >= mx4::reach*u && s <= mx4::max_stretch*u;
}

// A quad is four states with one lo that are candidates of one destination: two bits of hi differ, and top has the other bits. For
// value r of a quad, r >> 1 is the higher one of the two bits. The lower one alternates with the lowest bit of top: then the operands
// of a minimum are in different register banks. Quad top << L | lo is in two words of a thread. Word i has the levels of the values
// 2 i and 2 i + 1 as FP8 E5M2, the high bytes of FP16: bytes 0 and 1 for one exponent, bytes 2 and 3 for the other one.
constexpr int kMxQuads = 32;
template <int H> __host__ __device__ constexpr int mx_hi(int top, int r)
{
    const int odd = top & 1;
    return H == 2 ? r : (top >> 1) << 3 | (r >> 1) << 2 | ((r & 1) ^ odd) << 1 | odd;
}
template <int H>
__device__ __forceinline__ void mx_levels(uint32_t (&code)[kMxQuads][2], uint32_t t, float stretch, int e, bool upper)
{
    constexpr int L = kMxOwned - H;
    const MxScale scale = mx_scale(stretch * __uint_as_float(uint32_t(254 - e) << 23), 127u << 23);
    const uint32_t bytes = upper ? 0x7510u : 0x3275u;
    #pragma unroll
    for (int i = 0; i < 2 * kMxQuads; ++i)
    {
        // No level has bit 0, so this keeps t. But each group of words must wait for the last one, and few registers are free.
        if (i && !(i & 7)) t |= code[(i >> 1) - 1][1] & 0x01010101u;
        const auto hash = [&] (int r) { return urtq_hash(uint32_t(mx_hi<H>(i >> (L + 1), r)) << (16 - H) | t << L | ((i >> 1) & ((1 << L) - 1))); };
        uint32_t& w = code[i >> 1][i & 1];
        w = __byte_perm(w, mx_cw2<false>(pqx_bytesum2(hash(2*(i & 1)), hash(2*(i & 1) + 1), 0x64006400u), scale), bytes);
    }
}

// The operands of one slot: the gain in units of the exponent, x times the gain, and how a thread gets the levels of the exponent
struct MxSlot
{
    float gain, target;
    uint32_t pick, bytes;
};
// The levels of a quad. The matrix unit and the permutes with additions to zero take half of the quads each: one alone is slower.
// Rate 8 holds the costs of its 32 destinations in registers and has none left for the matrix unit.
__device__ __forceinline__ void mx_unpack(float (&y)[4], const uint32_t (&code)[2], bool matrix, const MxSlot& s)
{
    if (matrix) pqx_mma_m16n8k16_e5m2(y, code, s.pick);
    else
        #pragma unroll
        for (int i = 0; i < 2; ++i)
        {
            const uint32_t w = pqx_prmt(code[i], 0u, s.bytes);
            y[2*i] = pqx_add_f16(uint16_t(w), 0.f);
            y[2*i + 1] = pqx_add_f16(uint16_t(w >> 16), 0.f);
        }
}

// The word of cost p. A region holds four neighbours of each thread, so a warp stores dense rows. The skew of the regions keeps the
// loads of a warp within two rows. The map is linear in the bits of p: the terms of the thread and of the constants add.
template <int L> __host__ __device__ constexpr int mx_at(int p)
{
    return (p >> (9 + L) << (L - 2) | ((p >> 2) & ((1 << (L - 2)) - 1))) * kMxRegion + ((p >> L) & (kMxOwners - 1)) * 4 + (p & 3);
}
// The place of the winner of destination n of a thread in its two words, for B-bit winners
template <int B> __host__ __device__ constexpr int mx_bit(int n) { return B == 3 ? 32*(n >> 3) + 3*(n & 7) : n*B; }

// The value of s[0 .. 2^N) at the index with the bits bit[0 .. N), the highest one first
template <int N>
__device__ __forceinline__ float mx_pick(const float* s, const bool* bit)
{
    if constexpr (N == 0) return s[0];
    else
    {
        float half[1 << (N - 1)];
        #pragma unroll
        for (int i = 0; i < 1 << (N - 1); ++i) half[i] = bit[0] ? s[i + (1 << (N - 1))] : s[i];
        return mx_pick<N - 1>(half, bit + 1);
    }
}
// w is the tree of the minima of 2^B costs. Bit K - 1 of the first index with the least cost w[1]: the left child on level K lacks it.
template <int K, int B>
__device__ __forceinline__ void mx_first(const float* w, bool* bit)
{
    float s[1 << (K - 1)];
    #pragma unroll
    for (int i = 0; i < 1 << (K - 1); ++i) s[i] = w[(1 << K) + 2*i];
    bit[K - 1] = w[1] < mx_pick<K - 1>(s, bit);
    if constexpr (K < B) mx_first<K + 1, B>(w, bit);
}

// One slot, after a slot of A bits, with B-bit candidates. The costs go from src to dst, and the winners to history.
template <int H, int A, int B, bool Record>
__device__ __forceinline__ void mx_step(uint32_t t, const uint32_t (&code)[kMxQuads][2], const float (&kept)[2][4], const MxSlot& s,
                                        const float* src, float* dst, uint32_t* history)
{
    constexpr int L = kMxOwned - H, X = H - B, N = 1 << (kMxOwned - B), hold = H == 2 ? N : 8;
    const float* const from = src + mx_at<L>((t << L) >> A);
    float* const to = dst + 4*t;
    uint32_t word = 0;
    float best[hold], m[1 << B];
    const auto store = [&] (int n, const float* v) {
        *reinterpret_cast<float4*>(to + mx_at<L>(n >> L << (9 + L) | (n & ((1 << L) - 1)))) = make_float4(v[0], v[1], v[2], v[3]);
    };
    #pragma unroll
    for (int n = 0; n < N; ++n)                                                 // the destinations of this thread
    {
        const int d = n >> L, lo = n & ((1 << L) - 1);
        if (n % (A == 2 ? 4 : 8) == 0)                                          // these destinations share the costs before them
            #pragma unroll
            for (int c = 0; c < 1 << B; ++c) m[c] = from[mx_at<L>(((c << X | d) << (9 + L) | lo) >> A)];
        float w[2 << B];
        #pragma unroll
        for (int j = 0; j < 1 << (B - 2); ++j)
        {
            const int top = X ? 2*j + d : j;
            float y[4];
            if (H == 3 && lo == 0)
                #pragma unroll
                for (int r = 0; r < 4; ++r) y[r] = kept[top & 1][r];
            else mx_unpack(y, code[top << L | lo], H != 2 && !(lo & 2), s);
            #pragma unroll
            for (int r = 0; r < 4; ++r)
            {
                const int c = mx_hi<H>(top, r) >> X;
                const float delta = fmaf(y[r], s.gain, -s.target);
                w[(1 << B) + c] = fmaf(delta, delta, m[c]);
            }
        }
        #pragma unroll
        for (int i = (1 << B) - 1; i > 0; --i) w[i] = fminf(w[2*i], w[2*i + 1]);
        best[n % hold] = w[1];
        if constexpr (Record)
        {
            bool bit[B];
            mx_first<1, B>(w, bit);
            #pragma unroll
            for (int i = 0; i < B; ++i) if (bit[i]) word |= 1u << ((mx_bit<B>(n) & 31) + B - 1 - i);
            if (n == N - 1 || mx_bit<B>(n + 1) == 32) { history[mx_bit<B>(n) >> 5] = word; word = 0; }
        }
        if (H != 2 && (n & 3) == 3) store(n - 3, best + (n & 4));
    }
    if (H == 2)
    {
        __syncthreads();
        #pragma unroll
        for (int n = 0; n < N; n += 4) store(n, best + n);
    }
}

// The path of a pass goes backwards from its last state. Each slot needs the word of the history for the state after it, so one round
// trip to the memory. The steps run in the slots of the next pass of the block: a step takes the word that the step before asked for.
struct alignas(16) MxPath
{
    uint32_t state, word;
    int r, tile;                            // the slot of the next step or -1; the tile of a first pass, ~tile of a second one
    const uint32_t* history;                // null after the end of a pass has used the path
    uint32_t* states;
};
struct MxShared
{
    float2 slot[256];                       // the gain in units of the exponent, and x times the gain
    uint8_t exponent[16];
    MxPath path;
    uint32_t best, rank, bad, zero;
    int turn;
};
template <int Q, int R>                     // R = r mod 4
__device__ __forceinline__ void mx_ask(MxPath& path, uint32_t state, const uint32_t* history, int r)
{
    constexpr int L = kMxOwned - mx_high(Q);
    const uint32_t n = mx_bit<pqx_k4_width(Q, R + 1)>((state >> (9 + L)) << L | (state & ((1 << L) - 1)));
    path.state = state;
    path.r = r;
    pqx_cp4_u32(static_cast<uint32_t>(__cvta_generic_to_shared(&path.word)),
                history + int64_t(r) * kMxPage + (2 * ((state >> L) & (kMxOwners - 1)) + (n >> 5)));
    pqx_cp_commit();
}
template <int Q, int R>
__device__ __forceinline__ void mx_follow(MxPath& path)
{
    constexpr int L = kMxOwned - mx_high(Q), B = pqx_k4_width(Q, R + 1);
    pqx_cp_wait<0>();
    const uint4 v = *reinterpret_cast<const uint4*>(&path);
    const int r = v.z;
    if (r < 0) return;
    const uint32_t n = mx_bit<B>((v.x >> (9 + L)) << L | (v.x & ((1 << L) - 1)));
    const uint32_t s = v.x | ((v.y >> (n & 31)) & ((1u << B) - 1)) << (16 - B);
    path.states[r] = s;
    if (R || r) mx_ask<Q, (R + 3) & 3>(path, s >> pqx_k4_width(Q, R), path.history, r - 1);
    else { path.state = s >> pqx_k4_width(Q, R); path.r = -1; }
}
template <int Q>
__device__ __forceinline__ void mx_finish(MxPath& path)
{
    #pragma unroll 1
    while (path.r >= 0)
    {
        mx_follow<Q, 3>(path);
        mx_follow<Q, 2>(path);
        mx_follow<Q, 1>(path);
        mx_follow<Q, 0>(path);
    }
}
#endif

template <int Q>
__global__ __launch_bounds__(kMxOwners, 1) void mx_search(MxSearch p)
{
#if PQX_NATIVE_PTX && PQX_ACT_NATIVE
    constexpr int H = mx_high(Q), L = kMxOwned - H, N = 65536 >> pqx_k4_width(Q, 0);
    extern __shared__ __align__(16) float mx_cost[];
    __shared__ MxShared shared;                                                 // one object: one base address
    auto& [slot, exponent, path, best, rank, bad, zero, turn] = shared;
    const uint32_t t = threadIdx.x;
    // This thread and the pass, but new values for the compiler: it must keep nothing of a pass in registers across the slots.
    const auto self = [&] { return threadIdx.x + *const_cast<volatile uint32_t*>(&zero); };
    const auto pass = [&] { return *const_cast<volatile int*>(&turn); };
    const auto states = [&] (int tile) { return reinterpret_cast<uint32_t*>(p.values) + int64_t(tile)*256; };
    const auto boundary = [&] (int tile) { return p.packed + int64_t(tile)*2*Q; };
    uint32_t code[kMxQuads][2], held = 0;                                       // held: the exponents in code, the present one first, then its half
    #pragma unroll
    for (int f = 0; f < kMxQuads; ++f) code[f][0] = code[f][1] = 0;
    if (!t) { zero = turn = 0; path = {0, 0, -1, 0, nullptr, nullptr}; }
    __syncthreads();

    // The first passes of all tiles of this block, then the second ones. Then the path of a pass is ready before a pass needs its end.
    const int grid = gridDim.x, tiles = (p.tiles - 1 - int(blockIdx.x)) / grid + 1;
    uint32_t* const pages = p.history + int64_t(blockIdx.x) * (grid < p.tiles ? 2 : 1) * 256 * kMxPage;
    const auto page = [&] { return path.history == pages ? 256 : 0; };          // the half that the path in progress does not use
    // The path in progress is at its start: the boundary of a first pass, and the check of a second one.
    const auto close = [&] {
        if (path.tile >= 0) *boundary(path.tile) = path.state;
        else if (path.state != *boundary(~path.tile)) atomicOr(p.status, kUrtqEncRing);
        path.history = nullptr;
    };
    const auto next = [&] { if (!threadIdx.x) ++turn; __syncthreads(); };
    for (; pass() < 2 * tiles; next())
    {
        {
            const bool first = pass() < tiles;
            const int tile = blockIdx.x + (first ? pass() : pass() - tiles) * grid;
            const uint32_t u = self();
            const auto* const exp = p.exponents + int64_t(tile)*16;
            if (!u) bad = 0;
            __syncthreads();
            if (u < 256)
            {
                const float x = p.x[int64_t(tile)*256 + u], g = p.gain[int64_t(tile)*256 + u];
                if (u < 16) exponent[u] = exp[u];
                slot[u] = {fabsf(g) * __uint_as_float(uint32_t(exp[mx4::column(u)]) << 23), x * g};
                if ((u < 16 && !mx_has_stretch(p, exp[u])) || !(fabsf(x) <= 65504.f && g >= 0.f && g <= 65504.f))
                    atomicOr(&bad, kUrtqEncNonfinite);
            }
            __syncthreads();
            if (bad)
            {
                if (!u) atomicOr(p.status, bad);
                if (u < 2*Q) boundary(tile)[u] = 0;
                if (u < 256) states(tile)[u] = 0x7fc00000u;
                __syncthreads();
                continue;
            }
            if (!first && path.history && path.tile == tile)                    // no pass came between
            {
                __syncthreads();
                if (!u) { mx_finish<Q>(path); close(); }
                __syncthreads();
            }
            const uint32_t start = first ? 0 : *boundary(tile);
            for (uint32_t i = u; i < N; i += kMxOwners) mx_cost[mx_at<L>(i)] = first || i == start ? 0.f : __uint_as_float(0x7f800000u);
            if (!u) best = rank = 0xffffffffu;
        }
        __syncthreads();
        // The slots i mod 256: 128 .. 383 in a first pass, 512 .. 767 in a second one. Four slots share the output column and the exponent.
        #pragma unroll 1
        for (int i = pass() < tiles ? 128 : 512; i % 384; i += 4)
        {
            const int r = i & 255, e = exponent[mx4::column(r)];
            if (e != int(held & 255))
            {
                if (e != int((held >> 8) & 255)) mx_levels<H>(code, t, mx4::stretch(p.plane, e), e, !(held >> 16));
                held = (~held & 0x10000u) | (held & 255) << 8 | e;
            }
            // A matrix multiply with this fragment copies four levels of each thread to itself: output column j takes input 4 (j / 2) + j % 2.
            const uint32_t u = self();
            const int row = page() + r;
            const uint32_t pick = (u & 3) == ((u >> 3) & 3) ? 0x3cu << (8 * ((u >> 2) & 1) + 16 * (held >> 16)) : 0u;
            float kept[2][4];
            if (H == 3)
                #pragma unroll
                for (int top = 0; top < 2; ++top) mx_unpack(kept[top], code[top << L], true, {0, 0, pick, 0});
            const auto four = [&] (auto record) {
                const auto step = [&] (auto index) {
                    constexpr int S = decltype(index)::value;
                    if (!t) mx_follow<Q, 3 - S>(path);
                    // Zero, but for the compiler a value of this slot and thread: it must not unpack the levels for an earlier slot.
                    const float2 v = slot[r + S];
                    const uint32_t nil = __float_as_uint(v.x * __uint_as_float(code[0][0] & 0x01010101u));
                    float *even = mx_cost, *odd = mx_cost + (Q == 8 ? 0 : mx_even(Q));
                    mx_step<H, pqx_k4_width(Q, S), pqx_k4_width(Q, S + 1), decltype(record)::value>(
                        t, code, kept, {v.x, v.y, pick | nil, 0x1404u + ((held | nil) >> 16) * 0x2020u},
                        S & 1 ? odd : even, S & 1 ? even : odd, pages + int64_t(row + S) * kMxPage + 2*t);
                    __syncthreads();
                };
                step(std::integral_constant<int, 0>{});
                step(std::integral_constant<int, 1>{});
                step(std::integral_constant<int, 2>{});
                step(std::integral_constant<int, 3>{});
            };
            if (i < 256) four(std::false_type{});                               // the run-up to the first path
            else four(std::true_type{});
        }
        const uint32_t u = self();
        const bool first = pass() < tiles;
        if (first)
        {
            // The same terminal tie order as urtq_terminal, with nonnegative FP32 costs.
            uint32_t v = 0xffffffffu;
            for (uint32_t i = u; i < N; i += kMxOwners) v = urtq_umin(v, __float_as_uint(mx_cost[mx_at<L>(i)]));
            atomicMin(&best, v);
            __syncthreads();
            for (uint32_t i = u; i < N; i += kMxOwners)
                if (__float_as_uint(mx_cost[mx_at<L>(i)]) == best)
                    atomicMin(&rank, (urtq_brev5((i >> 5) & 31) << 10) | (urtq_brev5(i & 31) << 5) | (i >> 10));
            __syncthreads();
        }
        if (!u)
        {
            const int tile = blockIdx.x + (first ? pass() : pass() - tiles) * grid;
            uint32_t* const history = pages + page() * kMxPage;
            if (path.history) close();
            const uint32_t end = first ? ((rank & 31) << 10) | (urtq_brev5(rank >> 10) << 5) | urtq_brev5((rank >> 5) & 31) : *boundary(tile);
            if (!isfinite(mx_cost[mx_at<L>(end)])) atomicOr(p.status, kUrtqEncCost);
            path.tile = first ? tile : ~tile;
            path.history = history;
            path.states = states(tile);
            mx_ask<Q, 3>(path, end, history, first ? 127 : 255);
        }
        __syncthreads();
    }

    const uint32_t u = self();
    if (!u && path.history) { mx_finish<Q>(path); close(); }
    __syncthreads();
    for (int k = 0; k < tiles; ++k)
    {
        const int tile = blockIdx.x + k * grid;
        const uint32_t* const raw = states(tile);
        const bool good = raw[0] < 65536;                                       // a path, not the output for a bad input
        float value = 0;
        uint32_t word = 0;
        if (good && u < 256)
        {
            const uint32_t s = raw[u], h = urtq_hash(s);
            if (!urtq_ring_link(s, raw[(u + 255) & 255], pqx_k4_width(Q, u))) atomicOr(p.status, kUrtqEncRing);
            value = __low2float(urtq_cw2_e2m1(pqx_bytesum2(h, h, 0x64006400u), p.plane, p.exponents[int64_t(tile)*16 + mx4::column(u)]));
        }
        if (good && u < 2*Q)
        {
            const int begin = 32*u;
            for (int r = 4*(begin/Q); r < 4*((begin+31)/Q+1); ++r)
                for (int j = pqx_k4_end(Q,r); j < pqx_k4_end(Q,r+1); ++j)
                    if (j >= begin && j < begin+32) word = (word << 1) | ((raw[r] >> (pqx_k4_end(Q,r+1)-j-1)) & 1);
        }
        __syncthreads();
        if (good && u < 256) states(tile)[u] = __float_as_uint(value);
        if (good && u < 2*Q) boundary(tile)[u] = word;
        __syncthreads();
    }
#else
    PQX_TRAP();
#endif
}
