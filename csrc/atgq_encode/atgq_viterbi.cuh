#pragma once

// SPDX-License-Identifier: MIT
// Kernel F of pqx_ext._atgq_encode: the canonical ATGQ trellis search, one 1024-thread block per 256-slot ring.
// One metric arithmetic on CUDA and HIP, so both give the same codes: FP16 path metrics, for a candidate state s
//   d = FMA16(C(s), gain, -target);  err = FMA16(d, d, metric[s >> width(slot)])
// and for each destination (the low 16 - width(next slot) bits of s) the smallest (err bits << 16 | candidate) as an
// unsigned integer: the lowest cost, then the lowest candidate (the top bits of s). Pass 1 starts at slot 128 with zero
// metrics; the start state of pass 2 is the pass-1 boundary of the final state with the lowest (metric, rank), rank =
// bit-reversed 5-bit fields of the state (the tie-break of the encoder contract). Pass 2 starts at slot 0 from that
// state alone, ends in it, and traces back all 256 slots. With cut > 0 one pass runs from slot 0, and every cut slots
// the metric restarts from, and the trace back ends at, the state of the previous codes (tail-biting refinement).
// Thread t owns the 64 states g(t) | c << 10 (c < 64, g(t) = t >> 2 | (t & 3) << 8) and decodes their codewords in
// every step (the ALU-h2 path; 64 registers per thread is the limit at 1024 threads). For a next width of at most 6 the thread holds every candidate of 2^(6 - width) destinations; for
// 7 and 8 the candidates of one destination are split over lanes t ^ 2 (and t ^ 1) and meet in a shuffle minimum.
// The metric buffer is one FP16 array updated in place (read, barrier, write): 2^(16 - floor(k2 / 2)) halves, 32 KB.
// History: per slot 4096 bytes: one uint32 per thread (width <= 5: the candidates of its destinations, width bits
// each) or one byte per destination (width >= 6).

#include "atgq/atgq_codeword.cuh"

constexpr int kAtgqVitThreads = 1024;
constexpr int64_t kAtgqVitHistStep = 4096;          // bytes per slot
constexpr uint32_t kAtgqHalfInf = 0x7C00u;

struct AtgqVitParams
{
    const float* x;                 // [T, 256] targets in stream order
    const uint16_t* gain;           // [T, 256] F16
    const int16_t* prev;            // [T, 256] previous codes (cut > 0), else null
    int16_t* codes;                 // [T, 256]
    float* values;                  // [T, 256] = C(code)
    uint8_t* hist;                  // [T, 256, 4096]
    int cut, affine;
};

__device__ __forceinline__ uint32_t atgq_brev5(uint32_t v) { return __brev(v) >> 27; }

__device__ __forceinline__ uint32_t atgq_umin(uint32_t a, uint32_t b) { return a < b ? a : b; }

template <int IN, int OUT>
struct AtgqVitStep
{
    static constexpr int CLO = OUT <= 6 ? 6 - OUT : 0;          // destination bits that the thread holds in c
    static constexpr int ND = 1 << CLO;                         // destinations per thread
};

// One slot: in = width of the slot, out = width of the next slot. first: the metric starts here (from pre if pre >= 0).
template <int IN, int OUT>
__device__ __forceinline__ void atgq_vit_step(uint32_t g, int lane, bool first, int pre, __half target,
                                              __half gain, __half* metric, uint32_t* hist_word, uint8_t* hist_byte, bool record)
{
    using S = AtgqVitStep<IN, OUT>;
    uint32_t key[S::ND];
    #pragma unroll
    for (int i = 0; i < S::ND; ++i) key[i] = 0xFFFFFFFFu;
    const __half2 gn = __half2half2(gain), nt = __half2half2(__hneg(target));
    const __half zero = __ushort_as_half((unsigned short) 0u), inf = __ushort_as_half((unsigned short) kAtgqHalfInf);
    // The error pair of the states s0 = g | c0 << 10 and s1 = s0 | 1 << 10 (c0 even)
    const auto err = [&] (uint32_t c0, uint32_t& e0, uint32_t& e1) {
        const uint32_t s0 = g | (c0 << 10), s1 = s0 | (1u << 10);
        const uint32_t p0 = s0 >> IN, p1 = s1 >> IN;
        const __half a0 = first ? ((pre < 0 || static_cast<uint32_t>(pre) == p0) ? zero : inf) : metric[p0];
        const __half a1 = first ? ((pre < 0 || static_cast<uint32_t>(pre) == p1) ? zero : inf) : metric[p1];
        const __half2 d = __hfma2(atgq_cw2(s0, s1), gn, nt);
        const __half2 e = __hfma2(d, d, __halves2half2(a0, a1));
        e0 = __half_as_ushort(__low2half(e));
        e1 = __half_as_ushort(__high2half(e));
    };
    if constexpr (OUT <= 5)
    {
        // c = ch << CLO | dl: the candidate ch (rolled loop) and the destination dl (unrolled: constant key indices)
        #pragma unroll 1
        for (uint32_t ch = 0; ch < (1u << OUT); ++ch)
        {
            #pragma unroll
            for (int dl = 0; dl < S::ND; dl += 2)
            {
                uint32_t e0, e1;
                err((ch << S::CLO) | static_cast<uint32_t>(dl), e0, e1);
                key[dl] = atgq_umin(key[dl], (e0 << 16) | ch);
                key[dl + 1] = atgq_umin(key[dl + 1], (e1 << 16) | ch);
            }
        }
    }
    else
    {
        const uint32_t lo = g >> (16 - OUT);                    // the candidate bits below c (g bits 8, 9) for 7 and 8
        #pragma unroll 1
        for (uint32_t c0 = 0; c0 < 64; c0 += 2)
        {
            uint32_t e0, e1;
            err(c0, e0, e1);
            key[0] = atgq_umin(key[0], (e0 << 16) | (c0 << (OUT - 6)) | lo);
            key[0] = atgq_umin(key[0], (e1 << 16) | ((c0 + 1) << (OUT - 6)) | lo);
        }
    }
    if constexpr (OUT >= 7) key[0] = atgq_umin(key[0], pqx_shfl_xor(key[0], 2));
    if constexpr (OUT == 8) key[0] = atgq_umin(key[0], pqx_shfl_xor(key[0], 1));
    __syncthreads();                                            // every read of the metric precedes the writes
    if constexpr (OUT <= 5)
    {
        uint32_t word = 0u;
        #pragma unroll
        for (int i = 0; i < S::ND; ++i)
        {
            metric[g | (static_cast<uint32_t>(i) << 10)] = __ushort_as_half((unsigned short) (key[i] >> 16));
            word |= (key[i] & ((1u << OUT) - 1u)) << (i * OUT);
        }
        if (record) *hist_word = word;
    }
    else
    {
        const uint32_t dest = g & ((1u << (16 - OUT)) - 1u);
        const bool writer = OUT == 6 || (OUT == 7 ? !(lane & 2) : !(lane & 3));
        if (writer)
        {
            metric[dest] = __ushort_as_half((unsigned short) (key[0] >> 16));
            if (record) hist_byte[dest] = static_cast<uint8_t>(key[0]);
        }
    }
    __syncthreads();
}

// The candidate of destination e at slot r (next width out) from the history
__device__ __forceinline__ uint32_t atgq_vit_cand(const uint8_t* hist, int r, uint32_t e, int out)
{
    const uint8_t* h = hist + r * kAtgqVitHistStep;
    if (out >= 6) return h[e];
    const uint32_t g = e & 1023u, t = ((g & 255u) << 2) | (g >> 8);
    return (reinterpret_cast<const uint32_t*>(h)[t] >> ((e >> 10) * out)) & ((1u << out) - 1u);
}

template <int K2>
__device__ __forceinline__ void atgq_vit_body(const AtgqVitParams& p)
{
    constexpr int A = K2 / 2, B = K2 - A, N = 1 << (16 - A);
    __shared__ __half metric[N];
    __shared__ __half data[256], gain[256];
    __shared__ uint32_t red[32];
    __shared__ int sh_pre;
    const int t = threadIdx.x, lane = t & 31;
    const int64_t tile = blockIdx.x;
    const uint32_t g = (static_cast<uint32_t>(t) >> 2) | ((static_cast<uint32_t>(t) & 3u) << 8);
    if (t < 256)
    {
        const float x = p.x[tile * 256 + t];
        const uint16_t gb = p.gain[tile * 256 + t];
        gain[t] = __ushort_as_half(gb);
        data[t] = __float2half_rn(p.affine ? x : x * __half2float(__ushort_as_half(gb)));
    }
    __syncthreads();
    uint8_t* hist = p.hist + tile * 256 * kAtgqVitHistStep;
    const int16_t* prev = p.prev ? p.prev + tile * 256 : nullptr;
    int pre = -1;
    for (int roll = p.cut ? 0 : 128; roll >= 0; roll -= 128)
    {
        for (int i = 0; i < 256; i += 2)
        {
            const int r = (i + roll) & 255;
            const int step = p.cut ? i % p.cut : i;
            if (p.cut && step == 0) pre = static_cast<uint16_t>(prev[(i + 255) & 255]) & (N - 1);
            const bool rec = pre >= 0 || r < 128;
            uint8_t* h0 = hist + r * kAtgqVitHistStep;
            uint8_t* h1 = hist + ((r + 1) & 255) * kAtgqVitHistStep;
            atgq_vit_step<A, B>(g, lane, step == 0, pre, data[r], gain[r], metric,
                                reinterpret_cast<uint32_t*>(h0) + t, h0, rec);
            atgq_vit_step<B, A>(g, lane, false, pre, data[r + 1], gain[r + 1], metric,
                                reinterpret_cast<uint32_t*>(h1) + t, h1, rec);
        }
        if (roll)
        {
            uint32_t best = 0xFFFFFFFFu;
            for (int e = t; e < N; e += kAtgqVitThreads)
            {
                const uint32_t vv = static_cast<uint32_t>(e) & 1023u;
                const uint32_t rank = (atgq_brev5(vv >> 5) << 10) | (atgq_brev5(vv & 31u) << 5) | (static_cast<uint32_t>(e) >> 10);
                best = atgq_umin(best, (static_cast<uint32_t>(__half_as_ushort(metric[e])) << 16) | rank);
            }
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) best = atgq_umin(best, pqx_shfl_xor(best, o));
            if (lane == 0) red[t >> 5] = best;
            __syncthreads();
            if (t < 32)
            {
                uint32_t b = red[t];
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) b = atgq_umin(b, pqx_shfl_xor(b, o));
                const uint32_t rank = b & 65535u;
                const uint32_t vv = (atgq_brev5(rank >> 10) << 5) | atgq_brev5((rank >> 5) & 31u);
                if (t == 0) sh_pre = static_cast<int>(((rank & 31u) << 10) | vv);
            }
            __syncthreads();
            pre = sh_pre;
        }
        if (t == 0)
        {
            uint32_t e = static_cast<uint32_t>(pre);
            for (int i = 255; i >= roll; --i)
            {
                const int r = (i + roll) & 255;
                if (p.cut && (r + 1) % p.cut == 0) e = static_cast<uint16_t>(prev[r]) & (N - 1);
                const int out = (r & 1) ? A : B, in = (r & 1) ? B : A;
                const uint32_t s = e | (atgq_vit_cand(hist, r, e, out) << (16 - out));
                e = s >> in;
                if (!roll)
                {
                    p.codes[tile * 256 + r] = static_cast<int16_t>(s);
                    p.values[tile * 256 + r] = __low2float(atgq_cw2(s, s));
                }
            }
            sh_pre = static_cast<int>(e);
        }
        __syncthreads();
        pre = sh_pre;
        __syncthreads();
    }
}

#define ATGQ_VITERBI(K2) \
    __global__ __launch_bounds__(kAtgqVitThreads, 1) void atgq_viterbi_k##K2(AtgqVitParams p) { atgq_vit_body<K2>(p); }
ATGQ_VITERBI(4) ATGQ_VITERBI(5) ATGQ_VITERBI(6) ATGQ_VITERBI(7) ATGQ_VITERBI(8) ATGQ_VITERBI(9)
ATGQ_VITERBI(10) ATGQ_VITERBI(11) ATGQ_VITERBI(12) ATGQ_VITERBI(13) ATGQ_VITERBI(14) ATGQ_VITERBI(16)
#undef ATGQ_VITERBI

// windows [T, 256] (U16 in I16) -> trellis [T, 8 k2] I16: one thread per uint32 word of the MSB-first ring. Stream
// bit P belongs to slot i = ceil(2 (P + 1) / k2) - 1, whose window ends at E(i) = ((i + 1) k2) >> 1: bit E(i) - 1 - P.
__global__ __launch_bounds__(256)
void atgq_pack_words(const uint16_t* windows, uint32_t* out, int64_t words, int k2)
{
    const int64_t w = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (w >= words) return;
    const int64_t tile = w / (4 * k2);
    const int j = static_cast<int>(w % (4 * k2));
    const uint16_t* win = windows + tile * 256;
    uint32_t word = 0u;
    for (int b = 0; b < 32; ++b)
    {
        const int P = 32 * j + b, i = (2 * (P + 1) + k2 - 1) / k2 - 1, E = ((i + 1) * k2) >> 1;
        word = (word << 1) | ((static_cast<uint32_t>(win[i]) >> (E - 1 - P)) & 1u);
    }
    out[w] = word;
}

// out[z] = C for the byte sum z = 0 .. 1020 (the 1,021-entry book), the ALU-h2 path of the kernels
__global__ __launch_bounds__(256)
void atgq_codeword_book(uint16_t* out)
{
    const uint32_t z = blockIdx.x * 256 + threadIdx.x;
    if (z < 1021u) out[z] = __half_as_ushort(__low2half(atgq_cw2_a(0x6400u + z, 0x6400u + z)));
}
