#pragma once

// SPDX-License-Identifier: MIT
// The routed MXL1 experts (Mxfp4MoePlan). Every product is mx_rows, so a term has the bits of the three dense products of its token.
// A pass has m tokens and S = m topk slots, and all grids depend only on m.
//   mx_moe_route  prefill only: sorted[chunks][32] gets the slots of each expert in slot order. A chunk has one expert, and a free place
//                 holds -1. Decode gives each slot its own block of 16 rows instead, with one row in use.
//   mx_moe_gu     mid[slot] = RN_BF16(w silu(min(RN_BF16(gate), limit)) clamp(RN_BF16(up), -limit, limit))
//   mx_moe_down   terms[slot] = RN_BF16(y) or y
// Nothing reads or writes the row of a slot without a local expert or with the weight zero.
#include "urtq/mxfp4_decode.cuh"
#include "urtq/urtq_moe.cuh"

constexpr int kMxMoeRows = mx4::chunk_rows;

struct MxMoeParams
{
    const MxMoeEntry* table;        // [e][3]
    const int64_t* g2l;             // [e_global]
    const void *x, *ids, *weights;  // [m, h] FP16 or BF16; [m, topk] I32 or I64; [m, topk] FP16, BF16 or FP32
    float* terms;                   // [S, h]
    int32_t* sorted;                // [chunks, kMxMoeRows] (work)
    uint16_t* mid;                  // [S, i] BF16 (work)
    int64_t e_global;
    int m, h, i, topk, e, chunks, x_bf16, ids_i64, w_fmt, reference;
    float limit;
};

__global__ __launch_bounds__(kUrtqThreads, 4) void mx_moe_route(MxMoeParams p) { urtq_moe_route_body<kMxMoeRows>(p, threadIdx.x); }

#if PQX_NATIVE_PTX || PQX_HIP
// The slot of row r of a pass, or -1: place r of the sorted slots, or one slot in the first row of each block
template <int BM, class P>
__device__ __forceinline__ int mx_slot(const P& p, int r)
{
    if constexpr (BM == kMxMoeRows) return p.sorted[r];
    else return r % BM ? -1 : r / BM;
}

// The rows of a pass. per: the slots that share one input row.
template <int BM>
struct MxSlots
{
    static constexpr bool dense = false;
    static constexpr int rows = BM == kMxMoeRows ? BM : 1;
    const int32_t* sorted;
    int per, tid;
    float (&sums)[BM / 16 * (PQX_HIP ? 8 : 4)];
    __device__ __forceinline__ int row(int r) const
    {
        const int s = mx_slot<BM>(*this, r);
        return s < 0 ? -1 : s / per;
    }
};
#endif

template <int BM>
__global__ __launch_bounds__(kMxThreads, 2) void mx_moe_gu(MxMoeParams p)
{
#if PQX_NATIVE_PTX || PQX_HIP
    constexpr int N = BM / 16 * (PQX_HIP ? 8 : 4), lanes = PQX_HIP ? 128 : 256;
    __shared__ MxSmem<BM> sm;
    __shared__ float gate[N][lanes];                // the sums of w1, while the registers hold those of w3
    const int row0 = blockIdx.y * BM;
    float sums[N]{};
    const int first = mx_slot<BM>(p, row0), e = first < 0 ? -1 : urtq_moe_local(p, first);
    if (e < 0) return;
    #pragma unroll 1
    for (int role = 0; role < 2; ++role)
    {
        // An opaque thread number keeps the lane constants of the six rates inside this loop. Outside they would all hold registers.
        uint32_t tid = threadIdx.x, none = 0;
        pqx_reg_fence(tid, none);
        const MxSlots<BM> in{p.sorted, p.topk, int(tid), sums};
        MxMoeEntry d = p.table[3*e + role];
        d.k = p.h;                                  // constants of the launch take no registers
        d.n = p.i;
        const auto* x = static_cast<const uint16_t*>(p.x);
        MX_K4_SWITCH(d.q, if (p.x_bf16) mx_rows<BM, K4, true>(d, x, in, sm); else mx_rows<BM, K4, false>(d, x, in, sm));
        if (role == 0 && threadIdx.x < lanes)
            #pragma unroll
            for (int i = 0; i < N; ++i) gate[i][threadIdx.x] = sums[i];
        __syncthreads();                            // the staging is free for the next matrix
    }
    #pragma unroll 1
    for (int i = 0; i < N; ++i)                     // one copy of the activation: N copies need more registers than the products
    {
        int r, c;
        if (!mx_place(p.i, i, r, c)) return;
        float up = sums[0];                         // sums[i] through constant indices, so the sums stay in registers
        #pragma unroll
        for (int k = 1; k < N; ++k) up = k == i ? sums[k] : up;
        const int s = mx_slot<BM>(p, row0 + r);
        if (s >= 0) p.mid[int64_t(s) * p.i + c] = pqx_f32_to_bf16(pqx_moe_slot_act(1, gate[i][threadIdx.x], up, p.limit, urtq_moe_weight(p, s)));
    }
#endif
}

template <int BM>
__global__ __launch_bounds__(kMxThreads, 2) void mx_moe_down(MxMoeParams p)
{
#if PQX_NATIVE_PTX || PQX_HIP
    __shared__ MxSmem<BM> sm;
    constexpr int N = BM / 16 * (PQX_HIP ? 8 : 4);
    const int row0 = blockIdx.y * BM;
    float sums[N]{};
    const MxSlots<BM> in{p.sorted, 1, int(threadIdx.x), sums};
    const int first = mx_slot<BM>(p, row0), e = first < 0 ? -1 : urtq_moe_local(p, first);
    if (e < 0) return;
    MxMoeEntry d = p.table[3*e + 2];
    d.k = p.i;
    d.n = p.h;
    MX_K4_SWITCH(d.q, (mx_rows<BM, K4, true>(d, p.mid, in, sm)));
    #pragma unroll
    for (int i = 0; i < N; ++i)
    {
        int r, c;
        if (!mx_place(p.h, i, r, c)) return;
        const int s = mx_slot<BM>(p, row0 + r);
        if (s >= 0) p.terms[int64_t(s) * p.h + c] = pqx_moe_term(p.reference, 1.0f, sums[i]);
    }
#endif
}
