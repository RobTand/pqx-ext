#pragma once

// Routing helpers of the Option B kernels. Adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025
// Turboderp), exllamav3_ext/quant/exl3_moe_coop_kernel.cuh: slot_info, build_runs, read_run,
// token_is_empty and write_empty_rows_grid. The only change is optb_slot_info, the single routing
// chokepoint: it adds the expert-table bound and the per-expert k2 filter. Every activity count
// (run table, A arrivals, B arrivals over the active slots of a token, empty rows) reads it, so
// the A and B stages of one launch pair always agree on which slots are active.
//
// The upstream header is included unmodified and EXL3_MOE_COOP_DEFINE_ROT stays undefined; only its
// helpers that never call slot_info are used (gemv_tile, rotate_chunk, had128, act_gate, the
// load/store helpers, arrive_last, write_empty_row_chunk).

#include "optionb_moe_params.cuh"
#include "exllamav3_ext/quant/exl3_moe_coop_kernel.cuh"

namespace optionb_moe {

using exl3_moe_coop_ns::SlotInfo;
using exl3_moe_coop_ns::ROWS;
using exl3_moe_coop_ns::WK;
using exl3_moe_coop_ns::MAX_SLOTS;

static_assert(ROWS == ROWS_PER_RUN, "run size mismatch");
static_assert(ROT_THREADS == exl3_moe_coop_ns::THREADS && ROT_THREADS == WK * 32, "rotation block size mismatch");

// Active iff the routing weight is nonzero, the expert indexes the tables, and its gate/up rate
// passes the filter. min_expert / max_expert are not used by Option B (the plan always holds every
// expert); an expert index outside [0, n_local) is inactive, so no table is read out of bounds.
__device__ __forceinline__ SlotInfo optb_slot_info(const OptbParams& q, int s)
{
    const MoeCoopParams& p = q.p;
    SlotInfo si;
    si.row = s / p.topk;
    const int64_t e = p.sel[s];
    si.w = __half2float(p.rw[s]);
    bool ok = si.w != 0.0f && e >= 0 && e < p.n_local;
    if (ok && q.filter != FILTER_ALL)
        ok = (q.k2_gu[e] <= K2_DP4A_MAX) == (q.filter == FILTER_LE8);
    si.local = ok ? (int) e : 0;
    si.active = ok;
    return si;
}

// Active slots sorted by (local expert, slot), cut into runs of at most ROWS slots of one expert.
// Run by block 0 of the rotation kernel (512 threads, slots <= 256).
__device__ __forceinline__ void optb_build_runs
(
    const OptbParams& q, int16_t* sh_order, int16_t* sh_local, int* sh_scan, int* sh_res
)
{
    const MoeCoopParams& p = q.p;
    const int slots = p.bsz * p.topk;
    const int t = threadIdx.x;
    const int lane = t % 32;
    const int warp = t / 32;
    int* run_start = p.runs + 2;
    int* order = p.runs + 2 + p.slots_max + 1;

    if (t < slots)
    {
        const SlotInfo si = optb_slot_info(q, t);
        sh_local[t] = si.active ? (int16_t) si.local : (int16_t) -1;
    }
    if (t == 0) sh_res[0] = 0;
    __syncthreads();

    const int my_e = t < slots ? sh_local[t] : -1;
    if (my_e >= 0)
    {
        const int key = (my_e << 8) | t;
        int rank = 0;
        for (int u = 0; u < slots; ++u)
        {
            const int eu = sh_local[u];
            rank += (eu >= 0 && ((eu << 8) | u) < key) ? 1 : 0;
        }
        sh_order[rank] = (int16_t) t;
        atomicMax(sh_res, rank + 1);
    }
    __syncthreads();
    const int n_active = sh_res[0];

    int is_start = 0;
    if (t < n_active)
    {
        const int e_t = sh_local[sh_order[t]];
        int first = 0;
        for (int u = 0; u < slots; ++u)
        {
            const int eu = sh_local[u];
            first += (eu >= 0 && eu < e_t) ? 1 : 0;
        }
        is_start = (t == 0 || sh_local[sh_order[t - 1]] != e_t || (t - first) % ROWS == 0) ? 1 : 0;
        order[t] = sh_order[t];
    }
    int v = is_start;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1)
    {
        int n = __shfl_up_sync(0xffffffffu, v, o);
        if (lane >= o) v += n;
    }
    if (lane == 31) sh_scan[warp] = v;
    __syncthreads();
    int base = 0, total_runs = 0;
    for (int w = 0; w < WK; ++w)
    {
        if (w < warp) base += sh_scan[w];
        total_runs += sh_scan[w];
    }
    const int run_id = base + v - is_start;
    if (is_start) run_start[run_id] = t;
    if (t == 0)
    {
        run_start[total_runs] = n_active;
        p.runs[0] = total_runs;
    }
}

// The block's run: slot indices into rows[] (shared) and the row count; false past the end
__device__ __forceinline__ bool optb_read_run(const OptbParams& q, int run_idx, int* rows, int& nrows)
{
    const MoeCoopParams& p = q.p;
    if (!p.a_global)
    {
        // bsz 1: run = slot (an inactive slot returns false; kernel B writes empty rows)
        if (run_idx >= p.bsz * p.topk) return false;
        if (!optb_slot_info(q, run_idx).active) return false;
        if (threadIdx.x == 0) rows[0] = run_idx;
        nrows = 1;
        __syncthreads();
        return true;
    }
    const int n_runs = p.runs[0];
    if (run_idx >= n_runs) return false;
    const int start = p.runs[2 + run_idx];
    const int end = p.runs[2 + run_idx + 1];
    nrows = end - start;
    if (threadIdx.x < nrows) rows[threadIdx.x] = p.runs[2 + p.slots_max + 1 + start + threadIdx.x];
    __syncthreads();
    return true;
}

__device__ __forceinline__ int optb_active_count(const OptbParams& q, int row)
{
    int n = 0;
    for (int k = 0; k < q.p.topk; ++k)
        n += optb_slot_info(q, row * q.p.topk + k).active ? 1 : 0;
    return n;
}

// Rows with no active slot under this launch's filter get exact zeros (no shared expert in Option B)
__device__ __forceinline__ void optb_write_empty_rows_grid(const OptbParams& q, int warps_per_block, int warp, int lane)
{
    const MoeCoopParams& p = q.p;
    const int nchunks = p.Ho / 128;
    const int total_warps = gridDim.x * warps_per_block;
    const int wid = blockIdx.x * warps_per_block + warp;
    for (int idx = wid; idx < p.bsz * nchunks; idx += total_warps)
    {
        const int row = idx / nchunks;
        if (optb_active_count(q, row) == 0)
            exl3_moe_coop_ns::write_empty_row_chunk(p, row, idx % nchunks, lane);
    }
}

// Down-stage reduction of one (token row, 128-column chunk), shared by the MMA and dp4a B kernels:
// rotation * svh, down bias, routing weight, fixed slot order, trimmed fp32 store. sh_part holds
// WARPS x 128 floats.
template <int WARPS>
__device__ __forceinline__ void optb_reduce_row_chunk(const OptbParams& q, int row, int chunk, int warp, int lane, float* sh_part)
{
    using namespace exl3_moe_coop_ns;
    const MoeCoopParams& p = q.p;
    const int col = chunk * 128 + lane * 4;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int k = warp; k < p.topk; k += WARPS)
    {
        const int sk = row * p.topk + k;
        const SlotInfo sj = optb_slot_info(q, sk);
        if (!sj.active) continue;
        float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
        for (int qq = 0; qq < p.ksplit_b; ++qq)
        {
            float t0, t1, t2, t3;
            load_f4_cg(p.d_out + ((size_t) qq * (p.bsz * p.topk) + sk) * p.Ho + col, t0, t1, t2, t3);
            v0 += t0; v1 += t1; v2 += t2; v3 += t3;
        }
        had128(v0, v1, v2, v3, lane);
        scale_h4(((const half*) p.d_svh[sj.local]) + col, v0, v1, v2, v3);
        if (p.d_bias) add_h4(((const half*) p.d_bias[sj.local]) + col, v0, v1, v2, v3);
        o0 += sj.w * v0;
        o1 += sj.w * v1;
        o2 += sj.w * v2;
        o3 += sj.w * v3;
    }
    float* part = sh_part + warp * 128 + lane * 4;
    part[0] = o0; part[1] = o1; part[2] = o2; part[3] = o3;
    __syncthreads();
    if (warp == 0)
    {
        o0 = 0.0f; o1 = 0.0f; o2 = 0.0f; o3 = 0.0f;
        #pragma unroll
        for (int w = 0; w < WARPS; ++w)
        {
            const float* s = sh_part + w * 128 + lane * 4;
            o0 += s[0]; o1 += s[1]; o2 += s[2]; o3 += s[3];
        }
        float* dst = p.out + (size_t) row * p.out_stride + col;
        if (col + 3 < p.H_out)
            *((float4*) dst) = make_float4(o0, o1, o2, o3);
        else
        {
            if (col + 0 < p.H_out) dst[0] = o0;
            if (col + 1 < p.H_out) dst[1] = o1;
            if (col + 2 < p.H_out) dst[2] = o2;
        }
    }
    __syncthreads();
}

// Gate/up epilogue of one (slot, 128-column chunk), one warp: sum of split-k partials, output
// rotation * svh, bias, activation, down-input rotation * down suh, stored as the down input
__device__ __forceinline__ void optb_gate_up_epilogue(const MoeCoopParams& p, int s, int local, int chunk, int lane)
{
    using namespace exl3_moe_coop_ns;
    const int col = chunk * 128 + lane * 4;
    const size_t off = (size_t) s * p.I + col;
    const size_t pstride = (size_t) (p.bsz * p.topk) * p.I;
    auto load_sum = [&] (const void* buf, float& v0, float& v1, float& v2, float& v3)
    {
        v0 = v1 = v2 = v3 = 0.0f;
        for (int qq = 0; qq < p.ksplit_a; ++qq)
        {
            float t0, t1, t2, t3;
            if (p.gu_f32) load_f4_cg(((const float*) buf) + qq * pstride + off, t0, t1, t2, t3);
            else          load_h4_cg(((const half*) buf) + qq * pstride + off, t0, t1, t2, t3);
            v0 += t0; v1 += t1; v2 += t2; v3 += t3;
        }
    };
    float u0, u1, u2, u3;
    load_sum(p.gu_u, u0, u1, u2, u3);
    had128(u0, u1, u2, u3, lane);
    scale_h4(((const half*) p.u_svh[local]) + col, u0, u1, u2, u3);
    if (p.u_bias) add_h4(((const half*) p.u_bias[local]) + col, u0, u1, u2, u3);

    float g0 = u0, g1 = u1, g2 = u2, g3 = u3;
    if (p.gated)
    {
        load_sum(p.gu_g, g0, g1, g2, g3);
        had128(g0, g1, g2, g3, lane);
        scale_h4(((const half*) p.g_svh[local]) + col, g0, g1, g2, g3);
        if (p.g_bias) add_h4(((const half*) p.g_bias[local]) + col, g0, g1, g2, g3);
    }

    float a0 = act_gate(p.act, p.gated, g0, u0, p.act_limit, p.act_limit2);
    float a1 = act_gate(p.act, p.gated, g1, u1, p.act_limit, p.act_limit2);
    float a2 = act_gate(p.act, p.gated, g2, u2, p.act_limit, p.act_limit2);
    float a3 = act_gate(p.act, p.gated, g3, u3, p.act_limit, p.act_limit2);

    scale_h4(((const half*) p.d_suh[local]) + col, a0, a1, a2, a3);
    had128(a0, a1, a2, a3, lane);
    store_h4(p.act_out + off, a0, a1, a2, a3);
}

// Raw mul1 (cb = 102) pair decode and m16n8k16 FP32 MMA operating purely on uint32_t registers
// (no FragB/Vec aggregate or address-taken reinterpret_cast) so cicc/ptxas does not materialize an
// 8-byte local stack frame when inlining all 11 rates into one kernel. Adapted from exllamav3
// v1.7.4 (MIT, Copyright (c) 2025 Turboderp), codebook.cuh decode_3inst_2<102>,
// exl3_gemv_kernel.cuh dq8_regs_{2,3,4}bits, and exl3_moe_coop_kernel.cuh gemv_tile.
#if !defined(USE_ROCM) && !EXL3_SM75
__device__ __forceinline__ uint32_t optb_mul1_raw2(uint32_t x0, uint32_t x1)
{
    const uint32_t sum0 = __dp4a(x0 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    const uint32_t sum1 = __dp4a(x1 * 0x83DCD12Du, 0x01010101u, 0x6400u);
    return __byte_perm(sum0, sum1, 0x5410u);
}

#endif

template <int bits, bool WIDE, bool HALF = false>
__device__ __forceinline__ void optb_mma_gemv_tile
(
    const uint32_t* __restrict__ B32,
    const half2* __restrict__ A2,
    size_t a_stride2,
    const int* __restrict__ rows,
    int nrows,
    void* __restrict__ C,
    size_t c_stride,
    bool c_f32,
    int k_begin,
    int k_end,
    int ntiles,
    int group,
    float* __restrict__ sh_red
)
{
#if defined(USE_ROCM) || EXL3_SM75
    exl3_moe_coop_ns::gemv_tile<bits, 2, WIDE, HALF>(
        B32, A2, a_stride2, rows, nrows, C, c_stride, c_f32, k_begin, k_end, ntiles, group, sh_red);
#else
    using namespace exl3_moe_coop_ns;
    constexpr bool REG = HALF ? false : tile_reg<bits, WIDE>();
    constexpr int TWORDS = HALF ? 4 * (2 * bits + 1) : 8 * bits;
    constexpr int WARPS = tile_warps<WIDE>();
    constexpr int NTHR = tile_threads<WIDE>();
    constexpr int WNT_ = tile_wnt<WIDE>();
    constexpr int WCOLS = tile_wcols<WIDE>();
    constexpr int WN = tile_wn<WIDE>();
    constexpr int WKK = tile_wk<WIDE>();
    constexpr int TCOLS = tile_cols<WIDE>();
    constexpr int PF_ = tile_pf<WIDE>();
    constexpr int GWORDS = WNT_ * TWORDS;
    constexpr int LOADS = REG ? (bits == 2 ? WNT_ / 2 : WNT_) : CEIL_DIVIDE(GWORDS, 32);
    constexpr int LSTRIDE = (REG && bits == 3) ? 24 : 32;
    static_assert(WKK * ROWS * TCOLS * 4 == smem_red_bytes(), "sh_red size mismatch");
    static_assert(REG || 2 * WARPS * GWORDS * 4 <= smem_red_bytes(), "double-buffered sh_stage exceeds sh_red");

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int wn = warp % WN;
    const int wk = warp / WN;

    const int kslices = k_end - k_begin;
    const int chunk = CEIL_DIVIDE(kslices, WKK);
    const int ks0 = k_begin + wk * chunk;
    const int myn = max(0, min(chunk, k_end - ks0));
    const size_t slice_stride = (size_t) ntiles * TWORDS;

    const int r0 = lane >> 2;
    const bool r0_ok = r0 < nrows;
    const size_t a_row0 = r0_ok ? (size_t) rows[r0] * a_stride2 : 0;
    const uint32_t* A32 = reinterpret_cast<const uint32_t*>(A2);

    [[maybe_unused]] const DqLaneMeta<bits, HALF> dq_meta(lane);
    [[maybe_unused]] int x_src_a = 0, x_src_b = 0, x_s2 = 0;
    if constexpr (bits == 2 && REG)
    {
        const int i1 = lane >> 1;
        x_src_b = i1;
        x_src_a = (i1 + 15) & 15;
    }
    if constexpr (bits == 3 && REG)
    {
        const int t_offset = lane << 3;
        const int b1 = (t_offset + 257) * 3;
        const int b2 = b1 + 21;
        const int i0 = (b1 - 16) / 32;
        const int i2 = (b2 - 1) / 32;
        x_s2 = (i2 + 1) * 32 - b2;
        x_src_a = i0 % 24;
        x_src_b = i2 % 24;
    }

    const uint32_t* bp = B32 + (size_t) ks0 * slice_stride + (size_t) (group * WN + wn) * GWORDS + lane;
    [[maybe_unused]] uint32_t* stage0 = ((uint32_t*) sh_red) + warp * (2 * GWORDS);

    auto ld_b = [&] (int i, int l) -> uint32_t
    {
        if constexpr (REG && bits == 3)
            return lane < 24 ? __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE) : 0u;
        else if constexpr (!REG && (GWORDS % 32 != 0))
            return (l * 32 + lane < GWORDS) ? __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE) : 0u;
        else
            return __ldcs(bp + (size_t) i * slice_stride + l * LSTRIDE);
    };

    uint32_t pf[PF_][LOADS];
    #pragma unroll
    for (int d = 0; d < PF_; ++d)
        if (d < myn)
            #pragma unroll
            for (int l = 0; l < LOADS; ++l)
                pf[d][l] = ld_b(d, l);

    float2 acc0[WNT_][2] = {};
    float sa = 0.0f;

    for (int ib = 0; ib < myn; ib += PF_)
    {
        #pragma unroll
        for (int d = 0; d < PF_; ++d)
        {
            const int i = ib + d;
            if (i >= myn) break;

            uint32_t bw[LOADS];
            #pragma unroll
            for (int l = 0; l < LOADS; ++l)
                bw[l] = pf[d][l];

            if (i + PF_ < myn)
            {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    pf[d][l] = ld_b(i + PF_, l);
            }

            [[maybe_unused]] uint32_t* stage = stage0 + (d & 1) * GWORDS;
            if constexpr (!REG)
            {
                #pragma unroll
                for (int l = 0; l < LOADS; ++l)
                    if (GWORDS % 32 == 0 || l * 32 + lane < GWORDS)
                        stage[l * 32 + lane] = bw[l];
                __syncwarp();
            }

            const size_t a_col = (size_t) (ks0 + i) * 8 + (lane & 3);
            const uint32_t au0 = r0_ok ? A32[a_row0 + a_col] : 0u;
            const uint32_t au2 = r0_ok ? A32[a_row0 + a_col + 4] : 0u;
            const float2 f01 = __half22float2(__halves2half2(
                __ushort_as_half((unsigned short) au0), __ushort_as_half((unsigned short) (au0 >> 16))));
            const float2 f23 = __half22float2(__halves2half2(
                __ushort_as_half((unsigned short) au2), __ushort_as_half((unsigned short) (au2 >> 16))));
            sa += (f01.x + f01.y) + (f23.x + f23.y);

            #pragma unroll
            for (int t = 0; t < WNT_; ++t)
            {
                uint32_t w0, w1, w2, w3, w4, w5, w6, w7;
                if constexpr (!REG)
                {
                    dq_extract_w8_pre<bits, HALF>(stage + t * TWORDS, dq_meta, w0, w1, w2, w3, w4, w5, w6, w7);
                }
                else if constexpr (bits == 4)
                {
                    const uint32_t b = bw[t];
                    const uint32_t a = __shfl_sync(0xffffffffu, b, (lane + 31) & 31);
                    uint32_t s;
                    FSHF_IMM(s, b, a, 20);
                    w7 = b & 0xffffu;
                    BFE16_IMM(w6, b, 4); BFE16_IMM(w5, b, 8); BFE16_IMM(w4, b, 12); BFE16_IMM(w3, b, 16);
                    w2 = s & 0xffffu;
                    BFE16_IMM(w1, s, 4); BFE16_IMM(w0, s, 8);
                }
                else if constexpr (bits == 2)
                {
                    const uint32_t w = bw[t >> 1];
                    const int base = (t & 1) << 4;
                    const uint32_t bwv = __shfl_sync(0xffffffffu, w, base + x_src_b);
                    const uint32_t awv = __shfl_sync(0xffffffffu, w, base + x_src_a);
                    const int t_offset = lane << 3;
                    const uint32_t b = __funnelshift_r(bwv, awv, ((~t_offset) & 8) << 1);
                    w7 = b & 0xffffu;
                    BFE16_IMM(w6, b, 2); BFE16_IMM(w5, b, 4); BFE16_IMM(w4, b, 6);
                    BFE16_IMM(w3, b, 8); BFE16_IMM(w2, b, 10); BFE16_IMM(w1, b, 12); BFE16_IMM(w0, b, 14);
                }
                else  // bits == 3
                {
                    const uint32_t awv = __shfl_sync(0xffffffffu, bw[t], x_src_a);
                    const uint32_t bwv = __shfl_sync(0xffffffffu, bw[t], x_src_b);
                    w7 = __funnelshift_r(bwv, awv, x_s2);
                    w6 = w7 >> 3; w5 = w6 >> 3; w4 = w5 >> 3;
                    w3 = fshift(bwv, awv, x_s2 + 12);
                    w2 = w3 >> 3; w1 = w2 >> 3; w0 = w1 >> 3;
                    w0 &= 0xffffu; w1 &= 0xffffu; w2 &= 0xffffu; w3 &= 0xffffu;
                    w4 &= 0xffffu; w5 &= 0xffffu; w6 &= 0xffffu; w7 &= 0xffffu;
                }

                pqx_mma_f32_r8(au0, au2, optb_mul1_raw2(w0, w1), optb_mul1_raw2(w2, w3), acc0[t][0]);
                pqx_mma_f32_r8(au0, au2, optb_mul1_raw2(w4, w5), optb_mul1_raw2(w6, w7), acc0[t][1]);
            }
        }
    }

    sa += __shfl_xor_sync(0xffffffffu, sa, 1);
    sa += __shfl_xor_sync(0xffffffffu, sa, 2);
    const float bias_term = -10.3828125f * sa;          // __half2float(__ushort_as_half(0xc931))
    constexpr float k_inv = 0.00676727294921875f;       // __half2float(__ushort_as_half(0x1eee))
    #pragma unroll
    for (int t = 0; t < WNT_; ++t)
        #pragma unroll
        for (int f = 0; f < 2; ++f)
        {
            acc0[t][f].x = fmaf(k_inv, acc0[t][f].x, bias_term);
            acc0[t][f].y = fmaf(k_inv, acc0[t][f].y, bias_term);
        }

    if constexpr (!REG) __syncthreads();

    if (r0_ok)
    {
        const int c0 = 2 * (lane & 3);
        float* red = sh_red + (wk * ROWS + r0) * TCOLS + wn * WCOLS;
        #pragma unroll
        for (int t = 0; t < WNT_; ++t)
            #pragma unroll
            for (int f = 0; f < 2; ++f)
            {
                const int col = t * 16 + f * 8 + c0;
                red[col + 0] = acc0[t][f].x;
                red[col + 1] = acc0[t][f].y;
            }
    }
    __syncthreads();

    for (int o = threadIdx.x; o < TCOLS * nrows; o += NTHR)
    {
        const int r = o / TCOLS;
        const int c = o % TCOLS;
        float sum = 0.0f;
        #pragma unroll
        for (int j = 0; j < WKK; ++j)
            sum += sh_red[(j * ROWS + r) * TCOLS + c];
        const size_t idx = (size_t) rows[r] * c_stride + group * TCOLS + c;
        if (c_f32) ((float*) C)[idx] = sum;
        else       ((half*)  C)[idx] = __float2half_rn(sum);
    }
    __syncthreads();
#endif
}

// One switch over the 11 mul1 rates (cb = 2). k2 is block-uniform; prepare() validates the tables,
// so the default case is unreachable and traps rather than computing with a wrong width.
#define OPTB_MMA_TILE_SWITCH(K2, WIDE, ARGS)                                \
    switch (K2)                                                             \
    {                                                                       \
        case 2:  optb_mma_gemv_tile<1, WIDE, false> ARGS; break;            \
        case 3:  optb_mma_gemv_tile<1, WIDE, true > ARGS; break;            \
        case 4:  optb_mma_gemv_tile<2, WIDE, false> ARGS; break;            \
        case 5:  optb_mma_gemv_tile<2, WIDE, true > ARGS; break;            \
        case 6:  optb_mma_gemv_tile<3, WIDE, false> ARGS; break;            \
        case 7:  optb_mma_gemv_tile<3, WIDE, true > ARGS; break;            \
        case 8:  optb_mma_gemv_tile<4, WIDE, false> ARGS; break;            \
        case 10: optb_mma_gemv_tile<5, WIDE, false> ARGS; break;            \
        case 12: optb_mma_gemv_tile<6, WIDE, false> ARGS; break;            \
        case 14: optb_mma_gemv_tile<7, WIDE, false> ARGS; break;            \
        case 16: optb_mma_gemv_tile<8, WIDE, false> ARGS; break;            \
        default: OPTB_TRAP();                                                 \
    }

}  // namespace optionb_moe
