// Option B MMA down stage (kernel B). Adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025
// Turboderp), exllamav3_ext/quant/exl3_moe_coop_kernel.cuh exl3_moe_coop_b_kernel. Change: the
// bitrate is read from k2_d per expert (block-uniform switch), routing goes through optb_slot_info,
// and there is no shared expert. __launch_bounds__ rationale: see optionb_moe_mma_a.cu.

#include "optionb_moe_dev.cuh"

namespace optionb_moe {

using namespace exl3_moe_coop_ns;

template <bool WIDE>
__global__ __launch_bounds__(tile_threads<WIDE>(), WIDE ? 2 : 1)
void optb_mma_b_kernel(const OptbParams q)
{
    const MoeCoopParams& p = q.p;
    constexpr int WARPS = tile_warps<WIDE>();
    constexpr int NTHR = tile_threads<WIDE>();
    constexpr int TCOLS = tile_cols<WIDE>();
    constexpr int GPC = tile_gpc<WIDE>();
    static_assert(tile_cpb<WIDE>() == 1, "expected 1 chunk per block");
    static_assert(WARPS * 128 * 4 <= smem_red_bytes(), "sh_part exceeds sh_red");
    extern __shared__ uint32_t smem_dyn[];
    float* sh_red = (float*) smem_dyn;
    float* sh_part = (float*) smem_dyn;             // disjoint lifetime from sh_red (used after the tile)
    __shared__ int sh_last[ROWS];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int ng = p.Ho / TCOLS;

    // Reset the gate/up stage's counters for the next call
    const size_t ctr_a_n = p.ctr_a_len > 0 ? (size_t) p.ctr_a_len : 0;
    for (size_t i = (size_t) blockIdx.x * NTHR + threadIdx.x; i < ctr_a_n; i += (size_t) gridDim.x * NTHR)
        p.ctr_a[i] = 0;

    optb_write_empty_rows_grid(q, WARPS, warp, lane);

    const int item = blockIdx.x;
    const int ks = item % p.ksplit_b;
    const int rem = item / p.ksplit_b;
    const int run_idx = rem / ng;
    const int group = rem % ng;
    int nrows = 0;
    if (!optb_read_run(q, run_idx, sh_rows, nrows)) return;
    const int local = optb_slot_info(q, sh_rows[0]).local;
    const int kslices_all = p.I / 16;
    const int k_begin = kslices_all * ks / p.ksplit_b;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_b;

    {
        const uint32_t* B32 = (const uint32_t*) p.d_trellis[local];
        float* C = p.d_out + (size_t) ks * (p.bsz * p.topk) * p.Ho;
        OPTB_MMA_TILE_SWITCH(q.k2_d[local], WIDE,
            (B32, (const half2*) p.act_out, (size_t) p.I / 2, sh_rows, nrows, C, p.Ho, true,
             k_begin, k_end, p.Ho / 16, group, sh_red))
    }

    // Batched arrival over the run's rows; the last arrival of a (token, chunk) reduces the token
    const int chunk = group / GPC;
    __threadfence();
    __syncthreads();
    if (threadIdx.x < nrows)
    {
        const int s = sh_rows[threadIdx.x];
        const int row = s / p.topk;
        const int n = optb_active_count(q, row);
        sh_last[threadIdx.x] = (atomicAdd(p.ctr_b + (size_t) row * (p.Ho / 128) + chunk, 1) == n * GPC * p.ksplit_b - 1) ? 1 : 0;
    }
    __syncthreads();
    int any_last = 0;
    for (int r = 0; r < nrows; ++r) any_last |= sh_last[r];
    if (!any_last) return;
    __threadfence();
    for (int r = 0; r < nrows; ++r)
    {
        if (!sh_last[r]) continue;
        optb_reduce_row_chunk<WARPS>(q, sh_rows[r] / p.topk, chunk, warp, lane, sh_part);
    }
}

void* get_mma_b(bool wide) { return wide ? (void*) optb_mma_b_kernel<true> : (void*) optb_mma_b_kernel<false>; }

}  // namespace optionb_moe
