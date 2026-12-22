// Option B dp4a down stage (kernel B): K <= 4 at bsz > 1, all 11 rates at bsz == 1. Adapted from
// exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp), exllamav3_ext/quant/exl3_moe_coop_dp4a.cu
// exl3_moe_coop_dp4a_b_kernel. Change: the bitrate is read from k2_d per expert (block-uniform
// switch), a shared-memory stage that the host sizes by rate, routing through optb_slot_info
// (k2-descending LPT run order when BSZ1), no shared expert.

#include "optionb_dp4a_dev.cuh"

namespace optionb_moe {

template <bool WIDE, bool BSZ1>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1000
// CUDA 13.0 ptxas spills 8 bytes (LDL=4 STL=4) on sm_100 under the 80-register cap of minBlocks=3;
// relaxing minBlocks to 2 on sm_100 keeps zero spills without changing other architectures.
__global__ __launch_bounds__(DP4A_THREADS, 2)
#else
__global__ __launch_bounds__(DP4A_THREADS, BSZ1 ? 3 : 2)
#endif
void optb_dp4a_b_kernel(const OptbParams q)
{
    const MoeCoopParams& p = q.p;
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int GPC = dp4a_gpc<WIDE>();
    extern __shared__ uint4 smem_dyn_raw[];
    uint32_t* sm = reinterpret_cast<uint32_t*>(smem_dyn_raw);
    const bool stage_f32 = BSZ1 && (p.I <= DP4A_MAX_STAGE_F32);
    float* sh_A_f32 = stage_f32 ? (float*) sm : nullptr;
    if (stage_f32) sm += p.I;
    float* sh_red = (float*) sm;
    sm += dp4a_red_bytes(BSZ1) / 4;
    uint32_t* sh_stage = sm;                        // last region: the host sizes it (optionb_moe_smem.h)
    static_assert(dp4a_red_bytes(BSZ1) + DP4A_STAGE_BYTES_LO >= DP4A_PART_BYTES, "sh_part exceeds sh_red + sh_stage");
    float* sh_part = sh_red;                        // disjoint lifetime from sh_red and sh_stage (used after the tile)

    __shared__ int sh_flag;
    __shared__ int sh_n_active;
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int ng = p.Ho / TCOLS;

    const size_t ctr_a_n = p.ctr_a_len > 0 ? (size_t) p.ctr_a_len : 0;
    for (size_t i = (size_t) blockIdx.x * DP4A_THREADS + threadIdx.x; i < ctr_a_n; i += (size_t) gridDim.x * DP4A_THREADS)
        p.ctr_a[i] = 0;

    optb_write_empty_rows_grid(q, DP4A_WARPS, warp, lane);

    const int item = blockIdx.x;
    const int ks = item % p.ksplit_b;
    const int rem = item / p.ksplit_b;
    const int run_idx = rem / ng;
    const int group = rem % ng;
    int nrows = 0;
    if constexpr (BSZ1)
    {
        if (!optb_read_run_lpt(q, q.k2_d, run_idx, sh_rows, nrows)) return;
    }
    else
    {
        if (!optb_read_run(q, run_idx, sh_rows, nrows)) return;
    }
    const int local = optb_slot_info(q, sh_rows[0]).local;
    const int kslices_all = p.I / 16;
    const int k_begin = kslices_all * ks / p.ksplit_b;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_b;

    const float* A_f32 = nullptr;
    const half*  A_f16 = nullptr;
    size_t a_stride = 0;
    if constexpr (BSZ1)
    {
        const half* src = p.act_out + (size_t) sh_rows[0] * p.I;
        if (stage_f32)
        {
            // Stage half -> float once in shared memory: no conversions in the inner loop
            const uint2* src2 = (const uint2*) src;
            float4* dst4 = (float4*) sh_A_f32;
            const int n4 = p.I >> 2;
            for (int i = threadIdx.x; i < n4; i += DP4A_THREADS)
            {
                float v0, v1, v2, v3;
                unpack_h4(src2[i], v0, v1, v2, v3);
                dst4[i] = make_float4(v0, v1, v2, v3);
            }
            __syncthreads();
            A_f32 = sh_A_f32;
        }
        else
            A_f16 = src;
    }
    else
    {
        A_f16 = p.act_out;
        a_stride = (size_t) p.I;
    }

    {
        const uint32_t* B32 = (const uint32_t*) p.d_trellis[local];
        float* C = p.d_out + (size_t) ks * (p.bsz * p.topk) * p.Ho;
        OPTB_DP4A_TILE_SWITCH(q.k2_d[local], WIDE, BSZ1,
            (B32, A_f32, A_f16, a_stride, sh_rows, nrows, C, p.Ho, true,
             k_begin, k_end, p.Ho / 16, group, sh_red, sh_stage))
    }

    const int chunk = group / GPC;
    for (int r = 0; r < nrows; ++r)
    {
        const int row = sh_rows[r] / p.topk;
        if (threadIdx.x == 0) sh_n_active = optb_active_count(q, row);
        __syncthreads();
        if (!arrive_last(p.ctr_b + (size_t) row * (p.Ho / 128) + chunk, sh_n_active * GPC * p.ksplit_b, &sh_flag)) continue;
        optb_reduce_row_chunk<DP4A_WARPS>(q, row, chunk, warp, lane, sh_part);
    }
}

void* get_dp4a_b(bool wide, bool bsz1)
{
    if (wide) return bsz1 ? (void*) optb_dp4a_b_kernel<true, true> : (void*) optb_dp4a_b_kernel<true, false>;
    return bsz1 ? (void*) optb_dp4a_b_kernel<false, true> : (void*) optb_dp4a_b_kernel<false, false>;
}

}  // namespace optionb_moe
