// Option B dp4a gate/up stage (kernel A): K <= 4 at bsz > 1, all 11 rates at bsz == 1. Adapted from
// exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp), exllamav3_ext/quant/exl3_moe_coop_dp4a.cu
// exl3_moe_coop_dp4a_a_kernel. Change: the bitrate is read from k2_gu per expert (block-uniform
// switch), the host sizes the shared-memory stage by rate, routing goes through
// optb_slot_info (k2-descending LPT run order when BSZ1).
// 256 threads, min 3 blocks/SM (80 regs/thread cap on sm_121). Paired with ptxas
// --register-usage-level=10 in build_ext.py so ptxas uses the 80-reg bucket rather than spilling
// 7-way switch arms to cling to 64 regs/thread (4 blocks/SM).

#include "optionb_dp4a_dev.cuh"

namespace optionb_moe {

template <bool WIDE, bool BSZ1>
__global__ __launch_bounds__(DP4A_THREADS, 3)
void optb_dp4a_a_kernel(const OptbParams q)
{
    const MoeCoopParams& p = q.p;
    constexpr int TCOLS = dp4a_tcols<WIDE>();
    constexpr int GPC = dp4a_gpc<WIDE>();
    extern __shared__ uint4 smem_dyn_raw[];
    uint32_t* sm = reinterpret_cast<uint32_t*>(smem_dyn_raw);
    const bool stage_f32 = BSZ1 && (p.Hi <= DP4A_MAX_STAGE_F32);
    float* sh_A_f32 = stage_f32 ? (float*) sm : nullptr;
    half*  sh_A_f16 = (BSZ1 && !stage_f32) ? (half*) sm : nullptr;
    if constexpr (BSZ1) sm += stage_f32 ? p.Hi : (p.Hi / 2);
    float* sh_red = (float*) sm;
    sm += dp4a_red_bytes(BSZ1) / 4;
    uint32_t* sh_stage = sm;                        // last region: the host sizes it (optionb_moe_smem.h)

    __shared__ int sh_flag;
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nproj = p.gated ? 2 : 1;
    const int ng = p.I / TCOLS;

    const size_t ctr_b_n = p.ctr_b_len > 0 ? (size_t) p.ctr_b_len : 0;
    for (size_t i = (size_t) blockIdx.x * DP4A_THREADS + threadIdx.x; i < ctr_b_n; i += (size_t) gridDim.x * DP4A_THREADS)
        p.ctr_b[i] = 0;

    const int item = blockIdx.x;
    const bool is_gate = p.gated && (item % nproj) == 0;
    const int rem = item / nproj;
    const int ks = rem % p.ksplit_a;
    const int rem2 = rem / p.ksplit_a;
    const int run_idx = rem2 / ng;
    const int group = rem2 % ng;
    int nrows = 0;
    if constexpr (BSZ1)
    {
        if (!optb_read_run_lpt(q, q.k2_gu, run_idx, sh_rows, nrows)) return;
    }
    else
    {
        if (!optb_read_run(q, run_idx, sh_rows, nrows)) return;
    }
    const SlotInfo si0 = optb_slot_info(q, sh_rows[0]);
    const int local = si0.local;
    const int kslices_all = p.Hi / 16;
    const int k_begin = kslices_all * ks / p.ksplit_a;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_a;

    const half* suh = (const half*) (is_gate ? p.g_suh : p.u_suh)[local];
    const float* A_f32 = nullptr;
    const half*  A_f16 = nullptr;
    size_t a_stride = 0;
    if constexpr (BSZ1)
    {
        if (stage_f32)
        {
            for (int c = warp; c < p.Hi / 128; c += DP4A_WARPS)
                rotate_chunk_f32(p, si0.row, suh, c, sh_A_f32, lane);
            __syncthreads();
            A_f32 = sh_A_f32;
        }
        else
        {
            for (int c = warp; c < p.Hi / 128; c += DP4A_WARPS)
                rotate_chunk(p, si0.row, suh, c, sh_A_f16, lane);
            __syncthreads();
            A_f16 = sh_A_f16;
        }
    }
    else
    {
        A_f16 = is_gate ? p.had_g : p.had_u;
        a_stride = (size_t) p.Hi;
    }

    {
        const uint32_t* B32 = (const uint32_t*) (is_gate ? p.g_trellis : p.u_trellis)[local];
        const size_t part = (size_t) ks * (p.bsz * p.topk) * p.I * (p.gu_f32 ? 4 : 2);
        void* C = (void*) (((char*) (is_gate ? p.gu_g : p.gu_u)) + part);
        OPTB_DP4A_TILE_SWITCH(q.k2_gu[local], WIDE, BSZ1,
            (B32, A_f32, A_f16, a_stride, sh_rows, nrows, C, p.I, p.gu_f32,
             k_begin, k_end, p.I / 16, group, sh_red, sh_stage))
    }

    const int chunk = group / GPC;
    for (int r = 0; r < nrows; ++r)
    {
        const int s = sh_rows[r];
        if (!arrive_last(p.ctr_a + (size_t) s * (p.I / 128) + chunk, GPC * nproj * p.ksplit_a, &sh_flag)) continue;
        if (warp == 0) optb_gate_up_epilogue(p, s, local, chunk, lane);
        __syncthreads();
    }
}

void* get_dp4a_a(bool wide, bool bsz1)
{
    if (wide) return bsz1 ? (void*) optb_dp4a_a_kernel<true, true> : (void*) optb_dp4a_a_kernel<true, false>;
    return bsz1 ? (void*) optb_dp4a_a_kernel<false, true> : (void*) optb_dp4a_a_kernel<false, false>;
}

}  // namespace optionb_moe
