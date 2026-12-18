// Option B MMA gate/up stage (kernel A) and the rotation pre-kernel. Adapted from exllamav3 v1.7.4
// (MIT, Copyright (c) 2025 Turboderp), exllamav3_ext/quant/exl3_moe_coop_kernel.cuh
// exl3_moe_coop_rot_kernel / exl3_moe_coop_a_kernel. Change: the bitrate is read from k2_gu per
// expert and selected with a block-uniform switch over the 11 mul1 rates instead of a template
// parameter; routing goes through optb_slot_info.
//
// __launch_bounds__(threads, WIDE ? 2 : 1): caps both the narrow 512-thread kernel (1 blk/SM) and
// the wide 256-thread kernel (2 blk/SM) at 128 registers/thread on sm_121 so ptxas
// --register-usage-level=10 cannot inflate wide MMA above 128 regs (both already fit in <= 116). Every tile body is force-inlined into its switch case, so ptxas allocates the
// maximum over the cases, not the sum, and no call frame is created. The values live across the
// switch are a few block indices. A __noinline__ tile would add an ABI stack frame, which the build
// gate refuses.

#include "optionb_moe_dev.cuh"

namespace optionb_moe {

using namespace exl3_moe_coop_ns;

static_assert(tile_threads<false>() == MMA_THREADS_NARROW && tile_threads<true>() == MMA_THREADS_WIDE, "threads");
static_assert(tile_cols<false>() == MMA_COLS_NARROW && tile_cols<true>() == MMA_COLS_WIDE, "cols");
static_assert(smem_red_bytes() == MMA_RED_BYTES, "sh_red size");

__global__ __launch_bounds__(ROT_THREADS)
void optb_rot_kernel(const OptbParams q)
{
    const MoeCoopParams& p = q.p;
    __shared__ int16_t sh_order[MAX_SLOTS];
    __shared__ int16_t sh_local[MAX_SLOTS];
    __shared__ int sh_scan[WK];
    __shared__ int sh_res[4];
    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int nproj = p.gated ? 2 : 1;
    const int chunks = p.Hi / 128;
    const int slots = p.bsz * p.topk;
    if (blockIdx.x == 0) optb_build_runs(q, sh_order, sh_local, sh_scan, sh_res);
    const int item = blockIdx.x * (ROT_THREADS / 32) + warp;
    if (item >= slots * chunks * nproj) return;
    const int s = item / (chunks * nproj);
    const int rem = item % (chunks * nproj);
    const int c = rem / nproj;
    const bool is_gate = p.gated && (rem % nproj) == 0;
    const SlotInfo si = optb_slot_info(q, s);
    if (!si.active) return;
    const half* suh = (const half*) (is_gate ? p.g_suh : p.u_suh)[si.local];
    half* dst = (is_gate ? p.had_g : p.had_u) + (size_t) s * p.Hi;
    rotate_chunk(p, si.row, suh, c, dst, lane);
}

template <bool WIDE>
__global__ __launch_bounds__(tile_threads<WIDE>(), WIDE ? 2 : 1)
void optb_mma_a_kernel(const OptbParams q)
{
    const MoeCoopParams& p = q.p;
    constexpr int WARPS = tile_warps<WIDE>();
    constexpr int NTHR = tile_threads<WIDE>();
    constexpr int TCOLS = tile_cols<WIDE>();
    constexpr int GPC = tile_gpc<WIDE>();
    static_assert(tile_cpb<WIDE>() == 1, "expected 1 chunk per block");
    extern __shared__ uint32_t smem_dyn[];
    half* sh_A = p.a_global ? nullptr : (half*) smem_dyn;
    float* sh_red = (float*) (smem_dyn + (p.a_global ? 0 : p.Hi / 2));
    __shared__ int sh_last[ROWS];
    __shared__ int sh_rows[ROWS];

    const int warp = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int nproj = p.gated ? 2 : 1;
    const int ng = p.I / TCOLS;

    // Reset the down stage's counters for this call (its previous use finished in stream order)
    const size_t ctr_b_n = p.ctr_b_len > 0 ? (size_t) p.ctr_b_len : 0;
    for (size_t i = (size_t) blockIdx.x * NTHR + threadIdx.x; i < ctr_b_n; i += (size_t) gridDim.x * NTHR)
        p.ctr_b[i] = 0;

    const int item = blockIdx.x;
    const bool is_gate = p.gated && (item % nproj) == 0;
    const int rem = item / nproj;
    const int ks = rem % p.ksplit_a;
    const int rem2 = rem / p.ksplit_a;
    const int run_idx = rem2 / ng;
    const int group = rem2 % ng;
    int nrows = 0;
    if (!optb_read_run(q, run_idx, sh_rows, nrows)) return;
    const SlotInfo si0 = optb_slot_info(q, sh_rows[0]);
    const int local = si0.local;
    const int kslices_all = p.Hi / 16;
    const int k_begin = kslices_all * ks / p.ksplit_a;
    const int k_end = kslices_all * (ks + 1) / p.ksplit_a;

    const half* suh = (const half*) (is_gate ? p.g_suh : p.u_suh)[local];
    const half2* A2;
    size_t a_stride2;
    if (p.a_global)
    {
        A2 = (const half2*) (is_gate ? p.had_g : p.had_u);
        a_stride2 = (size_t) p.Hi / 2;
    }
    else
    {
        for (int c = warp; c < p.Hi / 128; c += WARPS)
            rotate_chunk(p, si0.row, suh, c, sh_A, lane);
        __syncthreads();
        A2 = (const half2*) sh_A;
        a_stride2 = 0;
    }

    {
        const uint32_t* B32 = (const uint32_t*) (is_gate ? p.g_trellis : p.u_trellis)[local];
        const size_t part = (size_t) ks * (p.bsz * p.topk) * p.I * (p.gu_f32 ? 4 : 2);
        void* C = (void*) (((char*) (is_gate ? p.gu_g : p.gu_u)) + part);
        OPTB_MMA_TILE_SWITCH(q.k2_gu[local], WIDE,
            (B32, A2, a_stride2, sh_rows, nrows, C, p.I, p.gu_f32, k_begin, k_end, p.I / 16, group, sh_red))
    }

    const int chunk = group / GPC;
    __threadfence();
    __syncthreads();
    if (threadIdx.x < nrows)
    {
        const int s = sh_rows[threadIdx.x];
        const int expected = GPC * nproj * p.ksplit_a;
        sh_last[threadIdx.x] = (atomicAdd(p.ctr_a + (size_t) s * (p.I / 128) + chunk, 1) == expected - 1) ? 1 : 0;
    }
    __syncthreads();
    if (warp < nrows && sh_last[warp])
    {
        __threadfence();
        optb_gate_up_epilogue(p, sh_rows[warp], local, chunk, lane);
    }
}

void* get_rot() { return (void*) optb_rot_kernel; }
void* get_mma_a(bool wide) { return wide ? (void*) optb_mma_a_kernel<true> : (void*) optb_mma_a_kernel<false>; }

}  // namespace optionb_moe
