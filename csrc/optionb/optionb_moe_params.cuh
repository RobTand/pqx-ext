#pragma once

// Option B mixed-rate MoE decode: shared host/device contract.
//
// One launch pair (gate/up stage A, down stage B, plus the rotation pre-kernel when bsz > 1) serves
// experts with different EXL3 mul1 bitrates. The bitrate is read per expert from k2 tables (half-bit
// units, k2 = 2 * K) and selected with a block-uniform switch: every block works on one expert run,
// so the switch never diverges inside a warp.
//
// The kernels reuse the unmodified exllamav3 v1.7.4 coop helpers (MIT, Copyright (c) 2025 Turboderp)
// from third_party/exllamav3_mit/exllamav3_ext/quant/exl3_moe_coop_kernel.cuh. Everything that reads
// routing goes through optb_slot_info (optionb_moe_dev.cuh), which adds the per-expert k2 filter used
// by the two-stream split mode.

#include <cstdint>
#include "pqx_compat.cuh"
#include "exllamav3_ext/quant/exl3_moe_coop.cuh"

namespace optionb_moe {

// Valid mul1 half-bit rates: K in {1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8}
__host__ __device__ constexpr bool is_valid_k2(int k2)
{
    return (k2 >= 2 && k2 <= 8) || k2 == 10 || k2 == 12 || k2 == 14 || k2 == 16;
}
constexpr int K2_DP4A_MAX = 8;          // dp4a ceiling for bsz > 1 and split_concurrent (bsz == 1 supports all 11 rates)

// Filter on the gate/up rate of the expert; split mode requires (k2_gu <= 8) == (k2_down <= 8)
constexpr int FILTER_ALL = 0;
constexpr int FILTER_LE8 = 1;
constexpr int FILTER_GT8 = 2;

struct OptbParams
{
    MoeCoopParams p;
    const uint8_t* k2_gu;               // [n_local] half-bit rate of gate and up
    const uint8_t* k2_d;                // [n_local] half-bit rate of down
    int filter;                         // FILTER_*
};

// Geometry. Device TUs static_assert these against the upstream constexprs.
constexpr int ROT_THREADS = 512;        // build_runs scans 16 warps
constexpr int MMA_THREADS_NARROW = 512;
constexpr int MMA_THREADS_WIDE = 256;
constexpr int MMA_COLS_NARROW = 32;
constexpr int MMA_COLS_WIDE = 128;
constexpr int MMA_RED_BYTES = 16384;
constexpr int DP4A_THREADS = 256;
constexpr int DP4A_WARPS = 8;
constexpr int DP4A_COLS_NARROW = 64;
constexpr int DP4A_COLS_WIDE = 128;
constexpr int DP4A_MAX_STAGE_F32 = 8192;
// Compile-time maximum of the dp4a stage (the launch size is in optionb_moe_smem.h):
//   K <= 4: largest half-rate single buffer (K = 3.5: 4 tiles x 28 words x 8 warps = 3,584 B).
//   K >= 5 (bsz == 1): OPTB_STAGE_BUFS buffers of the K = 8 stage (4 tiles x 64 words x 8 warps =
//   8,192 B each): 16,384 B with cp.async, 8,192 B with direct loads (HIP).
constexpr int DP4A_STAGE_BYTES_LO = DP4A_WARPS * 4 * (4 * (2 * 3 + 1)) * 4;
constexpr int DP4A_STAGE_BYTES_BSZ1 = DP4A_WARPS * OPTB_STAGE_BUFS * (4 * 8 * 8) * 4;
constexpr int DP4A_STAGE_BYTES = DP4A_STAGE_BYTES_LO;
constexpr int DP4A_PART_BYTES = DP4A_WARPS * 128 * 4;
constexpr int ROWS_PER_RUN = 8;

__host__ __device__ constexpr int dp4a_red_bytes(bool bsz1) { return DP4A_WARPS * (bsz1 ? 1 : ROWS_PER_RUN) * 64 * 4; }
__host__ __device__ constexpr int dp4a_stage_bytes(bool bsz1) { return bsz1 ? DP4A_STAGE_BYTES_BSZ1 : DP4A_STAGE_BYTES_LO; }

// Kernel entry points (one per TU, so the four kernel TUs compile in parallel)
void* get_rot();
void* get_mma_a(bool wide);
void* get_mma_b(bool wide);
void* get_dp4a_a(bool wide, bool bsz1);
void* get_dp4a_b(bool wide, bool bsz1);

}  // namespace optionb_moe
