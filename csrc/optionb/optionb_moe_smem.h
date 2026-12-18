#pragma once

// Launch-time shared-memory (LDS) sizes of the Option B kernels. Host only.
// The dp4a stage is the last region of the dynamic block (sh_part aliases sh_red + sh_stage in the
// down kernel), so the host sizes the stage by the largest rate that a launch admits. The kernels
// need no layout change for a smaller stage.

#include "optionb_moe_params.cuh"

namespace optionb_moe {

// K <= 4: one buffer for the largest half rate (3,584 B). K >= 5 (bsz == 1 only): OPTB_STAGE_BUFS
// buffers of 8 warps x 4 tiles x 4 * k2 words (K = 8: 8,192 B each).
inline int dp4a_stage_bytes_k2(bool bsz1, int max_k2)
{
    return (bsz1 && max_k2 > K2_DP4A_MAX) ? OPTB_STAGE_BUFS * DP4A_WARPS * 4 * (4 * max_k2) * 4 : DP4A_STAGE_BYTES_LO;
}

inline int mma_a_smem(int Hi, bool a_global) { return (a_global ? 0 : Hi * 2) + MMA_RED_BYTES; }
inline int mma_b_smem() { return MMA_RED_BYTES; }
inline int dp4a_a_smem(int Hi, bool bsz1, int max_k2)
{
    const int a_bytes = bsz1 ? (Hi <= DP4A_MAX_STAGE_F32 ? Hi * 4 : Hi * 2) : 0;
    return a_bytes + dp4a_red_bytes(bsz1) + dp4a_stage_bytes_k2(bsz1, max_k2);
}
inline int dp4a_b_smem(int I, bool bsz1, int max_k2)
{
    const int a_bytes = (bsz1 && I <= DP4A_MAX_STAGE_F32) ? I * 4 : 0;
    return a_bytes + dp4a_red_bytes(bsz1) + dp4a_stage_bytes_k2(bsz1, max_k2);
}

}  // namespace optionb_moe
