#pragma once

// SPDX-License-Identifier: MIT
// One dense URTQ leaf as the kernels see it: a kernel parameter (no device table), built once by Urtq1LinearPlan.

#include <cstdint>

struct UrtqLeaf
{
    const uint32_t* trellis;        // [K / 16, N / 16, 2 * k4] uint32 view
    const uint16_t* su;             // [K] F16 or BF16 bits
    const uint16_t* sv;             // [N]
    int n, col_offset, k4, su_idx, group_begin, scale_bf16;   // su_idx: the row-exponent row of the leaf's su (equal dtype
                                                               // and bits share a row); scale_bf16: this leaf's su and sv
};

// Field zero stores k2 for ABI 1 and k4 for ABI 2.
struct UrtqMoeEntry                 // 48 bytes per (expert, role): the device table of the plan
{
    const uint32_t* trellis;
    const uint16_t* su;
    const uint16_t* sv;
    int k4, codec, rot, kp, np, scale_bf16;   // codec 1 URTQ, 0 legacy; rot bit 0: input had128, bit 1: output had128
};
static_assert(sizeof(UrtqMoeEntry) == 48, "48 bytes per (expert, role)");
