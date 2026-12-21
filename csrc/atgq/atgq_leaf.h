#pragma once

// SPDX-License-Identifier: MIT
// One dense ATGQ leaf as the kernels see it: a kernel parameter (no device table), built once by Atgq1LinearPlan.

#include <cstdint>

struct AtgqLeaf
{
    const uint32_t* trellis;        // [K / 16, N / 16, 4 * k2] uint32 view
    const uint16_t* su;             // [K] F16 or BF16 bits
    const uint16_t* sv;             // [N]
    int n, col_offset, k2, su_idx, group_begin, scale_bf16;   // su_idx: the row-exponent row of the leaf's su (equal dtype
                                                               // and bits share a row); scale_bf16: this leaf's su and sv
};
