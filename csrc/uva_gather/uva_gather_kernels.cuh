#pragma once
// SPDX-License-Identifier: MIT

#include "pqx_compat.cuh"
#include "uva_gather/uva_gather_guards.h"

struct UvaRaw16Params {
    const void* weight;
    const void* ids;
    void* out;
    uint32_t* oob_count;
    int64_t rows, dim, row_offset, total;
    int ids64, policy;
};

struct UvaFp8E8M0Params { UvaRaw16Params table; const uint8_t* scale; };
struct UvaFp8RowScaleParams { UvaRaw16Params table; const float* scale; };

__device__ __forceinline__ int64_t uva_local_row(const UvaRaw16Params& p, int64_t row, bool first)
{
    const int64_t id = p.ids64 ? static_cast<const int64_t*>(p.ids)[row]
                               : static_cast<const int32_t*>(p.ids)[row];
    int64_t local;
    if (uva_index_in_bounds(id, p.row_offset, p.rows, local)) return local;
    if (first && p.oob_count && !(id == -1 && p.policy == kUvaOobSentinelMinus1))
        atomicAdd(p.oob_count, 1u);
    return -1;
}

__device__ __forceinline__ int64_t uva_column()
{
    return int64_t(blockIdx.y) * blockDim.x + threadIdx.x;
}

template<class T>
__device__ __forceinline__ void uva_raw(const UvaRaw16Params& p, T zero)
{
    const int64_t row = blockIdx.x, width = p.dim / (sizeof(T) / 2);
    const int64_t local = uva_local_row(p, row, blockIdx.y == 0 && threadIdx.x == 0);
    for (int64_t i = uva_column(); i < width; i += int64_t(gridDim.y) * blockDim.x) {
        T value = zero;
        if (local >= 0) value = static_cast<const T*>(p.weight)[local * width + i];
        static_cast<T*>(p.out)[row * width + i] = value;
    }
}

__global__ void __launch_bounds__(256) uva_gather_raw16_vec8(UvaRaw16Params p)
{
    uva_raw(p, make_uint4(0, 0, 0, 0));
}

__global__ void __launch_bounds__(256) uva_gather_raw16_scalar(UvaRaw16Params p)
{
    uva_raw(p, uint16_t(0));
}

__device__ __forceinline__ uint16_t uva_decode(uint8_t w, uint8_t scale)
{
    return uva_dequant_e4m3_e8m0_bf16(w, scale);
}

__device__ __forceinline__ uint16_t uva_decode(uint8_t w, float scale)
{
    return uva_dequant_e4m3_rowscale_bf16(w, scale);
}

template<class S>
__device__ __forceinline__ uint32_t uva_pair(uint32_t w, S scale)
{
    return uva_decode(uint8_t(w), scale) | (uint32_t(uva_decode(uint8_t(w >> 8), scale)) << 16);
}

template<class S>
__device__ __forceinline__ uint4 uva_decode8(uint32_t a, uint32_t b, S scale)
{
    return make_uint4(uva_pair(a, scale), uva_pair(a >> 16, scale),
                      uva_pair(b, scale), uva_pair(b >> 16, scale));
}

// Each lane owns at most 16 bytes. A null source denotes a masked row.
// The scalar path also accepts contiguous views with a nonzero storage offset.
template<class S>
__device__ __forceinline__ void uva_chunk(const uint8_t* src, uint16_t* dst, S scale, int64_t remaining)
{
    if (remaining >= 16 && !((uintptr_t(src) | uintptr_t(dst)) & 15u)) {
        auto* out = reinterpret_cast<uint4*>(dst);
        if (!src) {
            out[0] = out[1] = make_uint4(0, 0, 0, 0);
            return;
        }
        const uint4 v = *reinterpret_cast<const uint4*>(src);
        out[0] = uva_decode8(v.x, v.y, scale);
        out[1] = uva_decode8(v.z, v.w, scale);
    } else {
        #pragma unroll 1
        for (int j = 0; j < uva_imin64(remaining, 16); ++j)
            dst[j] = src ? uva_decode(src[j], scale) : 0;
    }
}

__device__ __forceinline__ void uva_e8m0_chunk(const UvaFp8E8M0Params& p, int64_t row, int64_t local, int64_t lane)
{
    const int64_t d = p.table.dim;
    const auto* src = static_cast<const uint8_t*>(p.table.weight);
    auto* dst = static_cast<uint16_t*>(p.table.out) + row * d + lane * 16;
    const uint8_t scale = local < 0 ? 0 : p.scale[local * (d >> 5) + (lane >> 1)];
    uva_chunk(local < 0 ? nullptr : src + local * d + lane * 16, dst, scale, 16);
}

__global__ void __launch_bounds__(128) uva_gather_fp8_e8m0_subwarp16(UvaFp8E8M0Params p)
{
    const int64_t row = int64_t(blockIdx.x) * 8 + (threadIdx.x >> 4);
    if (row >= p.table.total) return;
    const int lane16 = threadIdx.x & 15;
    uva_e8m0_chunk(p, row, uva_local_row(p.table, row, lane16 == 0), lane16);
}

__global__ void __launch_bounds__(256) uva_gather_fp8_e8m0_vec16(UvaFp8E8M0Params p)
{
    const int64_t row = blockIdx.x;
    const int64_t local = uva_local_row(p.table, row, blockIdx.y == 0 && threadIdx.x == 0);
    for (int64_t i = uva_column(); i < (p.table.dim >> 4); i += int64_t(gridDim.y) * blockDim.x)
        uva_e8m0_chunk(p, row, local, i);
}

__global__ void __launch_bounds__(256) uva_gather_fp8_rowscale_vec16(UvaFp8RowScaleParams p)
{
    const int64_t row = blockIdx.x, d = p.table.dim;
    const int64_t local = uva_local_row(p.table, row, blockIdx.y == 0 && threadIdx.x == 0);
    const float scale = local < 0 ? 0.0f : p.scale[local];
    const auto* src = static_cast<const uint8_t*>(p.table.weight);
    auto* dst = static_cast<uint16_t*>(p.table.out) + row * d;
    for (int64_t col = uva_column() * 16; col < d; col += int64_t(gridDim.y) * blockDim.x * 16)
        uva_chunk(local < 0 ? nullptr : src + local * d + col, dst + col, scale, d - col);
}
