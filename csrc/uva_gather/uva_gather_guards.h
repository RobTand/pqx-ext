#pragma once
// SPDX-License-Identifier: MIT

#include <algorithm>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__) || defined(__HIPCC__)
#define UVA_HD __host__ __device__ __forceinline__
#else
#define UVA_HD inline
#endif

constexpr int kUvaGatherAbiVersion = 1;
enum UvaTableCodec : int { kUvaCodecRaw16 = 0, kUvaCodecFp8E8M0 = 1, kUvaCodecFp8RowScale = 2 };
enum UvaOobPolicy : int { kUvaOobZeroMask = 0, kUvaOobSentinelMinus1 = 1 };

inline bool uva_checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (a && b > UINT64_MAX / a) return false;
    out = a * b;
    return true;
}

inline bool uva_checked_add_u64(uint64_t a, uint64_t b, uint64_t& out)
{
    if (b > UINT64_MAX - a) return false;
    out = a + b;
    return true;
}

inline bool uva_checked_table_bytes(int64_t rows, int64_t dim, uint64_t itemsize, uint64_t& out)
{
    uint64_t elements;
    return rows > 0 && dim > 0 && itemsize > 0 && uva_checked_mul_u64(rows, dim, elements)
        && uva_checked_mul_u64(elements, itemsize, out);
}

UVA_HD int64_t uva_imin64(int64_t a, int64_t b) { return a < b ? a : b; }
UVA_HD int64_t uva_imax64(int64_t a, int64_t b) { return a > b ? a : b; }

UVA_HD bool uva_index_in_bounds(int64_t raw_id, int64_t row_offset, int64_t num_rows, int64_t& local_id)
{
    if (row_offset < 0 || raw_id < row_offset) return false;
    local_id = raw_id - row_offset;
    return local_id < num_rows;
}

// Discrete CUDA requires unified_addressing and can_map_host_memory.
// Discrete ROCm/HIP leaves unifiedAddressing=0 on RDNA4 (gfx1201) even when mapped host pointers work.
inline bool uva_device_is_discrete_eligible(int integrated, int unified_addressing,
                                            int can_map_host_memory, bool is_hip = false)
{
    return integrated == 0 && can_map_host_memory != 0 && (is_hip || unified_addressing != 0);
}

inline std::vector<int64_t> uva_canary_row_indices(int64_t num_rows, int64_t row_bytes)
{
    std::vector<int64_t> rows;
    if (num_rows <= 0 || row_bytes <= 0) return rows;
    auto add = [&](int64_t r) {
        if (std::find(rows.begin(), rows.end(), r) == rows.end())
            rows.push_back(r);
    };
    add(0);
    add(num_rows / 2);
    add(num_rows - 1);
    for (int64_t boundary = 4LL << 30; boundary <= (16LL << 30); boundary *= 2) {
        const int64_t i = boundary / row_bytes;
        if (i < num_rows)
            for (int64_t r = uva_imax64(0, i - 1); r <= uva_imin64(num_rows - 1, i + 1); ++r) add(r);
    }
    return rows;
}

UVA_HD float uva_from_bits(uint32_t bits)
{
    float f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

UVA_HD uint32_t uva_bits(float f)
{
    uint32_t bits;
    __builtin_memcpy(&bits, &f, sizeof(bits));
    return bits;
}

UVA_HD uint16_t uva_f32_to_bf16_rn(float f)
{
    const uint32_t u = uva_bits(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return 0x7fc0u;
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

UVA_HD float uva_e8m0_to_f32(uint8_t e)
{
    return uva_from_bits(e == 255 ? 0x7fc00000u : uint32_t(e) << 23);
}

// Both callers shift by 1..9 bits. The largest product has 28 bits.
UVA_HD uint32_t uva_rshift_rne(uint32_t n, int shift)
{
    return (n + (1u << (shift - 1)) - 1u + ((n >> shift) & 1u)) >> shift;
}

// Express the product as an 8-bit significand and a biased BF16 exponent.
// Scaling by a power of two is exact. Only a subnormal result needs rounding.
UVA_HD uint16_t uva_dequant_e4m3_e8m0_bf16(uint8_t w, uint8_t s)
{
    const int mag = w & 127;
    const uint32_t sign = (w & 128u) << 8;
    if (mag == 127 || s == 255) return 0x7fc0u;
    if (!mag || !s) return sign;
    int e = int(s) + (mag >> 3) - 7;
    uint32_t sig = 128u + ((mag & 7) << 4);
    if (mag < 8) {
        const int shift = mag >= 4 ? 1 : mag >= 2 ? 2 : 3;
        sig = uint32_t(mag) << (shift + 4);
        e += 1 - shift;
    }
    if (e >= 255) return sign | 0x7f80u;
    if (e <= 0) return sign | uva_rshift_rne(sig, 1 - e);
    return sign | (e << 7) | (sig & 127u);
}

UVA_HD float uva_e4m3fn_to_f32(uint8_t b)
{
    return uva_from_bits((uint32_t(uva_dequant_e4m3_e8m0_bf16(b, 127)) << 16) | ((b & 128u) << 24));
}

UVA_HD uint16_t uva_dequant_e4m3_rowscale_bf16(uint8_t w, float scale)
{
    const uint32_t bits = uva_bits(scale);
    const int se = (bits >> 23) & 255;
    // The smallest nonzero weight is 2^-9. Above this threshold no product can flush.
    if (se >= 10) return uva_f32_to_bf16_rn(uva_e4m3fn_to_f32(w) * scale);
    const int mag = w & 127, we = mag >> 3;
    if (mag == 127) return 0x7fc0u;
    const uint32_t sign = (bits & 0x80000000u) ^ ((w & 128u) << 24);
    const uint32_t sig = ((bits & 0x7fffffu) | (se ? 0x800000u : 0u)) * ((mag & 7) + (we ? 8 : 0));
    if (!sig) return sign >> 16;
    // Exact magnitude in units of 2^-149 is sig * 2^k. Round once to FP32
    // before the BF16 cast, including when the scale itself is subnormal.
    const int k = (se ? se : 1) + (we ? we : 1) - 11;
    const uint32_t product = k < 0 && (sig >> -k) < 0x800000u
        ? uva_rshift_rne(sig, -k)
        : (k >= 0 && sig < (0x800000u >> k)
            ? (sig << k)
            : uva_bits(static_cast<float>(sig)) - (uint32_t(149 - k) << 23));
    return uva_f32_to_bf16_rn(uva_from_bits(sign | product));
}

#undef UVA_HD
