#pragma once

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PrismaQuant Contributors
//
// Platform compatibility layer for pqx_ext kernels (csrc/urtq/, csrc/urtq_encode/, csrc/native_fp/, csrc/ring/):
// standard CUDA PTX (nvcc) and AMD HIP/ROCm builtins (hipcc, RDNA wave32). This is the sole file in csrc/
// permitted to contain inline PTX asm or __builtin_amdgcn_* intrinsics.
//
//   PQX_HIP          1 on HIP/ROCm, 0 on CUDA
//   pqx_mul24_split  exact 32-bit product (s * ((hi<<16)|lo)) mod 2^32 via 2-deep ILP u24+lshl_add on RDNA
//   pqx_bytesum_add  unsigned 4-byte sum + carry (dp4a.u32.u32 / v_dot4_u32_u8)
//   pqx_bytesum2     two 4-byte sums packed in 16-bit lanes (v_sad_u8 + v_sad_hi_u8 / dp4a + prmt)
//   pqx_fshr         funnel shift right (shf.r.wrap.b32 / v_alignbit_b32)
//   pqx_stream_*     streaming global vector loads/stores
//   pqx_d2f_rn       round-to-nearest-even double -> float immune to flush-to-zero modes
//   PQX_TRAP         device trap
//   pqx_syncwarp / pqx_shfl* / pqx_ballot / pqx_reg_fence / pqx_sched_fence
//   pqx_limit_h2     two FP16 values limited to a magnitude (HIP has no __hmin2)
//   pqx_wmma_*       RDNA wave32 WMMA intrinsics (gfx11 / gfx12)
//   pqx_mma_*        CUDA mma.sync.aligned PTX intrinsics
//   pqx_cp4_u32 / pqx_cp16z* / pqx_cp_commit / pqx_cp_wait / pqx_ldmatrix_x4_u32 (CUDA async copy & shared load)
//
// Build flags:
//   PQX_FORCE_PORTABLE_BITOPS (HIP) selects the exact integer *_ref forms instead of AMD builtins.
//   PQX_COMPAT_HOST_TEST compiles only the *_ref forms with a host C++ compiler and no CUDA/HIP headers.

#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    #if !defined(USE_ROCM)
        #error "HIP build: define USE_ROCM"
    #endif
    #define PQX_HIP 1
#else
    #define PQX_HIP 0
#endif

// Warp-level primitives (32-lane shuffles, lane masks, 4 tiles per 32 lanes) require 32-lane waves.
// Runtime plan constructors also verify device warpSize == 32 when __AMDGCN_WAVEFRONT_SIZE is absent.
#if PQX_HIP && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
    #error "pqx_ext: kernels require 32-lane waves (RDNA wave32 target)."
#endif

#if PQX_HIP || defined(PQX_COMPAT_HOST_TEST)

#if defined(PQX_COMPAT_HOST_TEST)
    #define PQX_REF_FN inline
#else
    #define PQX_REF_FN __host__ __device__ __forceinline__
#endif

// Exact unsigned 4-byte horizontal sum plus carry, modulo 2^32.
PQX_REF_FN uint32_t pqx_bytesum_add_ref(uint32_t a, uint32_t c)
{
    return c + (a & 255u) + ((a >> 8) & 255u) + ((a >> 16) & 255u) + (a >> 24);
}

// Exact 64->32 funnel shift right: low 32 bits of ((hi << 32) | lo) >> (n & 31).
PQX_REF_FN uint32_t pqx_fshr_ref(uint32_t lo, uint32_t hi, uint32_t n)
{
    return static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | lo) >> (n & 31));
}

// Integer-only IEEE-754 double -> float round-to-nearest-even, immune to FP32 flush-to-zero modes.
// Preserves FP32 subnormals, overflows to infinity, and quiets NaNs while preserving sign and top payload bits.
PQX_REF_FN float pqx_d2f_rn_ref(double x)
{
    uint64_t b;
    __builtin_memcpy(&b, &x, sizeof(b));
    const uint32_t sign = static_cast<uint32_t>(b >> 32) & 0x80000000u;
    const int e = static_cast<int>((b >> 52) & 0x7FF);
    const uint64_t m = b & 0x000FFFFFFFFFFFFFull;
    uint32_t r;
    if (e == 0x7FF)
        r = sign | (m ? 0x7FC00000u | static_cast<uint32_t>(m >> 29) : 0x7F800000u);
    else if (e - 896 >= 0xFF)
        r = sign | 0x7F800000u;
    else if (e > 896)
    {
        const uint64_t rem = m & 0x1FFFFFFFull;
        r = (static_cast<uint32_t>(e - 896) << 23) | static_cast<uint32_t>(m >> 29);
        r += (rem > 0x10000000ull || (rem == 0x10000000ull && (r & 1u))) ? 1u : 0u;
        r |= sign;
    }
    else
    {
        const int shift = 926 - e;
        if (e == 0 || shift >= 64)
            r = sign;
        else
        {
            const uint64_t sig = (1ull << 52) | m;
            const uint64_t half = 1ull << (shift - 1);
            const uint64_t rem = sig & ((half << 1) - 1);
            uint64_t q = sig >> shift;
            q += (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;
            r = sign | static_cast<uint32_t>(q);
        }
    }
    float f;
    __builtin_memcpy(&f, &r, sizeof(f));
    return f;
}

#endif

#if !defined(PQX_COMPAT_HOST_TEST)

#include <cuda_fp16.h>

#if defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
    #define PQX_NATIVE_PTX 1
#else
    #define PQX_NATIVE_PTX 0
#endif

#if defined(__HIP_DEVICE_COMPILE__) && !defined(PQX_FORCE_PORTABLE_BITOPS)
    #define PQX_AMD_BUILTINS 1
#else
    #define PQX_AMD_BUILTINS 0
#endif

// 2-deep ILP 24-bit split multiply for (s * ((hi_c << 16) | lo_c)) mod 2^32 when s < 2^24 and hi_c, lo_c < 2^16.
// On RDNA (gfx11/gfx12), v_mul_u32_u24 and v_lshl_add_u32 are full-rate (1.00x VALU) while 32-bit v_mul_lo_u32 is
// quarter-rate (0.25x). Keeping hi and lo independent behind an empty asm barrier prevents LLVM from collapsing back
// to v_mul_lo_u32 or v_mad_co_u64_u32 and emits two independent v_mul_u32_u24 + one v_lshl_add_u32.
__device__ __forceinline__ uint32_t pqx_mul24_split(uint32_t s, uint32_t hi_c, uint32_t lo_c)
{
#if PQX_AMD_BUILTINS
    uint32_t hi = __umul24(s, hi_c);
    uint32_t lo = __umul24(s, lo_c);
    asm("" : "+v"(hi), "+v"(lo));
    return (hi << 16) + lo;
#else
    return s * ((hi_c << 16) | lo_c);
#endif
}

// c + (sum of the four unsigned bytes of a)
__device__ __forceinline__ uint32_t pqx_bytesum_add(uint32_t a, uint32_t c)
{
#if PQX_NATIVE_PTX
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0x01010101u), "r"(c));
    return d;
#elif PQX_AMD_BUILTINS
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_udot4))
        return __builtin_amdgcn_udot4(a, 0x01010101u, c, false);
    return pqx_bytesum_add_ref(a, c);
#elif PQX_HIP
    return pqx_bytesum_add_ref(a, c);
#else
    return c + (a & 255u) + ((a >> 8) & 255u) + ((a >> 16) & 255u) + (a >> 24);
#endif
}

// c + (byte sum of a0) + (byte sum of a1) << 16: two byte sums packed in the 16-bit halves of c (no half carry).
__device__ __forceinline__ uint32_t pqx_bytesum2(uint32_t a0, uint32_t a1, uint32_t c)
{
#if PQX_AMD_BUILTINS
    return __builtin_amdgcn_sad_hi_u8(a1, 0u, __builtin_amdgcn_sad_u8(a0, 0u, c));
#elif PQX_NATIVE_PTX
    return __byte_perm(pqx_bytesum_add(a0, c & 0xFFFFu), pqx_bytesum_add(a1, c >> 16), 0x5410u);
#else
    return pqx_bytesum_add(a0, c & 0xFFFFu) | (pqx_bytesum_add(a1, c >> 16) << 16);
#endif
}

// Lane minimum of two packed pairs of nonnegative FP16 values without a NaN
__device__ __forceinline__ uint32_t pqx_min_h2(uint32_t a, uint32_t b)
{
#if PQX_HIP
    using U16x2 = unsigned short __attribute__((ext_vector_type(2)));
    return __builtin_bit_cast(uint32_t, __builtin_elementwise_min(__builtin_bit_cast(U16x2, a), __builtin_bit_cast(U16x2, b)));
#else
    __half2 x, y;
    __builtin_memcpy(&x, &a, sizeof x);
    __builtin_memcpy(&y, &b, sizeof y);
    x = __hmin2(x, y);
    __builtin_memcpy(&a, &x, sizeof a);
    return a;
#endif
}

// Both halves of h limited to the range -lim .. lim. No operand is a NaN.
__device__ __forceinline__ __half2 pqx_limit_h2(__half2 h, __half2 lim)
{
#if PQX_HIP
    using F16x2 = _Float16 __attribute__((ext_vector_type(2)));
    F16x2 x, l;
    __builtin_memcpy(&x, &h, sizeof x);
    __builtin_memcpy(&l, &lim, sizeof l);
    x = __builtin_elementwise_max(__builtin_elementwise_min(x, l), -l);
    __builtin_memcpy(&h, &x, sizeof h);
    return h;
#else
    return __hmax2(__hmin2(h, lim), __hneg2(lim));
#endif
}

// Low 32 bits of ((hi << 32) | lo) >> (n & 31)
__device__ __forceinline__ uint32_t pqx_fshr(uint32_t lo, uint32_t hi, uint32_t n)
{
#if !PQX_HIP
    return __funnelshift_r(lo, hi, n);
#elif PQX_AMD_BUILTINS
    return __builtin_amdgcn_alignbit(hi, lo, n);
#else
    return pqx_fshr_ref(lo, hi, n);
#endif
}

#if !PQX_HIP
__device__ __forceinline__ uint4 pqx_stream_load_u4(const void* p)
{
    return __ldcs(reinterpret_cast<const uint4*>(p));
}
__device__ __forceinline__ void pqx_stream_store_u4(void* p, uint4 v)
{
    __stcs(reinterpret_cast<uint4*>(p), v);
}
__device__ __forceinline__ void pqx_stream_store_u2(void* p, uint2 v)
{
    __stcs(reinterpret_cast<uint2*>(p), v);
}
#else
__device__ __forceinline__ uint4 pqx_stream_load_u4(const void* p)
{
    return *reinterpret_cast<const uint4*>(p);
}
__device__ __forceinline__ void pqx_stream_store_u4(void* p, uint4 v)
{
    *reinterpret_cast<uint4*>(p) = v;
}
__device__ __forceinline__ void pqx_stream_store_u2(void* p, uint2 v)
{
    *reinterpret_cast<uint2*>(p) = v;
}
#endif

// Round double -> float (RN) without flushing representable FP32 subnormals under --use_fast_math (-ftz=true)
// on CUDA, or under -fgpu-flush-denormals-to-zero on HIP.
__device__ __forceinline__ float pqx_d2f_rn(double x)
{
#if PQX_NATIVE_PTX
    float out;
    asm("cvt.rn.f32.f64 %0, %1;" : "=f"(out) : "d"(x));
    return out;
#elif PQX_HIP
    return pqx_d2f_rn_ref(x);
#else
    return static_cast<float>(x);
#endif
}

#if PQX_HIP
    #define PQX_TRAP() __builtin_trap()
#else
    #define PQX_TRAP() __trap()
#endif

// Warp/wavefront synchronization and shuffle primitives.
__device__ __forceinline__ void pqx_syncwarp()
{
#if PQX_HIP
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#else
    __syncwarp();
#endif
}

// Compiler-only register and scheduling fences (emit no instructions).
__device__ __forceinline__ void pqx_reg_fence() {}
__device__ __forceinline__ void pqx_reg_fence(uint32_t& a) { asm volatile("" : "+r"(a)); }
__device__ __forceinline__ void pqx_reg_fence(uint32_t& a, uint32_t& b)
{
#if PQX_HIP
    asm volatile("" : "+v"(a), "+v"(b));
#else
    asm volatile("" : "+r"(a), "+r"(b));
#endif
}
template <typename... T>
__device__ __forceinline__ void pqx_sched_fence(T&... v)
{
#if PQX_HIP
    __builtin_amdgcn_sched_barrier(0);
#else
    pqx_reg_fence(v...);
#endif
}

template <typename T>
__device__ __forceinline__ T pqx_shfl(T v, int src_lane)
{
#if PQX_HIP
    return __shfl(v, src_lane);
#else
    return __shfl_sync(0xffffffffu, v, src_lane);
#endif
}

__device__ __forceinline__ uint32_t pqx_ballot(bool pred)
{
#if PQX_HIP
    return static_cast<uint32_t>(__ballot(pred));
#else
    return __ballot_sync(0xffffffffu, pred);
#endif
}

template <typename T>
__device__ __forceinline__ T pqx_shfl_xor(T v, int mask)
{
#if PQX_HIP
    return __shfl_xor(v, mask);
#else
    return __shfl_xor_sync(0xffffffffu, v, mask);
#endif
}

template <typename T>
__device__ __forceinline__ T pqx_shfl_up(T v, int delta)
{
#if PQX_HIP
    return __shfl_up(v, delta);
#else
    return __shfl_up_sync(0xffffffffu, v, delta);
#endif
}

// Targets with native FP8, INT8, and 4-bit matrix instructions used by urtq/urtq_act.cuh (sm_121a and gfx1201).
#if (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1210) || (PQX_HIP && defined(__gfx1201__))
    #define PQX_ACT_NATIVE 1
#else
    #define PQX_ACT_NATIVE 0
#endif

// Convert two FP32 values to packed E4M3x2 in the low 16 bits (round to nearest even, saturating finite).
__device__ __forceinline__ uint32_t pqx_cvt_fp8x2(float a, float b)
{
#if PQX_ACT_NATIVE && PQX_HIP
    return __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
#elif PQX_ACT_NATIVE
    uint16_t o;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(o) : "f"(b), "f"(a));
    return o;
#else
    (void) a; (void) b;
    return 0u;
#endif
}

#if PQX_HIP
typedef _Float16 pqx_v8h __attribute__((ext_vector_type(8)));
typedef _Float16 pqx_v16h __attribute__((ext_vector_type(16)));
typedef float pqx_v8f __attribute__((ext_vector_type(8)));
typedef __bf16 pqx_v8y __attribute__((ext_vector_type(8)));
typedef __bf16 pqx_v16y __attribute__((ext_vector_type(16)));
typedef uint32_t pqx_v4u __attribute__((ext_vector_type(4)));      // 16 B copies that stay in registers, unlike uint4 arrays

// RDNA 4 (gfx12) 16x16x16 FP16->FP32 WMMA wave32.
__device__ __forceinline__ pqx_v8f pqx_wmma_f16(pqx_v8h a, pqx_v8h b, pqx_v8f c)
{
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

// RDNA 3 / 3.5 (gfx11) 16x16x16 FP16->FP32 WMMA wave32.
__device__ __forceinline__ pqx_v8f pqx_wmma_f16(pqx_v16h a, pqx_v16h b, pqx_v8f c)
{
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

// The same products for BF16 operands: gfx12, then gfx11.
__device__ __forceinline__ pqx_v8f pqx_wmma_bf16(pqx_v8y a, pqx_v8y b, pqx_v8f c)
{
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}
__device__ __forceinline__ pqx_v8f pqx_wmma_bf16(pqx_v16y a, pqx_v16y b, pqx_v8f c)
{
#if defined(__GFX11__)
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

// gfx1201 low-bit WMMA wave32 (E4M3, signed INT8, signed INT4).
typedef int pqx_v2i __attribute__((ext_vector_type(2)));
typedef int pqx_v8i __attribute__((ext_vector_type(8)));
#if PQX_ACT_NATIVE
    #define PQX_WMMA_ACT(call) { return call; }
#else
    #define PQX_WMMA_ACT(call) { (void) a; (void) b; __builtin_trap(); return c; }
#endif
__device__ __forceinline__ pqx_v8f pqx_wmma_fp8(pqx_v2i a, pqx_v2i b, pqx_v8f c) PQX_WMMA_ACT(__builtin_amdgcn_wmma_f32_16x16x16_fp8_fp8_w32_gfx12(a, b, c))
__device__ __forceinline__ pqx_v8i pqx_wmma_iu8(pqx_v2i a, pqx_v2i b, pqx_v8i c) PQX_WMMA_ACT(__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false))
__device__ __forceinline__ pqx_v8i pqx_wmma_iu4(pqx_v2i a, pqx_v2i b, pqx_v8i c) PQX_WMMA_ACT(__builtin_amdgcn_wmma_i32_16x16x32_iu4_w32_gfx12(true, a, true, b, c, false))
#undef PQX_WMMA_ACT

// Scheduling barrier to keep LDS loads paired with WMMA issue without spilling VGPRs.
__device__ __forceinline__ void pqx_sched_barrier()
{
#if PQX_ACT_NATIVE
    __builtin_amdgcn_sched_barrier(0);
#endif
}
#else
// sm_121a low-bit MMA instructions (INT8 k=32, FP8 E4M3 k=32, FP8 E5M2 k=16, block-scaled NVFP4 E2M1 k=64).
__device__ __forceinline__ void pqx_mma_m16n8k32_s8(uint32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if PQX_ACT_NATIVE
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) d; (void) a; (void) b;
    __trap();
#endif
}
__device__ __forceinline__ void pqx_mma_m16n8k32_fp8(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2])
{
#if PQX_ACT_NATIVE
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#else
    (void) d; (void) a; (void) b;
    __trap();
#endif
}
__device__ __forceinline__ void pqx_mma_m16n8k16_e5m2(float (&d)[4], const uint32_t (&a)[2], uint32_t b)      // d = a b
{
#if PQX_ACT_NATIVE
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.e5m2.e5m2.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
                 : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(b), "f"(0.f));
#else
    (void) d; (void) a; (void) b;
    __trap();
#endif
}
// Byte permute without the mask of __byte_perm: bit 3 of each selector must be zero.
__device__ __forceinline__ uint32_t pqx_prmt(uint32_t a, uint32_t b, uint32_t s)
{
#if PQX_ACT_NATIVE
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(s));
    return d;
#else
    return __byte_perm(a, b, s);
#endif
}
// The FP32 sum of FP16 bits and c, rounded once
__device__ __forceinline__ float pqx_add_f16(uint16_t h, float c)
{
#if PQX_ACT_NATIVE
    float d;
    asm("add.rn.f32.f16 %0, %1, %2;" : "=f"(d) : "h"(h), "f"(c));
    return d;
#else
    return __half2float(__ushort_as_half(h)) + c;
#endif
}
__device__ __forceinline__ void pqx_mma_m16n8k64_nvfp4(float (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb)
{
#if PQX_ACT_NATIVE
    asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0, 0}, %11, {0, 0};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "r"(sa), "r"(sb));
#else
    (void) d; (void) a; (void) b; (void) sa; (void) sb;
    __trap();
#endif
}

// Asynchronous 16-byte global -> shared copy (cp.async.cg) with zero-fill when valid == false.
__device__ __forceinline__ void pqx_cp16z(void* smem, const void* glob, bool valid)
{
#if PQX_NATIVE_PTX
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob), "r"(valid ? 16u : 0u) : "memory");
#endif
}

__device__ __forceinline__ void pqx_cp8z_u32(uint32_t s, const void* glob, bool valid)
{
#if PQX_NATIVE_PTX
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s), "l"(glob), "r"(valid ? 8u : 0u) : "memory");
#endif
}

__device__ __forceinline__ void pqx_cp16z_u32(uint32_t s, const void* glob, bool valid)
{
#if PQX_NATIVE_PTX
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob), "r"(valid ? 16u : 0u) : "memory");
#endif
}

__device__ __forceinline__ void pqx_cp4_u32(uint32_t s, const void* glob)
{
#if PQX_NATIVE_PTX
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(s), "l"(glob) : "memory");
#endif
}

// Predicated 16-byte cp.async.cg copy without a control-flow branch.
__device__ __forceinline__ void pqx_cp16z_if(uint32_t s, const void* glob, bool valid, bool on)
{
#if PQX_NATIVE_PTX
    asm volatile("{\n .reg .pred p;\n setp.ne.u32 p, %3, 0;\n @p cp.async.cg.shared.global [%0], [%1], 16, %2;\n}\n"
                 :: "r"(s), "l"(glob), "r"(valid ? 16u : 0u), "r"(on ? 1u : 0u) : "memory");
#endif
}

__device__ __forceinline__ void pqx_ldmatrix_x4_u32(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, uint32_t s)
{
#if PQX_NATIVE_PTX
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(s));
#endif
}

__device__ __forceinline__ void pqx_mma_m16n8k16_f32(float& d0, float& d1, float& d2, float& d3,
                                                     uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                     uint32_t b0, uint32_t b1)
{
#if PQX_NATIVE_PTX
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

// a * b + c on two packed BF16 values with one rounding each. Subnormals are kept. sm_80 has this instruction; the BF16 add and
// mul need sm_90.
__device__ __forceinline__ uint32_t pqx_fma_bf16x2(uint32_t a, uint32_t b, uint32_t c)
{
    uint32_t r = 0;
#if PQX_NATIVE_PTX
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
#endif
    return r;
}

__device__ __forceinline__ void pqx_mma_m16n8k16_bf16(float* d, const uint32_t (&a)[4], const uint32_t* b)
{
#if PQX_NATIVE_PTX
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
}

__device__ __forceinline__ void pqx_cp_commit()
{
#if PQX_NATIVE_PTX
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void pqx_cp_wait()
{
#if PQX_NATIVE_PTX
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}
#endif

#endif
