#pragma once

// SPDX-License-Identifier: MIT
// Platform layer of the pqx_ext kernels (csrc/optionb/ and csrc/ext_rates/): CUDA (nvcc) and HIP/ROCm
// (hipcc, RDNA wave32). This is the only non-vendored file in csrc/ that holds inline asm or an AMD
// builtin. On CUDA each name expands to the tokens that the kernels had before the HIP port, so nvcc
// emits the same SASS. The HIP forms follow exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp):
// exllamav3_ext/rocm/compat.h (__dp4a through __builtin_amdgcn_udot4, word-by-word vector loads) and
// exllamav3_ext/ptx_portable.cuh (exl3_shf_r_wrap). cp_async* come from the unmodified exllamav3_ext/ptx.cuh.
//
//   PQX_HIP          1 on HIP, 0 on CUDA                    (aliases OPTB_HIP, XR_HIP)
//   PQX_STAGE_BUFS   staged slices: 2 (cp.async, one slice ahead) on CUDA, 1 (direct loads) on HIP
//                                                           (aliases OPTB_STAGE_BUFS, XR_STAGE_BUFS)
//   pqx_dp4a_uu      dp4a.u32.u32 / v_dot4_u32_u8
//   pqx_bytesum_add  dp4a.u32.u32 against 0x01010101 / v_dot4_u32_u8
//   pqx_bytesum2     two byte sums in the 16-bit halves of one word: v_sad_u8 + v_sad_hi_u8 / two dp4a + prmt
//   pqx_fshr         shf.r.wrap.b32 (__funnelshift_r) / v_alignbit_b32
//   pqx_cp16z        cp.async.cg 16 B with zero fill, pqx_cp_commit / pqx_cp_wait<N> (CUDA only: the UTQ MMA ring)
//   pqx_ldcs         streaming global load (ld.global.cs / word-by-word nontemporal load)
//   pqx_d2f_rn       cvt.rn.f32.f64 / integer IEEE-754 rounding (immune to -fgpu-flush-denormals-to-zero)
//   PQX_TRAP         trap
// Build flags:
//   PQX_FORCE_PORTABLE_BITOPS (HIP) selects the exact integer *_ref forms in place of the AMD builtins.
//   OPTB_L2_EVICT_FIRST (CUDA, sm_80+) selects cp.async with the L2::evict_first hint in the Option B stage.
//   PQX_COMPAT_HOST_TEST compiles only the *_ref forms, with a host C++ compiler and no CUDA headers.

#include <cstdint>

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    #if !defined(USE_ROCM)
        #error "HIP build: define USE_ROCM also. The vendored exllamav3 headers select their ROCm arms with it."
    #endif
    #define PQX_HIP 1
#else
    #define PQX_HIP 0
#endif
#define OPTB_HIP PQX_HIP
#define XR_HIP PQX_HIP

// The warp-level code (32-lane shuffles, lane masks, 4 tiles per 32 lanes) needs 32-lane waves. The constant is
// absent on newer clang; OptionBMoePlan and ExtRatesPlan also refuse a device whose warpSize is not 32.
#if PQX_HIP && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE != 32
    #error "pqx_ext: the kernels need 32-lane waves. Build for an RDNA (wave32) target."
#endif

#if PQX_HIP
    #define PQX_STAGE_BUFS 1
#else
    #define PQX_STAGE_BUFS 2
#endif
#define OPTB_STAGE_BUFS PQX_STAGE_BUFS
#define XR_STAGE_BUFS PQX_STAGE_BUFS

#if PQX_HIP || defined(PQX_COMPAT_HOST_TEST)

#if defined(PQX_COMPAT_HOST_TEST)
    #define PQX_REF_FN inline
#else
    #define PQX_REF_FN __host__ __device__ __forceinline__
#endif

// dp4a.u32.u32, exact: c plus the four unsigned byte products of a and b, modulo 2^32
PQX_REF_FN uint32_t pqx_dp4a_uu_ref(uint32_t a, uint32_t b, uint32_t c)
{
    for (int i = 0; i < 32; i += 8) c += ((a >> i) & 0xffu) * ((b >> i) & 0xffu);
    return c;
}

// dp4a.u32.u32 against 0x01010101, exact: c plus the four bytes of a, modulo 2^32
PQX_REF_FN uint32_t pqx_bytesum_add_ref(uint32_t a, uint32_t c)
{
    return c + (a & 255u) + ((a >> 8) & 255u) + ((a >> 16) & 255u) + (a >> 24);
}

// shf.r.wrap.b32 (__funnelshift_r), exact: the low 32 bits of hi:lo shifted right by n mod 32
PQX_REF_FN uint32_t pqx_fshr_ref(uint32_t lo, uint32_t hi, uint32_t n)
{
    return static_cast<uint32_t>(((static_cast<uint64_t>(hi) << 32) | lo) >> (n & 31));
}

// cvt.rn.f32.f64 in integer operations only, so no FP32 denormal mode can flush the result. Round to nearest
// even, FP32 subnormals kept, overflow to infinity. A NaN keeps its sign and top payload bits and is made quiet.
PQX_REF_FN float pqx_d2f_rn_ref(double x)
{
    uint64_t b;
    __builtin_memcpy(&b, &x, sizeof(b));
    const uint32_t sign = static_cast<uint32_t>(b >> 32) & 0x80000000u;
    const int e = static_cast<int>((b >> 52) & 0x7FF);                    // biased fp64 exponent
    const uint64_t m = b & 0x000FFFFFFFFFFFFFull;
    uint32_t r;
    if (e == 0x7FF)
        r = sign | (m ? 0x7FC00000u | static_cast<uint32_t>(m >> 29) : 0x7F800000u);
    else if (e - 896 >= 0xFF)                                             // 2^128 and up
        r = sign | 0x7F800000u;
    else if (e > 896)                                                     // FP32 normal range: drop 29 bits
    {
        const uint64_t rem = m & 0x1FFFFFFFull;
        r = (static_cast<uint32_t>(e - 896) << 23) | static_cast<uint32_t>(m >> 29);
        r += (rem > 0x10000000ull || (rem == 0x10000000ull && (r & 1u))) ? 1u : 0u;   // a carry may reach infinity
        r |= sign;
    }
    else                                                                  // FP32 subnormal units of 2^-149
    {
        const int shift = 926 - e;                                        // 30 and up
        if (e == 0 || shift >= 64)                                        // fp64 zero or subnormal, or below 2^-150
            r = sign;
        else
        {
            const uint64_t sig = (1ull << 52) | m;
            const uint64_t half = 1ull << (shift - 1);
            const uint64_t rem = sig & ((half << 1) - 1);
            uint64_t q = sig >> shift;
            q += (rem > half || (rem == half && (q & 1u))) ? 1u : 0u;     // 2^23 is FLT_MIN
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
#if !defined(PQX_NO_VENDOR)    // the UTQ modules (csrc/utq*) build without any file of csrc/vendor/
#include "exllamav3_ext/ptx.cuh"
#endif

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

// c plus the four unsigned byte products of a and b. v_dot4_u32_u8 needs dot7-insts (gfx11 and later).
__device__ __forceinline__ uint32_t pqx_dp4a_uu(uint32_t a, uint32_t b, uint32_t c)
{
#if !PQX_HIP
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c));
    return d;
#else
#if PQX_AMD_BUILTINS
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_udot4))    // v_dot4_u32_u8 (dot7-insts)
        return __builtin_amdgcn_udot4(a, b, c, false);
#endif
    return pqx_dp4a_uu_ref(a, b, c);
#endif
}

// c + (sum of the four bytes of a)
__device__ __forceinline__ uint32_t pqx_bytesum_add(uint32_t a, uint32_t c)
{
#if PQX_NATIVE_PTX
    uint32_t d;
    asm("dp4a.u32.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(0x01010101u), "r"(c));
    return d;
#elif PQX_AMD_BUILTINS
    if (__builtin_amdgcn_is_invocable(__builtin_amdgcn_udot4))    // v_dot4_u32_u8 (dot7-insts)
        return __builtin_amdgcn_udot4(a, 0x01010101u, c, false);
    return pqx_bytesum_add_ref(a, c);
#elif PQX_HIP
    return pqx_bytesum_add_ref(a, c);
#else
    return c + (a & 255u) + ((a >> 8) & 255u) + ((a >> 16) & 255u) + (a >> 24);
#endif
}

// c + (byte sum of a0) + (byte sum of a1) << 16: two byte sums (each <= 1020) packed into the halves of c, which must
// leave room for them (no carry between the halves). AMD: v_sad_u8 and v_sad_hi_u8 (full rate, no packing op).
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

// Low 32 bits of hi:lo >> (n mod 32)
__device__ __forceinline__ uint32_t pqx_fshr(uint32_t lo, uint32_t hi, uint32_t n)
{
#if !PQX_HIP
    return __funnelshift_r(lo, hi, n);
#elif PQX_AMD_BUILTINS
    return __builtin_amdgcn_alignbit(hi, lo, n);    // v_alignbit_b32: D = ({S0, S1} >> S2[4:0])[31:0], S0 high
#else
    return pqx_fshr_ref(lo, hi, n);
#endif
}

#if !(PQX_HIP && defined(PQX_NO_VENDOR))    // HIP __ldcs comes from the vendored compat header
// Streaming global load. HIP vector types are structs, and a nontemporal load takes a scalar pointer:
// load word by word there.
template <typename T>
__device__ __forceinline__ T pqx_ldcs(const T* p)
{
#if PQX_HIP
    static_assert(sizeof(T) % 4 == 0, "pqx_ldcs: 32-bit words only");
    T v;
    #pragma unroll
    for (int i = 0; i < (int) (sizeof(T) / 4); ++i)
        reinterpret_cast<uint32_t*>(&v)[i] = __ldcs(reinterpret_cast<const uint32_t*>(p) + i);
    return v;
#else
    return __ldcs(p);
#endif
}
#endif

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
// on CUDA, and under -fgpu-flush-denormals-to-zero on HIP, where v_cvt_f32_f64 follows the FP32 denorm mode.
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
    #define OPTB_FSHR(lo, hi, n) pqx_fshr(lo, hi, n)
    #define OPTB_LDCS(p) pqx_ldcs(p)
#else
    #define PQX_TRAP() __trap()
    #define OPTB_FSHR(lo, hi, n) __funnelshift_r(lo, hi, n)
    #define OPTB_LDCS(p) __ldcs(p)
    #if defined(OPTB_L2_EVICT_FIRST)
        #define OPTB_CP16(dst, src) cp_async_stream(dst, src)
    #else
        #define OPTB_CP16(dst, src) cp_async(dst, src)
    #endif
#endif
#define OPTB_TRAP() PQX_TRAP()

#if !PQX_HIP && !EXL3_SM75
// Option B: c01 += A (rows 0..7 of a 16 x 16 fp16 tile) * B (16 x 8 fp16), FP32 accumulator. CUDA only.
// d2 and d3 (rows 8..15) are discarded by design; nv_diag_suppress 550 silences "set but never used".
#pragma nv_diag_suppress 550
__device__ __forceinline__ void pqx_mma_f32_r8(uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1, float2& c01)
{
    float d2, d3;
    asm(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %10, %11};\n"
        : "+f"(c01.x), "+f"(c01.y), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(0u), "r"(a2), "r"(0u),
          "r"(b0), "r"(b1), "f"(0.0f), "f"(0.0f)
    );
    (void) d2;
    (void) d3;
}
#pragma nv_diag_default 550
#endif

namespace ext_rates {

__device__ __forceinline__ uint32_t xr_fsr(uint32_t lo, uint32_t hi, uint32_t n) { return pqx_fshr(lo, hi, n); }
__device__ __forceinline__ uint32_t xr_bytesum_add(uint32_t a, uint32_t c) { return pqx_bytesum_add(a, c); }
__device__ __forceinline__ float xr_d2f_rn(double x) { return pqx_d2f_rn(x); }

#if !defined(PQX_NO_VENDOR)
// 16 B global -> shared copy. Asynchronous on CUDA; a plain copy elsewhere, where commit and wait
// are no-ops and the __syncwarp() that follows every wait gives the ordering.
__device__ __forceinline__ void xr_cp16(void* smem, const void* glob)
{
#if PQX_NATIVE_PTX
    cp_async(smem, glob);
#else
    *reinterpret_cast<uint4*>(smem) = *reinterpret_cast<const uint4*>(glob);
#endif
}

__device__ __forceinline__ void xr_cp_commit()
{
#if PQX_NATIVE_PTX
    cp_async_fence();
#endif
}

template <int N>
__device__ __forceinline__ void xr_cp_wait()
{
#if PQX_NATIVE_PTX
    cp_async_wait<N>();
#endif
}
#endif

#if !PQX_HIP
// One m16n8k16 step, c += A (16 x 16 fp16) * B (16 x 8 fp16). Every operand is a register: no
// fragment struct has its address taken, so the kernel keeps a zero stack frame. CUDA only: on HIP
// ExtRatesPlan::mma refuses (a wave32 WMMA form is follow-up work).
__device__ __forceinline__ void xr_mma16816(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                            uint32_t b0, uint32_t b1,
                                            float& c0, float& c1, float& c2, float& c3)
{
#if PQX_NATIVE_PTX
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
        : "=f"(c0), "=f"(c1), "=f"(c2), "=f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
#endif
    // CUDA host pass: device bodies are parsed and never emitted.
}
#endif

}  // namespace ext_rates

// Warp primitives and RDNA wave32 WMMA (gfx11 / gfx12) of the UTQ kernels (csrc/utq*), which include no vendored compat header.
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

// Compiler fences: no instruction. pqx_reg_fence keeps the values live in registers at this point; pqx_sched_fence is
// the same on CUDA, and on AMD it stops the scheduler from moving work across this point.
__device__ __forceinline__ void pqx_reg_fence() {}
__device__ __forceinline__ void pqx_reg_fence(uint32_t& a) { asm volatile("" : "+r"(a)); }
__device__ __forceinline__ void pqx_reg_fence(uint32_t& a, uint32_t& b) { asm volatile("" : "+r"(a), "+r"(b)); }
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

// Images with the FP8, INT8 and 4-bit matrix instructions that utq/utq_act.cuh uses: sm_121a and gfx1201. The bodies of the other
// images trap; utq_has_act refuses there
#if (defined(__CUDA_ARCH_SPECIFIC__) && __CUDA_ARCH_SPECIFIC__ == 1210) || (PQX_HIP && defined(__gfx1201__))
    #define PQX_ACT_NATIVE 1
#else
    #define PQX_ACT_NATIVE 0
#endif

__device__ __forceinline__ uint32_t pqx_cvt_fp8x2(float a, float b)    // two FP32 -> E4M3x2 in the low 16 bits, one RNE
{
#if PQX_ACT_NATIVE && PQX_HIP
    return __builtin_amdgcn_cvt_pk_fp8_f32(a, b, 0u, false);
#elif PQX_ACT_NATIVE
    uint16_t o;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(o) : "f"(b), "f"(a));      // the second source is the low byte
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
// RDNA 4 (gfx12): d = a (16 x 16, lane l: row l % 16, k 8 (l / 16) .. + 7) * b (lane l: column l % 16, the same k)
// + c (lane l: column l % 16, rows 8 (l / 16) .. + 7). Non-gfx12 targets trap (utq1_target refuses unsupported archs).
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
// RDNA 3 / 3.5 (gfx11, e.g. gfx1151 Strix Halo & gfx1100): d = a (16 x 16, lane l: row l % 16, k 0..15 in both
// half-waves) * b (lane l: column l % 16, k 0..15 in both half-waves) + c (lane l: column l % 16, interleaved rows
// 2 j + (l / 16) for j = 0..7). Non-gfx11 targets trap.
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
// gfx1201, the lanes of pqx_wmma_f16 on RDNA 4: k is 16 E4M3 or signed INT8, or 32 signed INT4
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

// A compiler fence, no instruction: without it the LDS loads of all K tiles of a step move ahead of the WMMAs (256 VGPRs and a spill)
__device__ __forceinline__ void pqx_sched_barrier()
{
#if PQX_ACT_NATIVE
    __builtin_amdgcn_sched_barrier(0);
#endif
}
#else
// sm_121a: d += a (16 rows) * b (8 columns) with k = 32 E4M3 or signed INT8, or 64 E2M1 with the UE4M3 block scales sa, sb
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

// 16 B global -> shared copy of the UTQ MMA ring, asynchronous (cp.async.cg); valid == false writes 16 zero bytes and
// reads nothing. pqx_cp_commit closes a group of copies; pqx_cp_wait<N> returns when at most N groups are pending.
__device__ __forceinline__ void pqx_cp16z(void* smem, const void* glob, bool valid)
{
#if PQX_NATIVE_PTX
    const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob), "r"(valid ? 16u : 0u) : "memory");
#endif
}

__device__ __forceinline__ void pqx_cp16z_u32(uint32_t s, const void* glob, bool valid)
{
#if PQX_NATIVE_PTX
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s), "l"(glob), "r"(valid ? 16u : 0u) : "memory");
#endif
}

// The same copy under a predicate, without a branch: the scheduler can then mix it with the MMAs around it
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
