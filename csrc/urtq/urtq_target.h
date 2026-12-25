#pragma once

// SPDX-License-Identifier: MIT
// The native target of one URTQ module on a device, shared by _urtq and _urtq_encode: "" when the module holds no native code
// for it. kernel is any kernel of the module; setup.py passes the compiled cubins of the module as PQX_URTQ_CUBIN_LIST.

#include <string>
#include <c10/cuda/CUDAGuard.h>
#include "pqx_compat.cuh"
#include "urtq/urtq_guards.h"

#if !defined(PQX_HIP)
#error "urtq_target.h requires PQX_HIP from pqx_compat.cuh"
#endif

#define PQX_URTQ_STR_IMPL(x) #x
#define PQX_URTQ_STR(x) PQX_URTQ_STR_IMPL(x)
#ifdef PQX_URTQ_CUBIN_LIST
static constexpr const char* kUrtqCompiledCubins = PQX_URTQ_STR(PQX_URTQ_CUBIN_LIST);
#else
static constexpr const char* kUrtqCompiledCubins = "";
#endif

static inline std::string urtq_native_target(int64_t device, const void* kernel)
{
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || device < 0 || device >= count)
    {
        (void) cudaGetLastError();
        return "";
    }
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));
    cudaDeviceProp prop;
    cudaFuncAttributes fa;
    if (cudaGetDeviceProperties(&prop, static_cast<int>(device)) != cudaSuccess ||
        cudaFuncGetAttributes(&fa, kernel) != cudaSuccess)
    {
        (void) cudaGetLastError();
        return "";
    }
    if (prop.warpSize != 32) return "";
#if PQX_HIP
    const std::string arch_full(prop.gcnArchName);
    const std::string arch = arch_full.substr(0, arch_full.find(':'));
    if (arch == "gfx1201" || arch == "gfx1151" || arch == "gfx1100") return arch;
    return "";
#else
    return urtq_cuda_target_name(prop.major, prop.minor, fa.binaryVersion, kUrtqCompiledCubins);
#endif
}
