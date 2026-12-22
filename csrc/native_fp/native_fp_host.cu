// SPDX-License-Identifier: MIT
// Host validation, dynamic hardware capability discovery, prepared BLAS / BLASLt handles,
// linear & MoE dispatch for pqx_ext._native_fp (CUDA sm_80..sm_121a and ROCm gfx1151/gfx1201).

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <utility>

#if defined(__HIP_PLATFORM_AMD__) || defined(USE_ROCM)
    #include <hipblas/hipblas.h>
    #include <hipblaslt/hipblaslt.h>
#else
    #include <cublas_v2.h>
    #include <cublasLt.h>
#endif

#include "native_fp/native_fp_plan.h"
#include "native_fp/native_fp_moe.cuh"

#define NFP_CUDA(call)                                                                              \
    do {                                                                                            \
        const cudaError_t e_ = (call);                                                              \
        TORCH_CHECK(e_ == cudaSuccess, "pqx_ext._native_fp: ", #call, ": ", cudaGetErrorString(e_)); \
    } while (0)

static void nfp_launched(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

static cudaStream_t nfp_stream(int device) { return at::cuda::getCurrentCUDAStream(device).stream(); }

// Fail-closed CUDA/HIP stream capture query.
static bool nfp_is_capturing(cudaStream_t st, const char* who)
{
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(st, &cap_st);
    TORCH_CHECK(e == cudaSuccess, who, ": stream capture query failed: ", cudaGetErrorString(e));
    return cap_st != cudaStreamCaptureStatusNone;
}

// ============================================================================
// Dedicated Per-Device BLAS + BLASLt Handles (Prepared Once, Caller-Owned WS)
// ============================================================================

struct NfpBlasSlot {
    std::mutex mu;
    cublasHandle_t blas = nullptr;
#if PQX_HIP
    hipblasLtHandle_t lt = nullptr;
#else
    cublasLtHandle_t lt = nullptr;
#endif
};

static NfpBlasSlot& nfp_blas_slot(int device)
{
    static std::mutex map_mu;
    static std::unordered_map<int, std::unique_ptr<NfpBlasSlot>> slots;
    std::lock_guard<std::mutex> lk(map_mu);
    auto& ptr = slots[device];
    if (!ptr) ptr = std::make_unique<NfpBlasSlot>();
    return *ptr;
}

static bool nfp_blas_is_prepared(int device)
{
    NfpBlasSlot& slot = nfp_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    return (slot.blas != nullptr) && (slot.lt != nullptr);
}

static void nfp_blas_set_workspace(cublasHandle_t h, void* ws, size_t bytes)
{
#if PQX_HIP
    TORCH_CUDABLAS_CHECK(hipblasSetWorkspace(h, ws, bytes));
#else
    TORCH_CUDABLAS_CHECK(cublasSetWorkspace(h, ws, bytes));
#endif
}

#if !PQX_HIP && defined(CUDA_VERSION) && CUDA_VERSION >= 12080
static std::pair<int, int> nfp_probe_blackwell_fp4(int dev, bool allow_init)
{
    static std::mutex probe_mu;
    static std::unordered_map<int, std::pair<int, int>> probe_cache;
    std::lock_guard<std::mutex> lk(probe_mu);
    auto it = probe_cache.find(dev);
    if (it != probe_cache.end()) return it->second;
    if (!allow_init) return {0, 0};

    NfpBlasSlot& slot = nfp_blas_slot(dev);
    std::lock_guard<std::mutex> blk(slot.mu);
    if (!slot.lt) return {0, 0};

    auto probe_mode = [&](cublasLtMatmulMatrixScale_t smode) -> int {
        const cudaDataType_t out_candidates[2] = {CUDA_R_16BF, CUDA_R_32F};
        for (int ci = 0; ci < 2; ++ci) {
            cublasLtMatmulDesc_t desc = nullptr;
            cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
            cublasLtMatmulPreference_t pref = nullptr;
            bool ok = (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
            const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
            const void* dummy_ptr = reinterpret_cast<const void*>(static_cast<uintptr_t>(0x10000u));
            if (ok) {
                ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_ptr, sizeof(dummy_ptr)) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, 128, 128, 128) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, 128, 128, 128) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatrixLayoutCreate(&layD, out_candidates[ci], 128, 128, 128) == CUBLAS_STATUS_SUCCESS);
                ok = ok && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
                const size_t ws_lim = kNfpBlasWsBytes;
                ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == CUBLAS_STATUS_SUCCESS);
            }
            bool found = false;
            if (ok) {
                cublasLtMatmulHeuristicResult_t res{};
                int returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD, layD, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    found = true;
                }
            }
            if (pref) cublasLtMatmulPreferenceDestroy(pref);
            if (layD) cublasLtMatrixLayoutDestroy(layD);
            if (layB) cublasLtMatrixLayoutDestroy(layB);
            if (layA) cublasLtMatrixLayoutDestroy(layA);
            if (desc) cublasLtMatmulDescDestroy(desc);
            if (found) return 1;
        }
        return 0;
    };
    const int nv = probe_mode(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
    const int mx = probe_mode(CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0);
    return probe_cache.emplace(dev, std::make_pair(nv, mx)).first->second;
}
#endif

void nfp_prepare_blas_device(int64_t device_i64)
{
    int count = 0;
    NFP_CUDA(cudaGetDeviceCount(&count));
    const int device = (device_i64 < 0) ? static_cast<int>(c10::cuda::current_device()) : static_cast<int>(device_i64);
    TORCH_CHECK(device >= 0 && device < count, "pqx_ext._native_fp: invalid device ", device);
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    const bool capturing = nfp_is_capturing(nfp_stream(device), "nfp_prepare_blas_device");

    {
        NfpBlasSlot& slot = nfp_blas_slot(device);
        std::lock_guard<std::mutex> lk(slot.mu);
        if (!slot.blas || !slot.lt) {
            TORCH_CHECK(!capturing,
                        "pqx_ext._native_fp: cannot initialize BLAS handles during CUDA/HIP graph capture; "
                        "call prepare_blas_device(device) outside capture");
        }
        if (!slot.blas) {
            cublasHandle_t h = nullptr;
            TORCH_CUDABLAS_CHECK(cublasCreate(&h));
            cudaStream_t st = nullptr;
            NFP_CUDA(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
            void* buf = nullptr;
            const size_t ws_bytes = 1u << 20;
            NFP_CUDA(cudaMalloc(&buf, 2048u + ws_bytes));
            NFP_CUDA(cudaMemsetAsync(buf, 0, 2048u, st));
            auto* base = static_cast<uint8_t*>(buf);
            const auto* a16 = reinterpret_cast<const uint16_t*>(base);
            const auto* b16 = reinterpret_cast<const uint16_t*>(base + 512u);
            auto* c32 = reinterpret_cast<float*>(base + 1024u);
            void* ws = base + 2048u;
            TORCH_CUDABLAS_CHECK(cublasSetStream(h, st));
            nfp_blas_set_workspace(h, ws, ws_bytes);
            TORCH_CUDABLAS_CHECK(cublasSetPointerMode(h, CUBLAS_POINTER_MODE_HOST));
            const float alpha = 1.0f, beta = 0.0f;
            TORCH_CUDABLAS_CHECK(cublasGemmEx(
                h, CUBLAS_OP_T, CUBLAS_OP_N, 16, 16, 16,
                &alpha, a16, CUDA_R_16F, 16, b16, CUDA_R_16F, 16,
                &beta,  c32, CUDA_R_32F, 16,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            NFP_CUDA(cudaStreamSynchronize(st));
            (void) cublasSetStream(h, nullptr);
            (void) cudaStreamDestroy(st);
            (void) cudaFree(buf);
            slot.blas = h;
        }
        if (!slot.lt) {
#if PQX_HIP
            hipblasLtHandle_t lth = nullptr;
            TORCH_CHECK(hipblasLtCreate(&lth) == HIPBLAS_STATUS_SUCCESS, "pqx_ext._native_fp: hipblasLtCreate failed");
            slot.lt = lth;
#else
            cublasLtHandle_t lth = nullptr;
            TORCH_CHECK(cublasLtCreate(&lth) == CUBLAS_STATUS_SUCCESS, "pqx_ext._native_fp: cublasLtCreate failed");
            slot.lt = lth;
#endif
        }
    }

#if !PQX_HIP && defined(CUDA_VERSION) && CUDA_VERSION >= 12080
    if (!capturing) {
        cudaDeviceProp prop;
        if (cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.major >= 10) {
            (void) nfp_probe_blackwell_fp4(device, true);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
}

static void nfp_blas_gemm_tn(int device, cudaStream_t st, void* blas_ws, size_t blas_ws_bytes,
                             int64_t m, int64_t n, int64_t k,
                             const void* a_ptr, const void* w_ptr, void* c_ptr,
                             int in_dt_code, int out_is_f32, int64_t ldc)
{
    TORCH_CHECK(m > 0 && n > 0 && k > 0 && ldc >= n &&
                m <= kNfpI32Max && n <= kNfpI32Max && k <= kNfpI32Max && ldc <= kNfpI32Max,
                "pqx_ext._native_fp: BLAS GEMM dimensions out of int32 range");
    NfpBlasSlot& slot = nfp_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    TORCH_CHECK(slot.blas != nullptr, "pqx_ext._native_fp: BLAS handle not prepared for device ", device);
    TORCH_CUDABLAS_CHECK(cublasSetStream(slot.blas, st));
    nfp_blas_set_workspace(slot.blas, blas_ws, blas_ws_bytes);
    TORCH_CUDABLAS_CHECK(cublasSetPointerMode(slot.blas, CUBLAS_POINTER_MODE_HOST));
    const float alpha = 1.0f, beta = 0.0f;
#if PQX_HIP
    const hipDataType in_dt = (in_dt_code == kNfpDtypeFp32) ? HIP_R_32F
                            : (in_dt_code == kNfpDtypeBf16) ? HIP_R_16BF : HIP_R_16F;
    const hipDataType out_dt = out_is_f32 ? HIP_R_32F : in_dt;
    TORCH_CUDABLAS_CHECK(hipblasGemmEx(
        slot.blas, HIPBLAS_OP_T, HIPBLAS_OP_N,
        static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
        &alpha, w_ptr, in_dt, static_cast<int>(k),
                a_ptr, in_dt, static_cast<int>(k),
        &beta,  c_ptr, out_dt, static_cast<int>(ldc),
        HIPBLAS_COMPUTE_32F, HIPBLAS_GEMM_DEFAULT));
#else
    const cudaDataType_t in_dt = (in_dt_code == kNfpDtypeFp32) ? CUDA_R_32F
                               : (in_dt_code == kNfpDtypeBf16) ? CUDA_R_16BF : CUDA_R_16F;
    const cudaDataType_t out_dt = out_is_f32 ? CUDA_R_32F : in_dt;
    const cublasGemmAlgo_t algo = (in_dt_code == kNfpDtypeFp32) ? CUBLAS_GEMM_DEFAULT : CUBLAS_GEMM_DEFAULT_TENSOR_OP;
    TORCH_CUDABLAS_CHECK(cublasGemmEx(
        slot.blas, CUBLAS_OP_T, CUBLAS_OP_N,
        static_cast<int>(n), static_cast<int>(m), static_cast<int>(k),
        &alpha, w_ptr, in_dt, static_cast<int>(k),
                a_ptr, in_dt, static_cast<int>(k),
        &beta,  c_ptr, out_dt, static_cast<int>(ldc),
        CUBLAS_COMPUTE_32F, algo));
#endif
}

// ============================================================================
// Dynamic Hardware Capability Discovery (Zero Hardcoded Hostnames)
// ============================================================================

int nfp_is_hip() { return PQX_HIP; }

NativeFpCaps nfp_device_capabilities(int64_t device_i64)
{
    NativeFpCaps c;
    c.abi_version = kNfpAbiVersion;
    c.backend = PQX_HIP ? "rocm" : "cuda";
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void) cudaGetLastError();
        return c;
    }
    const int dev = (device_i64 < 0) ? static_cast<int>(c10::cuda::current_device()) : static_cast<int>(device_i64);
    if (dev < 0 || dev >= count) return c;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(dev));
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return c;
    }
    c.device_name = prop.name;
    c.warp_size = prop.warpSize;
    c.sm_count = prop.multiProcessorCount;
    c.is_uma = prop.integrated ? 1 : 0;
    c.max_smem_per_sm = static_cast<int64_t>(prop.sharedMemPerMultiprocessor);
    c.max_smem_per_block = static_cast<int64_t>(prop.sharedMemPerBlock);

#if PQX_HIP
    std::string gcn = prop.gcnArchName;
    const size_t colon = gcn.find(':');
    if (colon != std::string::npos) gcn = gcn.substr(0, colon);
    c.arch = gcn;
    const bool is_gfx12 = gcn.rfind("gfx12", 0) == 0;
    const bool is_gfx11 = gcn.rfind("gfx11", 0) == 0;
    c.has_hw_fp4 = 0;
    c.has_hw_mxfp4 = 0;
    c.has_hw_fp8 = is_gfx12 ? 1 : 0;
    c.has_hw_fp16_tc = (is_gfx12 || is_gfx11) ? 1 : 0;
    if (gcn == "gfx1151" || gcn == "gfx1150") c.is_uma = 1; // Strix Halo / Strix Point APU
#else
    const int cc = prop.major * 10 + prop.minor;
    if (prop.major == 12 && prop.minor == 1) {
        c.arch = "sm_121a";
        c.is_uma = 1; // GB10 Grace-Blackwell unified memory architecture
    } else {
        c.arch = "sm_" + std::to_string(prop.major) + std::to_string(prop.minor);
    }
    c.has_hw_fp16_tc = (cc >= 80) ? 1 : 0;
    c.has_hw_fp8 = (cc >= 89) ? 1 : 0;
    #if defined(CUDA_VERSION) && CUDA_VERSION >= 12080
        if (prop.major >= 10) {
            const bool capturing = nfp_is_capturing(nfp_stream(dev), "nfp_device_capabilities");
            if (!capturing && !nfp_blas_is_prepared(dev)) {
                nfp_prepare_blas_device(dev);
            }
            const auto probed = nfp_probe_blackwell_fp4(dev, !capturing);
            c.has_hw_fp4 = probed.first;
            c.has_hw_mxfp4 = probed.second;
        } else {
            c.has_hw_fp4 = 0;
            c.has_hw_mxfp4 = 0;
        }
    #else
        c.has_hw_fp4 = 0;
        c.has_hw_mxfp4 = 0;
    #endif
#endif
    return c;
}

int64_t nfp_linear_workspace_bytes_host(int64_t m, int64_t n, int64_t k, int64_t fmt,
                                        int64_t out_elem_bytes, int64_t backend)
{
    size_t bytes = 0u;
    const bool ok = nfp_linear_workspace_bytes_checked(
        m, n, k, static_cast<int>(fmt), static_cast<int>(out_elem_bytes), static_cast<int>(backend), bytes);
    TORCH_CHECK(ok && bytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                "pqx_ext._native_fp: invalid or overflowing workspace dimensions (m=", m,
                ", n=", n, ", k=", k, ", fmt=", fmt, ", elem_bytes=", out_elem_bytes, ", backend=", backend, ")");
    return static_cast<int64_t>(bytes);
}

// ============================================================================
// Shared Validation & Non-Overlap Helpers
// ============================================================================

static void nfp_check_dense(const at::Tensor& t, const char* name, int device, int64_t align = 16)
{
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device().index() == device,
                "pqx_ext._native_fp: ", name, " must be on cuda:", device);
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage(),
                "pqx_ext._native_fp: ", name, " must be contiguous plain tensor");
    if (t.numel() > 0 && align > 1) {
        const auto addr = reinterpret_cast<uintptr_t>(t.data_ptr());
        TORCH_CHECK((addr % static_cast<uintptr_t>(align)) == 0u,
                    "pqx_ext._native_fp: ", name, " pointer not ", align, "-byte aligned");
    }
}

static void nfp_check_no_overlap(const at::Tensor& a, const char* aname,
                                 const at::Tensor& b, const char* bname, const char* who)
{
    if (!a.defined() || !b.defined() || a.numel() == 0 || b.numel() == 0) return;
    if (a.device() != b.device()) return;
    const auto a_lo = reinterpret_cast<uintptr_t>(a.data_ptr());
    const auto b_lo = reinterpret_cast<uintptr_t>(b.data_ptr());
    const size_t a_sz = static_cast<size_t>(a.nbytes());
    const size_t b_sz = static_cast<size_t>(b.nbytes());
    const uintptr_t a_hi = a_lo + a_sz;
    const uintptr_t b_hi = b_lo + b_sz;
    const bool disjoint = (a_hi <= b_lo) || (b_hi <= a_lo);
    TORCH_CHECK(disjoint, who, ": ", aname, " and ", bname, " must not alias or overlap in memory");
}

static int nfp_dtype_code(at::ScalarType dt, const char* who)
{
    if (dt == at::kHalf) return kNfpDtypeFp16;
    if (dt == at::kBFloat16) return kNfpDtypeBf16;
    if (dt == at::kFloat) return kNfpDtypeFp32;
    TORCH_CHECK(false, who, ": unsupported dtype ", dt);
    return kNfpDtypeFp16;
}

struct NfpWeightSpec {
    int64_t n = 0;
    int64_t k = 0;
    int64_t scale_k_stride = 0;
    const float* gs_ptr = nullptr;
};

static NfpWeightSpec nfp_validate_weight(
    const at::Tensor& w,
    const std::optional<at::Tensor>& s_opt,
    const std::optional<at::Tensor>& gs_opt,
    int fmt,
    int device,
    const char* who)
{
    TORCH_CHECK(nfp_fmt_is_valid_moe(fmt), who, ": invalid fmt ", fmt);
    // Packed 4-bit uses 8-byte vector loads (K % 16 == 0 -> row stride multiple of 8 B);
    // FP8 kernels check alignment dynamically and fall back to scalar loads (supports unaligned stacked slices);
    // BF16/FP16 passthrough requires 2-byte natural alignment.
    const int64_t w_align = nfp_fmt_is_packed4(fmt) ? 8
                          : ((fmt == kNfpFmtBf16 || fmt == kNfpFmtFp16) ? 2 : 1);
    nfp_check_dense(w, "weight", device, w_align);
    TORCH_CHECK(w.dim() == 2 && w.size(0) > 0 && w.size(1) > 0, who, ": weight must be non-empty 2D [N, K_packed]");

    NfpWeightSpec spec;
    spec.n = w.size(0);
    TORCH_CHECK(spec.n <= kNfpI32Max, who, ": weight N exceeds int32 limit");

    if (fmt == kNfpFmtNvfp4) {
        TORCH_CHECK(w.scalar_type() == at::kByte, who, ": nvfp4 weight must be uint8");
        TORCH_CHECK(w.size(1) <= (kNfpI32Max / 2), who, ": nvfp4 K exceeds int32 limit");
        spec.k = w.size(1) * 2;
        TORCH_CHECK(spec.k % 16 == 0, who, ": nvfp4 K must be divisible by 16");
        TORCH_CHECK(s_opt.has_value(), who, ": nvfp4 requires weight_scale");
        nfp_check_dense(*s_opt, "weight_scale", device, 1);
        TORCH_CHECK(s_opt->scalar_type() == at::kFloat8_e4m3fn || s_opt->scalar_type() == at::kByte,
                    who, ": nvfp4 weight_scale must be float8_e4m3fn (or uint8)");
        TORCH_CHECK(s_opt->dim() == 2 && s_opt->size(0) == spec.n && s_opt->size(1) == spec.k / 16,
                    who, ": nvfp4 weight_scale shape mismatch");
        TORCH_CHECK(gs_opt.has_value(), who, ": nvfp4 requires weight_global_scale");
        nfp_check_dense(*gs_opt, "weight_global_scale", device, 4);
        TORCH_CHECK(gs_opt->scalar_type() == at::kFloat && gs_opt->numel() == 1 && gs_opt->dim() <= 1,
                    who, ": nvfp4 weight_global_scale must be float32 [1]");
        spec.scale_k_stride = spec.k / 16;
        spec.gs_ptr = gs_opt->data_ptr<float>();
    } else if (fmt == kNfpFmtMxfp4) {
        TORCH_CHECK(w.scalar_type() == at::kByte, who, ": mxfp4 weight must be uint8");
        TORCH_CHECK(w.size(1) <= (kNfpI32Max / 2), who, ": mxfp4 K exceeds int32 limit");
        spec.k = w.size(1) * 2;
        TORCH_CHECK(spec.k % 32 == 0, who, ": mxfp4 K must be divisible by 32");
        TORCH_CHECK(s_opt.has_value(), who, ": mxfp4 requires weight_scale");
        nfp_check_dense(*s_opt, "weight_scale", device, 1);
        TORCH_CHECK(s_opt->scalar_type() == at::kByte, who, ": mxfp4 weight_scale must be uint8 UE8M0");
        TORCH_CHECK(s_opt->dim() == 2 && s_opt->size(0) == spec.n && s_opt->size(1) == spec.k / 32,
                    who, ": mxfp4 weight_scale shape mismatch");
        spec.scale_k_stride = spec.k / 32;
    } else if (fmt == kNfpFmtFp8Channel) {
        TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn || w.scalar_type() == at::kByte,
                    who, ": fp8_e4m3_channel weight must be float8_e4m3fn");
        spec.k = w.size(1);
        TORCH_CHECK(spec.k <= kNfpI32Max, who, ": fp8_e4m3_channel K exceeds int32 limit");
        TORCH_CHECK(s_opt.has_value(), who, ": fp8_e4m3_channel requires weight_scale");
        nfp_check_dense(*s_opt, "weight_scale", device, 4);
        TORCH_CHECK(s_opt->scalar_type() == at::kFloat, who, ": fp8_e4m3_channel weight_scale must be float32");
        const bool ok_shape = (s_opt->dim() == 1 && s_opt->size(0) == spec.n)
                           || (s_opt->dim() == 2 && s_opt->size(0) == spec.n && s_opt->size(1) == 1);
        TORCH_CHECK(ok_shape, who, ": fp8_e4m3_channel weight_scale must be [N] or [N, 1]");
        spec.scale_k_stride = 1;
    } else if (fmt == kNfpFmtFp8Block) {
        TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn || w.scalar_type() == at::kByte,
                    who, ": fp8_e4m3_block weight must be float8_e4m3fn");
        spec.k = w.size(1);
        TORCH_CHECK(spec.k <= kNfpI32Max, who, ": fp8_e4m3_block K exceeds int32 limit");
        TORCH_CHECK(s_opt.has_value(), who, ": fp8_e4m3_block requires weight_scale_inv");
        nfp_check_dense(*s_opt, "weight_scale_inv", device, 4);
        TORCH_CHECK(s_opt->scalar_type() == at::kFloat, who, ": fp8_e4m3_block weight_scale_inv must be float32");
        const int64_t bn = nfp_cdiv64(spec.n, 128);
        const int64_t bk = nfp_cdiv64(spec.k, 128);
        TORCH_CHECK(s_opt->dim() == 2 && s_opt->size(0) == bn && s_opt->size(1) == bk,
                    who, ": fp8_e4m3_block weight_scale_inv must be [ceil(N/128), ceil(K/128)]");
        spec.scale_k_stride = bk;
    } else if (fmt == kNfpFmtMxfp8) {
        TORCH_CHECK(w.scalar_type() == at::kFloat8_e4m3fn || w.scalar_type() == at::kByte,
                    who, ": mxfp8_e4m3 weight must be float8_e4m3fn");
        spec.k = w.size(1);
        TORCH_CHECK(spec.k <= kNfpI32Max, who, ": mxfp8_e4m3 K exceeds int32 limit");
        TORCH_CHECK(spec.k % 32 == 0, who, ": mxfp8_e4m3 K must be divisible by 32");
        TORCH_CHECK(s_opt.has_value(), who, ": mxfp8_e4m3 requires weight_scale");
        nfp_check_dense(*s_opt, "weight_scale", device, 1);
        TORCH_CHECK(s_opt->scalar_type() == at::kByte, who, ": mxfp8_e4m3 weight_scale must be uint8 UE8M0");
        TORCH_CHECK(s_opt->dim() == 2 && s_opt->size(0) == spec.n && s_opt->size(1) == spec.k / 32,
                    who, ": mxfp8_e4m3 weight_scale shape mismatch");
        spec.scale_k_stride = spec.k / 32;
    } else if (fmt == kNfpFmtBf16) {
        TORCH_CHECK(w.scalar_type() == at::kBFloat16, who, ": bf16 passthrough weight must be bfloat16");
        spec.k = w.size(1);
        TORCH_CHECK(spec.k <= kNfpI32Max, who, ": bf16 K exceeds int32 limit");
    } else if (fmt == kNfpFmtFp16) {
        TORCH_CHECK(w.scalar_type() == at::kHalf, who, ": fp16 passthrough weight must be float16");
        spec.k = w.size(1);
        TORCH_CHECK(spec.k <= kNfpI32Max, who, ": fp16 K exceeds int32 limit");
    }
    return spec;
}

struct NfpLinearArgs {
    int device = 0;
    int64_t m = 0;
    NfpWeightSpec ws{};
    int is_bf16 = 0;
    int bias_dt = kNfpDtypeFp16;
    const void* bias_ptr = nullptr;
};

// Single shared validator for ALL linear entrypoints (gemv, dequant_blas, hw_fp8, hw_fp4).
static NfpLinearArgs nfp_validate_linear_args(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& bias,
    int fmt,
    const at::Tensor& out,
    const at::Tensor& work,
    bool check_work,
    int64_t max_m,
    const char* who)
{
    TORCH_CHECK(nfp_fmt_is_valid_linear(fmt), who, ": invalid fmt ", fmt);
    TORCH_CHECK(x.defined() && x.is_cuda(), who, ": x must be CUDA/ROCm tensor");
    NfpLinearArgs a{};
    a.device = x.device().index();

    nfp_check_dense(x, "x", a.device, 16);
    TORCH_CHECK(x.dim() == 2 && x.size(0) >= 1 && x.size(0) <= kNfpI32Max,
                who, ": x must be non-empty 2D [M, K] within int32 limits");
    if (max_m > 0) {
        TORCH_CHECK(x.size(0) <= max_m, who, ": x.size(0) must be <= ", max_m);
    }
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16,
                who, ": x must be float16 or bfloat16");
    a.m = x.size(0);
    a.is_bf16 = (x.scalar_type() == at::kBFloat16) ? 1 : 0;

    a.ws = nfp_validate_weight(weight, weight_scale, weight_global_scale, fmt, a.device, who);
    TORCH_CHECK(x.size(1) == a.ws.k, who, ": x.size(1) (", x.size(1), ") != K (", a.ws.k, ")");

    nfp_check_dense(out, "out", a.device, 16);
    TORCH_CHECK(out.dim() == 2 && out.size(0) == a.m && out.size(1) == a.ws.n &&
                out.scalar_type() == x.scalar_type(),
                who, ": out must be [M, N] matching x dtype");

    if (bias.has_value()) {
        nfp_check_dense(*bias, "bias", a.device, 4);
        TORCH_CHECK(bias->dim() == 1 && bias->size(0) == a.ws.n, who, ": bias must be 1D [N]");
        a.bias_dt = nfp_dtype_code(bias->scalar_type(), who);
        a.bias_ptr = bias->data_ptr();
    }

    // Reject overlapping output against any input tensor
    nfp_check_no_overlap(out, "out", x, "x", who);
    nfp_check_no_overlap(out, "out", weight, "weight", who);
    nfp_check_no_overlap(out, "out", weight_scale, "weight_scale", who);
    if (weight_global_scale.has_value()) nfp_check_no_overlap(out, "out", *weight_global_scale, "weight_global_scale", who);
    if (bias.has_value()) nfp_check_no_overlap(out, "out", *bias, "bias", who);

    if (check_work) {
        nfp_check_dense(work, "work", a.device, 256);
        nfp_check_no_overlap(work, "work", x, "x", who);
        nfp_check_no_overlap(work, "work", weight, "weight", who);
        nfp_check_no_overlap(work, "work", weight_scale, "weight_scale", who);
        if (weight_global_scale.has_value()) nfp_check_no_overlap(work, "work", *weight_global_scale, "weight_global_scale", who);
        if (bias.has_value()) nfp_check_no_overlap(work, "work", *bias, "bias", who);
        nfp_check_no_overlap(work, "work", out, "out", who);
    }
    return a;
}

static void nfp_launch_dequant_strip(
    const void* w, const void* s, const float* gs, void* out,
    int64_t n_total, int64_t k, int64_t n_offset, int64_t n_rows,
    int64_t scale_k_stride, int fmt, int out_dtype, cudaStream_t st)
{
    NfpDequantParams p{};
    p.w = w; p.s = s; p.gs = gs; p.out = out;
    p.n_total = n_total; p.k = k; p.n_offset = n_offset; p.n_rows = n_rows;
    p.scale_k_stride = scale_k_stride; p.out_dtype = out_dtype;

    if (fmt == kNfpFmtNvfp4) {
        const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nfp_cdiv64(k / 16, 256)));
        nfp_dequant_nvfp4<<<grid, 256, 0, st>>>(p);
    } else if (fmt == kNfpFmtMxfp4) {
        const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nfp_cdiv64(k / 16, 256)));
        nfp_dequant_mxfp4<<<grid, 256, 0, st>>>(p);
    } else if (fmt == kNfpFmtFp8Channel) {
        const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nfp_cdiv64(nfp_cdiv64(k, 4), 256)));
        nfp_dequant_fp8_ch<<<grid, 256, 0, st>>>(p);
    } else if (fmt == kNfpFmtFp8Block) {
        const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nfp_cdiv64(nfp_cdiv64(k, 4), 256)));
        nfp_dequant_fp8_blk<<<grid, 256, 0, st>>>(p);
    } else if (fmt == kNfpFmtMxfp8) {
        const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nfp_cdiv64(k / 8, 256)));
        nfp_dequant_mxfp8<<<grid, 256, 0, st>>>(p);
    } else {
        TORCH_CHECK(false, "nfp_launch_dequant_strip: unsupported fmt ", fmt);
    }
    nfp_launched("nfp_dequant");
}

static void nfp_launch_cast_h16_strip(
    const void* w, void* out, int64_t n_total, int64_t k,
    int64_t n_offset, int64_t n_rows, int src_is_bf16, int out_dtype, cudaStream_t st)
{
    NfpDequantParams p{};
    p.w = w; p.s = nullptr; p.gs = nullptr; p.out = out;
    p.n_total = n_total; p.k = k; p.n_offset = n_offset; p.n_rows = n_rows;
    p.scale_k_stride = src_is_bf16;
    p.out_dtype = out_dtype;
    const dim3 grid(static_cast<unsigned>(n_rows), static_cast<unsigned>(nfp_cdiv64(k, 256)));
    nfp_cast_h16_strip<<<grid, 256, 0, st>>>(p);
    nfp_launched("nfp_cast_h16_strip");
}

// ============================================================================
// Public Entrypoints: dequant_into, gemv_into, dequant_blas_into
// ============================================================================

void nfp_dequant_into(
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    int64_t fmt_i64,
    at::Tensor& out)
{
    const int fmt = static_cast<int>(fmt_i64);
    TORCH_CHECK(nfp_fmt_is_valid_linear(fmt), "nfp_dequant_into: invalid fmt ", fmt);
    TORCH_CHECK(weight.defined() && weight.is_cuda(), "nfp_dequant_into: weight must be CUDA/ROCm tensor");
    const int device = weight.device().index();
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device));

    const NfpWeightSpec ws = nfp_validate_weight(weight, weight_scale, weight_global_scale, fmt, device, "nfp_dequant_into");
    nfp_check_dense(out, "out", device, 16);
    TORCH_CHECK(out.dim() == 2 && out.size(0) == ws.n && out.size(1) == ws.k,
                "nfp_dequant_into: out shape must be [N, K]");
    nfp_check_no_overlap(out, "out", weight, "weight", "nfp_dequant_into");
    nfp_check_no_overlap(out, "out", weight_scale, "weight_scale", "nfp_dequant_into");
    if (weight_global_scale.has_value()) {
        nfp_check_no_overlap(out, "out", *weight_global_scale, "weight_global_scale", "nfp_dequant_into");
    }

    const int out_dt = nfp_dtype_code(out.scalar_type(), "nfp_dequant_into");
    const cudaStream_t st = nfp_stream(device);

    for (int64_t n0 = 0; n0 < ws.n; n0 += 32768) {
        const int64_t nr = nfp_imin64(32768, ws.n - n0);
        const size_t elem_b = static_cast<size_t>(out.element_size());
        void* out_ptr = static_cast<uint8_t*>(out.data_ptr()) + static_cast<size_t>(n0) * static_cast<size_t>(ws.k) * elem_b;
        nfp_launch_dequant_strip(weight.data_ptr(), weight_scale.data_ptr(), ws.gs_ptr, out_ptr,
                                 ws.n, ws.k, n0, nr, ws.scale_k_stride, fmt, out_dt, st);
    }
}

void nfp_gemv_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt_i64,
    at::Tensor& out,
    at::Tensor& work)
{
    const int fmt = static_cast<int>(fmt_i64);
    const NfpLinearArgs a = nfp_validate_linear_args(
        x, weight, weight_scale, weight_global_scale, bias, fmt, out, work, false, kNfpGemvMaxM, "nfp_gemv_into");
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(a.device));

    int sm_count = 0;
    NFP_CUDA(cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, a.device));
    const int ksplit = nfp_choose_ksplit(a.ws.n, a.ws.k, sm_count, fmt);

    float* partials = nullptr;
    if (ksplit > 1) {
        nfp_check_dense(work, "work", a.device, 256);
        nfp_check_no_overlap(work, "work", x, "x", "nfp_gemv_into");
        nfp_check_no_overlap(work, "work", weight, "weight", "nfp_gemv_into");
        nfp_check_no_overlap(work, "work", weight_scale, "weight_scale", "nfp_gemv_into");
        if (weight_global_scale.has_value()) nfp_check_no_overlap(work, "work", *weight_global_scale, "weight_global_scale", "nfp_gemv_into");
        if (bias.has_value()) nfp_check_no_overlap(work, "work", *bias, "bias", "nfp_gemv_into");
        nfp_check_no_overlap(work, "work", out, "out", "nfp_gemv_into");
        size_t t1 = 0u, t2 = 0u, need = 0u;
        TORCH_CHECK(nfp_checked_mul(static_cast<size_t>(ksplit), static_cast<size_t>(a.m), t1) &&
                    nfp_checked_mul(t1, static_cast<size_t>(a.ws.n), t2) &&
                    nfp_checked_mul(t2, sizeof(float), need),
                    "nfp_gemv_into: split-K buffer size overflow");
        TORCH_CHECK(static_cast<size_t>(work.nbytes()) >= need,
                    "nfp_gemv_into: workspace too small (", work.nbytes(), " < ", need, ")");
        partials = reinterpret_cast<float*>(work.data_ptr());
    }

    NfpGemvParams p{};
    p.x = x.data_ptr();
    p.w = weight.data_ptr();
    p.s = weight_scale.data_ptr();
    p.gs = a.ws.gs_ptr;
    p.bias = a.bias_ptr;
    p.out = out.data_ptr();
    p.partials = partials;
    p.m = a.m;
    p.n = a.ws.n;
    p.k = a.ws.k;
    p.scale_k_stride = a.ws.scale_k_stride;
    p.ksplit = ksplit;
    p.x_is_bf16 = a.is_bf16;
    p.bias_dtype = a.bias_dt;

    const cudaStream_t st = nfp_stream(a.device);
    const dim3 grid(static_cast<unsigned>(nfp_cdiv64(a.ws.n, 4)), static_cast<unsigned>(ksplit));
    const bool r1 = (a.m == 1);

    if (fmt == kNfpFmtNvfp4) {
        if (r1) {
            nfp_gemv_nvfp4_r1<<<grid, 128, 0, st>>>(p);
        } else {
            nfp_gemv_nvfp4_r8<<<grid, 128, 0, st>>>(p);
        }
    } else if (fmt == kNfpFmtMxfp4) {
        if (r1) {
            nfp_gemv_mxfp4_r1<<<grid, 128, 0, st>>>(p);
        } else {
            nfp_gemv_mxfp4_r8<<<grid, 128, 0, st>>>(p);
        }
    } else if (fmt == kNfpFmtFp8Channel) {
        if (r1) {
            nfp_gemv_fp8_ch_r1<<<grid, 128, 0, st>>>(p);
        } else {
            nfp_gemv_fp8_ch_r8<<<grid, 128, 0, st>>>(p);
        }
    } else if (fmt == kNfpFmtFp8Block) {
        if (r1) {
            nfp_gemv_fp8_blk_r1<<<grid, 128, 0, st>>>(p);
        } else {
            nfp_gemv_fp8_blk_r8<<<grid, 128, 0, st>>>(p);
        }
    } else {
        if (r1) {
            nfp_gemv_mxfp8_r1<<<grid, 128, 0, st>>>(p);
        } else {
            nfp_gemv_mxfp8_r8<<<grid, 128, 0, st>>>(p);
        }
    }
    nfp_launched("nfp_gemv");

    if (ksplit > 1) {
        const dim3 rgrid(static_cast<unsigned>(nfp_cdiv64(a.ws.n, 256)), static_cast<unsigned>(a.m));
        nfp_splitk_reduce<<<rgrid, 256, 0, st>>>(p);
        nfp_launched("nfp_splitk_reduce");
    }
}

void nfp_dequant_blas_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt_i64,
    at::Tensor& out,
    at::Tensor& work)
{
    const int fmt = static_cast<int>(fmt_i64);
    const NfpLinearArgs a = nfp_validate_linear_args(
        x, weight, weight_scale, weight_global_scale, bias, fmt, out, work, true, 0, "nfp_dequant_blas_into");
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(a.device));
    const cudaStream_t st = nfp_stream(a.device);

    const bool capturing = nfp_is_capturing(st, "nfp_dequant_blas_into");
    if (capturing) {
        TORCH_CHECK(nfp_blas_is_prepared(a.device),
                    "nfp_dequant_blas_into: BLAS handles must be prepared outside CUDA/HIP graph capture");
    } else {
        nfp_prepare_blas_device(a.device);
    }

    const int out_dt = a.is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp16;
    const int64_t n_strip = nfp_dequant_blas_n_strip(a.m, a.ws.n, a.ws.k, 2, a.bias_ptr != nullptr);
    size_t w_raw = 0u, w_strip_bytes = 0u, c_raw = 0u, c32_bytes = 0u, need = 0u;
    TORCH_CHECK(nfp_checked_mul(static_cast<size_t>(n_strip), static_cast<size_t>(a.ws.k), w_raw) &&
                nfp_checked_mul(w_raw, 2u, w_raw) &&
                nfp_checked_align_up(w_raw, kNfpWsAlign, w_strip_bytes),
                "nfp_dequant_blas_into: weight strip overflow");
    if (a.bias_ptr) {
        TORCH_CHECK(nfp_checked_mul(static_cast<size_t>(a.m), static_cast<size_t>(n_strip), c_raw) &&
                    nfp_checked_mul(c_raw, sizeof(float), c_raw) &&
                    nfp_checked_align_up(c_raw, kNfpWsAlign, c32_bytes),
                    "nfp_dequant_blas_into: FP32 C strip overflow");
    }
    TORCH_CHECK(nfp_checked_add(w_strip_bytes, c32_bytes, need) &&
                nfp_checked_add(need, kNfpBlasWsBytes, need),
                "nfp_dequant_blas_into: workspace size overflow");
    TORCH_CHECK(static_cast<size_t>(work.nbytes()) >= need,
                "nfp_dequant_blas_into: workspace too small (", work.nbytes(), " < ", need, ")");

    uint8_t* wbase = static_cast<uint8_t*>(work.data_ptr());
    void* w_strip_buf = wbase;
    float* c32_buf = a.bias_ptr ? reinterpret_cast<float*>(wbase + w_strip_bytes) : nullptr;
    void* blas_ws = wbase + w_strip_bytes + c32_bytes;

    for (int64_t n0 = 0; n0 < a.ws.n; n0 += n_strip) {
        const int64_t nr = nfp_imin64(n_strip, a.ws.n - n0);
        nfp_launch_dequant_strip(weight.data_ptr(), weight_scale.data_ptr(), a.ws.gs_ptr, w_strip_buf,
                                 a.ws.n, a.ws.k, n0, nr, a.ws.scale_k_stride, fmt, out_dt, st);
        if (a.bias_ptr) {
            nfp_blas_gemm_tn(a.device, st, blas_ws, kNfpBlasWsBytes, a.m, nr, a.ws.k,
                             x.data_ptr(), w_strip_buf, c32_buf, out_dt, 1, nr);
            NfpEpilogueParams ep{};
            ep.c32 = c32_buf; ep.scale_a = nullptr; ep.scale_b = nullptr;
            ep.bias = a.bias_ptr; ep.out = out.data_ptr();
            ep.m = a.m; ep.n_total = a.ws.n; ep.n_offset = n0; ep.n_strip = nr;
            ep.out_is_bf16 = a.is_bf16; ep.bias_dtype = a.bias_dt;
            const dim3 egrid(static_cast<unsigned>(a.m), static_cast<unsigned>(nfp_cdiv64(nr, 256)));
            nfp_bias_cast_epilogue<<<egrid, 256, 0, st>>>(ep);
            nfp_launched("nfp_bias_cast_epilogue");
        } else {
            void* out_slice = static_cast<uint16_t*>(out.data_ptr()) + n0;
            nfp_blas_gemm_tn(a.device, st, blas_ws, kNfpBlasWsBytes, a.m, nr, a.ws.k,
                             x.data_ptr(), w_strip_buf, out_slice, out_dt, 0, a.ws.n);
        }
    }
}

// ============================================================================
// Native Hardware FP8 Tensor Core GEMM (cublasLt sm_89+/sm_121a & hipBLASLt gfx1201)
// ============================================================================

bool nfp_hw_fp8_gemm_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt_i64,
    at::Tensor& out,
    at::Tensor& work)
{
    const int fmt = static_cast<int>(fmt_i64);
    const NfpLinearArgs a = nfp_validate_linear_args(
        x, weight, weight_scale, std::nullopt, bias, fmt, out, work, true, 0, "nfp_hw_fp8_gemm_into");
    if (fmt != kNfpFmtFp8Channel) return false;

    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(a.device));
    const cudaStream_t st = nfp_stream(a.device);
    const bool capturing = nfp_is_capturing(st, "nfp_hw_fp8_gemm_into");
    if (capturing && !nfp_blas_is_prepared(a.device)) return false;

    const NativeFpCaps caps = nfp_device_capabilities(a.device);
    if (!caps.has_hw_fp8) return false;

    const int64_t m = a.m;
    const int64_t n = a.ws.n;
    const int64_t k = a.ws.k;
    if ((k % 16) != 0 || (n % 16) != 0) return false;
    // cublasLt / hipBLASLt requires 16-byte aligned FP8 weight matrix
    if ((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) != 0u) return false;

    size_t x8_bytes = 0u, sa_bytes = 0u, c32_bytes = 0u, need = 0u, tmp = 0u;
    if (!nfp_checked_mul(static_cast<size_t>(m), static_cast<size_t>(k), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, x8_bytes)) return false;
    if (!nfp_checked_add(static_cast<size_t>(m), 4u, tmp) ||
        !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, sa_bytes)) return false;
    if (!nfp_checked_mul(static_cast<size_t>(m), static_cast<size_t>(n), tmp) ||
        !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, c32_bytes)) return false;
    if (!nfp_checked_add(x8_bytes, sa_bytes, need) ||
        !nfp_checked_add(need, c32_bytes, need) ||
        !nfp_checked_add(need, kNfpBlasWsBytes, need)) return false;
    if (static_cast<size_t>(work.nbytes()) < need) return false;

    if (!capturing) nfp_prepare_blas_device(a.device);

    uint8_t* wbase = static_cast<uint8_t*>(work.data_ptr());
    void* x8_buf = wbase;
    float* sa_buf = reinterpret_cast<float*>(wbase + x8_bytes);
    float* c32_buf = reinterpret_cast<float*>(wbase + x8_bytes + sa_bytes);
    void* blas_ws = wbase + x8_bytes + sa_bytes + c32_bytes;

    // 1. Dynamic per-row FP8 E4M3fn activation quantization
    NfpActQuantParams qp{};
    qp.x = x.data_ptr();
    qp.q_out = x8_buf;
    qp.scale_out = sa_buf;
    qp.global_scale = nullptr;
    qp.m = m; qp.k = k; qp.k_sf_padded = 0; qp.x_is_bf16 = a.is_bf16;
    nfp_quant_act_fp8_rowwise<<<static_cast<unsigned>(nfp_cdiv64(m, 4)), 128, 0, st>>>(qp);
    nfp_launched("nfp_quant_act_fp8_rowwise");

    // 2. Native cublasLt / hipBLASLt FP8 GEMM
    NfpBlasSlot& slot = nfp_blas_slot(a.device);
    std::lock_guard<std::mutex> lk(slot.mu);
    const float alpha = 1.0f, beta = 0.0f;
    bool direct_outer_vec_ok = false;

#if PQX_HIP
    const hipDataType out_dt = a.is_bf16 ? HIP_R_16BF : HIP_R_16F;
    {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        bool ok = (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        if (ok) {
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS);
            const hipblasLtMatmulMatrixScale_t smode = HIPBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
            const void* w_scale_ptr = weight_scale.data_ptr();
            const void* x_scale_ptr = sa_buf;
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr, sizeof(w_scale_ptr)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr, sizeof(x_scale_ptr)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatrixLayoutCreate(&layA, HIP_R_8F_E4M3, k, n, k) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatrixLayoutCreate(&layB, HIP_R_8F_E4M3, k, m, k) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatrixLayoutCreate(&layD, a.bias_ptr ? HIP_R_32F : out_dt, n, m, n) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS);
            const size_t ws_lim = kNfpBlasWsBytes;
            ok = ok && (hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == HIPBLAS_STATUS_SUCCESS);
        }
        if (ok) {
            hipblasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            const hipblasStatus_t hs = hipblasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD, layD, pref, 1, &res, &returned);
            if (hs == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                void* d_ptr = a.bias_ptr ? static_cast<void*>(c32_buf) : out.data_ptr();
                if (hipblasLtMatmul(slot.lt, desc, &alpha, weight.data_ptr(), layA, x8_buf, layB, &beta, d_ptr, layD, d_ptr, layD,
                                    &res.algo, blas_ws, kNfpBlasWsBytes, st) == HIPBLAS_STATUS_SUCCESS) {
                    direct_outer_vec_ok = true;
                }
            }
        }
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (layD) hipblasLtMatrixLayoutDestroy(layD);
        if (layB) hipblasLtMatrixLayoutDestroy(layB);
        if (layA) hipblasLtMatrixLayoutDestroy(layA);
        if (desc) hipblasLtMatmulDescDestroy(desc);
    }
    if (direct_outer_vec_ok) {
        if (a.bias_ptr) {
            NfpEpilogueParams ep{};
            ep.c32 = c32_buf; ep.scale_a = nullptr; ep.scale_b = nullptr;
            ep.bias = a.bias_ptr; ep.out = out.data_ptr();
            ep.m = m; ep.n_total = n; ep.n_offset = 0; ep.n_strip = n;
            ep.out_is_bf16 = a.is_bf16; ep.bias_dtype = a.bias_dt;
            const dim3 egrid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(n, 256)));
            nfp_bias_cast_epilogue<<<egrid, 256, 0, st>>>(ep);
            nfp_launched("nfp_bias_cast_epilogue");
        }
        return true;
    }
    {
        hipblasLtMatmulDesc_t desc = nullptr;
        hipblasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
        hipblasLtMatmulPreference_t pref = nullptr;
        bool ok = (hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS);
        const hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
        if (ok) {
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatrixLayoutCreate(&layA, HIP_R_8F_E4M3, k, n, k) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatrixLayoutCreate(&layB, HIP_R_8F_E4M3, k, m, k) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatrixLayoutCreate(&layD, HIP_R_32F, n, m, n) == HIPBLAS_STATUS_SUCCESS);
            ok = ok && (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS);
            const size_t ws_lim = kNfpBlasWsBytes;
            ok = ok && (hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == HIPBLAS_STATUS_SUCCESS);
        }
        bool ran = false;
        if (ok) {
            hipblasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            if (hipblasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD, layD, pref, 1, &res, &returned) == HIPBLAS_STATUS_SUCCESS && returned > 0) {
                if (hipblasLtMatmul(slot.lt, desc, &alpha, weight.data_ptr(), layA, x8_buf, layB, &beta, c32_buf, layD, c32_buf, layD,
                                    &res.algo, blas_ws, kNfpBlasWsBytes, st) == HIPBLAS_STATUS_SUCCESS) {
                    ran = true;
                }
            }
        }
        if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        if (layD) hipblasLtMatrixLayoutDestroy(layD);
        if (layB) hipblasLtMatrixLayoutDestroy(layB);
        if (layA) hipblasLtMatrixLayoutDestroy(layA);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (!ran) return false;

        NfpEpilogueParams ep{};
        ep.c32 = c32_buf; ep.scale_a = sa_buf; ep.scale_b = weight_scale.data_ptr<float>();
        ep.bias = a.bias_ptr; ep.out = out.data_ptr();
        ep.m = m; ep.n_total = n; ep.n_offset = 0; ep.n_strip = n;
        ep.out_is_bf16 = a.is_bf16; ep.bias_dtype = a.bias_dt;
        const dim3 egrid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(n, 256)));
        nfp_bias_cast_epilogue<<<egrid, 256, 0, st>>>(ep);
        nfp_launched("nfp_bias_cast_epilogue");
        return true;
    }
#else
    #if defined(CUDA_VERSION) && CUDA_VERSION >= 12090
    if (caps.arch != "sm_89") {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        const cudaDataType_t out_dt = a.is_bf16 ? CUDA_R_16BF : CUDA_R_16F;
        bool ok = (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        if (ok) {
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
            const cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_OUTER_VEC_32F;
            const void* w_scale_ptr = weight_scale.data_ptr();
            const void* x_scale_ptr = sa_buf;
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_scale_ptr, sizeof(w_scale_ptr)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_scale_ptr, sizeof(x_scale_ptr)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, k, n, k) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, k, m, k) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatrixLayoutCreate(&layD, a.bias_ptr ? CUDA_R_32F : out_dt, n, m, n) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
            const size_t ws_lim = kNfpBlasWsBytes;
            ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == CUBLAS_STATUS_SUCCESS);
        }
        if (ok) {
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            if (cublasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD, layD, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                void* d_ptr = a.bias_ptr ? static_cast<void*>(c32_buf) : out.data_ptr();
                if (cublasLtMatmul(slot.lt, desc, &alpha, weight.data_ptr(), layA, x8_buf, layB, &beta, d_ptr, layD, d_ptr, layD,
                                   &res.algo, blas_ws, kNfpBlasWsBytes, st) == CUBLAS_STATUS_SUCCESS) {
                    direct_outer_vec_ok = true;
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (layD) cublasLtMatrixLayoutDestroy(layD);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (desc) cublasLtMatmulDescDestroy(desc);
    }
    #endif
    if (direct_outer_vec_ok) {
        if (a.bias_ptr) {
            NfpEpilogueParams ep{};
            ep.c32 = c32_buf; ep.scale_a = nullptr; ep.scale_b = nullptr;
            ep.bias = a.bias_ptr; ep.out = out.data_ptr();
            ep.m = m; ep.n_total = n; ep.n_offset = 0; ep.n_strip = n;
            ep.out_is_bf16 = a.is_bf16; ep.bias_dtype = a.bias_dt;
            const dim3 egrid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(n, 256)));
            nfp_bias_cast_epilogue<<<egrid, 256, 0, st>>>(ep);
            nfp_launched("nfp_bias_cast_epilogue");
        }
        return true;
    }

    {
        cublasLtMatmulDesc_t desc = nullptr;
        cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
        cublasLtMatmulPreference_t pref = nullptr;
        bool ok = (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
        const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        if (ok) {
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatrixLayoutCreate(&layA, CUDA_R_8F_E4M3, k, n, k) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatrixLayoutCreate(&layB, CUDA_R_8F_E4M3, k, m, k) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatrixLayoutCreate(&layD, CUDA_R_32F, n, m, n) == CUBLAS_STATUS_SUCCESS);
            ok = ok && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
            const size_t ws_lim = kNfpBlasWsBytes;
            ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == CUBLAS_STATUS_SUCCESS);
        }
        bool ran = false;
        if (ok) {
            cublasLtMatmulHeuristicResult_t res{};
            int returned = 0;
            if (cublasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD, layD, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                if (cublasLtMatmul(slot.lt, desc, &alpha, weight.data_ptr(), layA, x8_buf, layB, &beta, c32_buf, layD, c32_buf, layD,
                                   &res.algo, blas_ws, kNfpBlasWsBytes, st) == CUBLAS_STATUS_SUCCESS) {
                    ran = true;
                }
            }
        }
        if (pref) cublasLtMatmulPreferenceDestroy(pref);
        if (layD) cublasLtMatrixLayoutDestroy(layD);
        if (layB) cublasLtMatrixLayoutDestroy(layB);
        if (layA) cublasLtMatrixLayoutDestroy(layA);
        if (desc) cublasLtMatmulDescDestroy(desc);
        if (!ran) return false;

        NfpEpilogueParams ep{};
        ep.c32 = c32_buf; ep.scale_a = sa_buf; ep.scale_b = weight_scale.data_ptr<float>();
        ep.bias = a.bias_ptr; ep.out = out.data_ptr();
        ep.m = m; ep.n_total = n; ep.n_offset = 0; ep.n_strip = n;
        ep.out_is_bf16 = a.is_bf16; ep.bias_dtype = a.bias_dt;
        const dim3 egrid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(n, 256)));
        nfp_bias_cast_epilogue<<<egrid, 256, 0, st>>>(ep);
        nfp_launched("nfp_bias_cast_epilogue");
        return true;
    }
#endif
}

// ============================================================================
// Native Hardware FP4 Tensor Core GEMM (Blackwell sm_100/sm_120/sm_121a cublasLt)
// ============================================================================

bool nfp_hw_fp4_gemm_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& input_global_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt_i64,
    at::Tensor& out,
    at::Tensor& work)
{
    const int fmt = static_cast<int>(fmt_i64);
    const NfpLinearArgs a = nfp_validate_linear_args(
        x, weight, weight_scale, weight_global_scale, bias, fmt, out, work, true, 0, "nfp_hw_fp4_gemm_into");
    if (fmt != kNfpFmtNvfp4 && fmt != kNfpFmtMxfp4) return false;

    if (fmt == kNfpFmtNvfp4 && input_global_scale.has_value()) {
        nfp_check_dense(*input_global_scale, "input_global_scale", a.device, 4);
        TORCH_CHECK(input_global_scale->scalar_type() == at::kFloat &&
                    input_global_scale->numel() == 1 && input_global_scale->dim() <= 1,
                    "nfp_hw_fp4_gemm_into: input_global_scale must be float32 [1]");
        nfp_check_no_overlap(out, "out", *input_global_scale, "input_global_scale", "nfp_hw_fp4_gemm_into");
        nfp_check_no_overlap(work, "work", *input_global_scale, "input_global_scale", "nfp_hw_fp4_gemm_into");
    }

#if PQX_HIP || !defined(CUDA_VERSION) || CUDA_VERSION < 12080
    return false;
#else
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(a.device));
    const cudaStream_t st = nfp_stream(a.device);
    // Check capture BEFORE any capability probe or BLAS init.
    const bool capturing = nfp_is_capturing(st, "nfp_hw_fp4_gemm_into");
    if (capturing) {
        // NVFP4 needs D2H host alpha; unprepared handles cannot be created under capture.
        if (fmt == kNfpFmtNvfp4 || !nfp_blas_is_prepared(a.device)) return false;
    }

    const NativeFpCaps caps = nfp_device_capabilities(a.device);
    if (fmt == kNfpFmtNvfp4 && !caps.has_hw_fp4) return false;
    if (fmt == kNfpFmtMxfp4 && !caps.has_hw_mxfp4) return false;

    const int64_t m = a.m;
    const int64_t n = a.ws.n;
    const int64_t k = a.ws.k;
    if ((k % 32) != 0 || (n % 16) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(weight.data_ptr()) & 15u) != 0u) return false;

    const float* in_gs_ptr = (fmt == kNfpFmtNvfp4 && input_global_scale.has_value())
        ? input_global_scale->data_ptr<float>() : nullptr;

    const int64_t gsize = (fmt == kNfpFmtNvfp4) ? 16 : 32;
    const int64_t k_blk = k / gsize;
    int64_t m_tiles = 0, n_tiles = 0, k_tiles = 0;
    if (!nfp_checked_cdiv64(m, 128, m_tiles) || !nfp_checked_cdiv64(n, 128, n_tiles) ||
        !nfp_checked_cdiv64(k_blk, 4, k_tiles)) return false;
    const int64_t k_sf_pad = k_tiles * 4;
    const int64_t m_pad = m_tiles * 128;
    const int64_t n_pad = n_tiles * 128;

    size_t x4_bytes = 0u, sfa_bytes = 0u, sfb_bytes = 0u, c32_bytes = 0u, need = 0u, tmp = 0u;
    if (!nfp_checked_mul(static_cast<size_t>(m), static_cast<size_t>(k / 2), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, x4_bytes)) return false;
    if (!nfp_checked_mul(static_cast<size_t>(m_pad), static_cast<size_t>(k_sf_pad), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, sfa_bytes)) return false;
    if (!nfp_checked_mul(static_cast<size_t>(n_pad), static_cast<size_t>(k_sf_pad), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, sfb_bytes)) return false;
    if (!nfp_checked_mul(static_cast<size_t>(m), static_cast<size_t>(n), tmp) ||
        !nfp_checked_mul(tmp, sizeof(float), tmp) ||
        !nfp_checked_align_up(tmp, kNfpWsAlign, c32_bytes)) return false;
    if (!nfp_checked_add(x4_bytes, sfa_bytes, need) ||
        !nfp_checked_add(need, sfb_bytes, need) ||
        !nfp_checked_add(need, c32_bytes, need) ||
        !nfp_checked_add(need, kNfpWsAlign, need) ||
        !nfp_checked_add(need, kNfpBlasWsBytes, need)) return false;
    if (static_cast<size_t>(work.nbytes()) < need) return false;

    if (!capturing) nfp_prepare_blas_device(a.device);

    float alpha = 1.0f;
    const float beta = 0.0f;
    if (fmt == kNfpFmtNvfp4) {
        float w_gs = 1.0f, in_gs = 1.0f;
        NFP_CUDA(cudaMemcpyAsync(&w_gs, a.ws.gs_ptr, sizeof(float), cudaMemcpyDeviceToHost, st));
        if (in_gs_ptr) NFP_CUDA(cudaMemcpyAsync(&in_gs, in_gs_ptr, sizeof(float), cudaMemcpyDeviceToHost, st));
        NFP_CUDA(cudaStreamSynchronize(st));
        if (!(w_gs > 0.0f) || !std::isfinite(w_gs) || !(in_gs > 0.0f) || !std::isfinite(in_gs)) return false;
        alpha = 1.0f / (w_gs * in_gs);
    }

    uint8_t* wbase = static_cast<uint8_t*>(work.data_ptr());
    void* x4_buf = wbase;
    uint8_t* sfa_buf = wbase + x4_bytes;
    uint8_t* sfb_buf = sfa_buf + sfa_bytes;
    float* c32_buf = reinterpret_cast<float*>(sfb_buf + sfb_bytes);
    void* blas_ws = sfb_buf + sfb_bytes + c32_bytes + kNfpWsAlign;

    NFP_CUDA(cudaMemsetAsync(sfa_buf, 0, sfa_bytes, st));

    NfpActQuantParams qp{};
    qp.x = x.data_ptr();
    qp.q_out = x4_buf;
    qp.scale_out = sfa_buf;
    qp.global_scale = in_gs_ptr;
    qp.m = m; qp.k = k; qp.k_sf_padded = k_sf_pad; qp.x_is_bf16 = a.is_bf16;
    if (fmt == kNfpFmtNvfp4) {
        const dim3 qg(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(k_blk, 256)));
        nfp_quant_act_nvfp4<<<qg, 256, 0, st>>>(qp);
        nfp_launched("nfp_quant_act_nvfp4");
    } else {
        const dim3 qg(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(k_blk, 256)));
        nfp_quant_act_mxfp4<<<qg, 256, 0, st>>>(qp);
        nfp_launched("nfp_quant_act_mxfp4");
    }

    NfpSwizzleParams sp{};
    sp.src = static_cast<const uint8_t*>(weight_scale.data_ptr());
    sp.dst = sfb_buf;
    sp.rows = n; sp.k_blk = k_blk; sp.k_blk_padded = k_sf_pad;
    const dim3 sg(static_cast<unsigned>(n_pad), static_cast<unsigned>(nfp_cdiv64(k_sf_pad, 64)));
    nfp_swizzle_sf_u8<<<sg, 64, 0, st>>>(sp);
    nfp_launched("nfp_swizzle_sf_u8");

    NfpBlasSlot& slot = nfp_blas_slot(a.device);
    std::lock_guard<std::mutex> lk(slot.mu);
    cublasLtMatmulDesc_t desc = nullptr;
    cublasLtMatrixLayout_t layA = nullptr, layB = nullptr, layD = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;
    const cudaDataType_t out_dt = a.bias_ptr ? CUDA_R_32F : (a.is_bf16 ? CUDA_R_16BF : CUDA_R_16F);
    const cublasLtMatmulMatrixScale_t smode =
        (fmt == kNfpFmtNvfp4) ? CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 : CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;

    bool ok = (cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F) == CUBLAS_STATUS_SUCCESS);
    const cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    if (ok) {
        const void* a_sf = sfb_buf;
        const void* b_sf = sfa_buf;
        ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sf, sizeof(a_sf)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sf, sizeof(b_sf)) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatrixLayoutCreate(&layA, CUDA_R_4F_E2M1, k, n, k) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatrixLayoutCreate(&layB, CUDA_R_4F_E2M1, k, m, k) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatrixLayoutCreate(&layD, out_dt, n, m, n) == CUBLAS_STATUS_SUCCESS);
        ok = ok && (cublasLtMatmulPreferenceCreate(&pref) == CUBLAS_STATUS_SUCCESS);
        const size_t ws_lim = kNfpBlasWsBytes;
        ok = ok && (cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_lim, sizeof(ws_lim)) == CUBLAS_STATUS_SUCCESS);
    }
    bool ran = false;
    bool used_c32 = (a.bias_ptr != nullptr);
    if (ok) {
        cublasLtMatmulHeuristicResult_t res{};
        int returned = 0;
        if (cublasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD, layD, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
            void* d_ptr = used_c32 ? static_cast<void*>(c32_buf) : out.data_ptr();
            if (cublasLtMatmul(slot.lt, desc, &alpha, weight.data_ptr(), layA, x4_buf, layB, &beta, d_ptr, layD, d_ptr, layD,
                               &res.algo, blas_ws, kNfpBlasWsBytes, st) == CUBLAS_STATUS_SUCCESS) {
                ran = true;
            }
        } else if (!used_c32) {
            cublasLtMatrixLayout_t layD32 = nullptr;
            if (cublasLtMatrixLayoutCreate(&layD32, CUDA_R_32F, n, m, n) == CUBLAS_STATUS_SUCCESS) {
                returned = 0;
                if (cublasLtMatmulAlgoGetHeuristic(slot.lt, desc, layA, layB, layD32, layD32, pref, 1, &res, &returned) == CUBLAS_STATUS_SUCCESS && returned > 0) {
                    if (cublasLtMatmul(slot.lt, desc, &alpha, weight.data_ptr(), layA, x4_buf, layB, &beta, c32_buf, layD32, c32_buf, layD32,
                                       &res.algo, blas_ws, kNfpBlasWsBytes, st) == CUBLAS_STATUS_SUCCESS) {
                        ran = true;
                        used_c32 = true;
                    }
                }
                cublasLtMatrixLayoutDestroy(layD32);
            }
        }
    }
    if (pref) cublasLtMatmulPreferenceDestroy(pref);
    if (layD) cublasLtMatrixLayoutDestroy(layD);
    if (layB) cublasLtMatrixLayoutDestroy(layB);
    if (layA) cublasLtMatrixLayoutDestroy(layA);
    if (desc) cublasLtMatmulDescDestroy(desc);
    if (!ran) return false;

    if (used_c32) {
        NfpEpilogueParams ep{};
        ep.c32 = c32_buf; ep.scale_a = nullptr; ep.scale_b = nullptr;
        ep.bias = a.bias_ptr; ep.out = out.data_ptr();
        ep.m = m; ep.n_total = n; ep.n_offset = 0; ep.n_strip = n;
        ep.out_is_bf16 = a.is_bf16; ep.bias_dtype = a.bias_dt;
        const dim3 egrid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(n, 256)));
        nfp_bias_cast_epilogue<<<egrid, 256, 0, st>>>(ep);
        nfp_launched("nfp_bias_cast_epilogue");
    }
    return true;
#endif
}

// ============================================================================
// NativeFpMoeDevicePlan (Homogeneous + Heterogeneous Per-Expert Mixed Codecs)
// ============================================================================

NativeFpMoeDevicePlan::NativeFpMoeDevicePlan(
    const std::vector<at::Tensor>& gate_up_weights,
    const std::vector<std::optional<at::Tensor>>& gate_up_scales,
    const std::vector<std::optional<at::Tensor>>& gate_up_global_scales,
    const std::vector<at::Tensor>& down_weights,
    const std::vector<std::optional<at::Tensor>>& down_scales,
    const std::vector<std::optional<at::Tensor>>& down_global_scales,
    const std::vector<int64_t>& expert_formats,
    const std::optional<at::Tensor>& g2l,
    int64_t h,
    int64_t i_dim,
    int64_t act_kind,
    double limit)
    : h_(h), i_dim_(i_dim), act_kind_(act_kind), limit_(static_cast<float>(limit))
{
    TORCH_CHECK(!gate_up_weights.empty(), "NativeFpMoeDevicePlan: empty expert list");
    const size_t E = gate_up_weights.size();
    TORCH_CHECK(E <= static_cast<size_t>(kNfpI32Max / 4), "NativeFpMoeDevicePlan: expert count exceeds limit");
    TORCH_CHECK(gate_up_scales.size() == E && gate_up_global_scales.size() == E &&
                down_weights.size() == E && down_scales.size() == E && down_global_scales.size() == E &&
                expert_formats.size() == E,
                "NativeFpMoeDevicePlan: all per-expert lists must have equal length E");
    TORCH_CHECK(h_ > 0 && h_ <= kNfpI32Max && i_dim_ > 0 && i_dim_ <= (kNfpI32Max / 2),
                "NativeFpMoeDevicePlan: H and I must be positive and within int32 limits");
    TORCH_CHECK(act_kind_ >= kNfpActSilu && act_kind_ <= kNfpActSwigluOai, "NativeFpMoeDevicePlan: invalid act_kind");
    TORCH_CHECK(std::isfinite(limit) && limit >= 0.0, "NativeFpMoeDevicePlan: limit must be finite and >= 0");
    TORCH_CHECK(gate_up_weights[0].defined() && gate_up_weights[0].is_cuda(), "NativeFpMoeDevicePlan: weights must be on GPU");

    device_ = gate_up_weights[0].device().index();
    e_local_ = static_cast<int64_t>(E);
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));

    if (g2l.has_value()) {
        nfp_check_dense(*g2l, "g2l", device_, 4);
        TORCH_CHECK(g2l->dim() == 1 && g2l->scalar_type() == at::kInt &&
                    g2l->size(0) > 0 && g2l->size(0) <= kNfpI32Max,
                    "NativeFpMoeDevicePlan: g2l must be 1D int32 [E_global]");
        g2l_ = *g2l;
        e_global_ = g2l->size(0);
    } else {
        e_global_ = e_local_;
    }

    const int64_t expect_gu_out = (act_kind_ == kNfpActRelu2) ? i_dim_ : (2 * i_dim_);
    std::vector<NativeFpExpertEntry> host_table(2 * E);

    for (size_t e = 0; e < E; ++e) {
        const int fmt = static_cast<int>(expert_formats[e]);
        const NfpWeightSpec gu_sp = nfp_validate_weight(gate_up_weights[e], gate_up_scales[e], gate_up_global_scales[e], fmt, device_, "NativeFpMoe.gate_up");
        const NfpWeightSpec dn_sp = nfp_validate_weight(down_weights[e], down_scales[e], down_global_scales[e], fmt, device_, "NativeFpMoe.down");
        TORCH_CHECK(gu_sp.n == expect_gu_out && gu_sp.k == h_, "NativeFpMoe: gate_up shape mismatch for expert ", e);
        TORCH_CHECK(dn_sp.n == h_ && dn_sp.k == i_dim_, "NativeFpMoe: down shape mismatch for expert ", e);

        NativeFpExpertEntry eg{};
        eg.weight = gate_up_weights[e].data_ptr();
        eg.scale = gate_up_scales[e].has_value() ? gate_up_scales[e]->data_ptr() : nullptr;
        eg.global_scale = gu_sp.gs_ptr;
        eg.scale_k_stride = gu_sp.scale_k_stride;
        eg.fmt = fmt;
        eg.out_dim = static_cast<int32_t>(gu_sp.n);
        eg.in_dim = static_cast<int32_t>(gu_sp.k);
        host_table[2 * e + 0] = eg;

        NativeFpExpertEntry ed{};
        ed.weight = down_weights[e].data_ptr();
        ed.scale = down_scales[e].has_value() ? down_scales[e]->data_ptr() : nullptr;
        ed.global_scale = dn_sp.gs_ptr;
        ed.scale_k_stride = dn_sp.scale_k_stride;
        ed.fmt = fmt;
        ed.out_dim = static_cast<int32_t>(dn_sp.n);
        ed.in_dim = static_cast<int32_t>(dn_sp.k);
        host_table[2 * e + 1] = ed;
    }

    gu_w_ = gate_up_weights; gu_s_ = gate_up_scales; gu_gs_ = gate_up_global_scales;
    dn_w_ = down_weights;    dn_s_ = down_scales;    dn_gs_ = down_global_scales;
    fmts_ = expert_formats;

    // Allocate exact 128 * E bytes resident device table (zero padding for 0 B reconciliation).
    const int64_t table_bytes = static_cast<int64_t>(host_table.size() * sizeof(NativeFpExpertEntry));
    table_ = at::empty({table_bytes}, at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device_));
    NFP_CUDA(cudaMemcpy(table_.data_ptr(), host_table.data(), static_cast<size_t>(table_bytes), cudaMemcpyHostToDevice));
    nfp_prepare_blas_device(device_);
}

int64_t NativeFpMoeDevicePlan::workspace_bytes(int64_t rows, int64_t topk, int64_t elem_bytes) const
{
    NfpMoeLayout L{};
    const bool ok = nfp_compute_moe_layout(rows, h_, i_dim_, e_local_, topk, static_cast<int>(elem_bytes), L);
    TORCH_CHECK(ok && L.total_bytes <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                "NativeFpMoeDevicePlan.workspace_bytes: invalid or overflowing args (rows=",
                rows, ", topk=", topk, ", elem_bytes=", elem_bytes, ")");
    return static_cast<int64_t>(L.total_bytes);
}

std::vector<at::Tensor> NativeFpMoeDevicePlan::resident_tensors() const
{
    std::vector<at::Tensor> r;
    r.push_back(table_);
    if (g2l_.has_value()) r.push_back(*g2l_);
    return r;
}

std::unordered_map<std::string, int64_t> NativeFpMoeDevicePlan::info() const
{
    return {
        {"abi_version", kNfpAbiVersion},
        {"device", device_},
        {"e_local", e_local_},
        {"e_global", e_global_},
        {"h", h_},
        {"i_dim", i_dim_},
        {"act_kind", act_kind_},
        {"table_bytes", table_.nbytes()},
    };
}

void NativeFpMoeDevicePlan::run_into(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    at::Tensor& out,
    at::Tensor& work,
    int64_t mode,
    bool accumulate) const
{
    TORCH_CHECK(mode == 0 || mode == 1 || mode == 2, "NativeFpMoe.run_into: invalid mode ", mode);
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    nfp_check_dense(x, "x", device_, 16);
    nfp_check_dense(topk_ids, "topk_ids", device_, 4);
    nfp_check_dense(topk_weights, "topk_weights", device_, 4);
    nfp_check_dense(out, "out", device_, 16);
    nfp_check_dense(work, "work", device_, 256);

    TORCH_CHECK(x.dim() == 2 && x.size(1) == h_, "NativeFpMoe.run_into: x must be [M, H]");
    TORCH_CHECK(x.scalar_type() == at::kHalf || x.scalar_type() == at::kBFloat16, "NativeFpMoe: x must be fp16 or bf16");
    const int64_t m = x.size(0);
    if (m == 0) return;
    TORCH_CHECK(topk_ids.dim() == 2 && topk_ids.size(0) == m && topk_ids.size(1) >= 1, "NativeFpMoe: topk_ids must be [M, topk]");
    TORCH_CHECK(topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong, "NativeFpMoe: topk_ids must be int32 or int64");
    const int64_t topk = topk_ids.size(1);
    TORCH_CHECK(topk_weights.dim() == 2 && topk_weights.size(0) == m && topk_weights.size(1) == topk, "NativeFpMoe: topk_weights shape mismatch");
    TORCH_CHECK(out.dim() == 2 && out.size(0) == m && out.size(1) == h_ && out.scalar_type() == x.scalar_type(), "NativeFpMoe: out mismatch");

    // Non-overlap checks on output and workspace
    nfp_check_no_overlap(out, "out", x, "x", "NativeFpMoe.run_into");
    nfp_check_no_overlap(out, "out", topk_ids, "topk_ids", "NativeFpMoe.run_into");
    nfp_check_no_overlap(out, "out", topk_weights, "topk_weights", "NativeFpMoe.run_into");
    nfp_check_no_overlap(out, "out", table_, "table", "NativeFpMoe.run_into");
    if (g2l_.has_value()) nfp_check_no_overlap(out, "out", *g2l_, "g2l", "NativeFpMoe.run_into");
    nfp_check_no_overlap(work, "work", x, "x", "NativeFpMoe.run_into");
    nfp_check_no_overlap(work, "work", topk_ids, "topk_ids", "NativeFpMoe.run_into");
    nfp_check_no_overlap(work, "work", topk_weights, "topk_weights", "NativeFpMoe.run_into");
    nfp_check_no_overlap(work, "work", out, "out", "NativeFpMoe.run_into");
    nfp_check_no_overlap(work, "work", table_, "table", "NativeFpMoe.run_into");
    if (g2l_.has_value()) nfp_check_no_overlap(work, "work", *g2l_, "g2l", "NativeFpMoe.run_into");

    NfpMoeLayout L{};
    TORCH_CHECK(nfp_compute_moe_layout(m, h_, i_dim_, e_local_, topk, 2, L),
                "NativeFpMoe.run_into: MoE dimensions exceed int32 routing/workspace limits");
    TORCH_CHECK(static_cast<size_t>(work.nbytes()) >= L.total_bytes,
                "NativeFpMoe.run_into: workspace too small (", work.nbytes(), " < ", L.total_bytes, ")");

    const int is_bf16 = (x.scalar_type() == at::kBFloat16) ? 1 : 0;
    const int ids_i64 = (topk_ids.scalar_type() == at::kLong) ? 1 : 0;
    const int w_dt = nfp_dtype_code(topk_weights.scalar_type(), "NativeFpMoe.topk_weights");
    const cudaStream_t st = nfp_stream(device_);

    // Capture-safe dispatch: prefill performs D2H routing sync, so reject explicit prefill under capture
    // and keep mode=0 (auto) on capture-safe decode GEMV.
    const bool capturing = nfp_is_capturing(st, "NativeFpMoe.run_into");
    if (capturing) {
        TORCH_CHECK(mode != 2,
                    "NativeFpMoe.run_into: prefill mode (mode=2) is not supported under CUDA/HIP graph capture");
    }

    const int64_t slots64 = m * topk;
    const bool use_prefill = (!capturing) &&
        ((mode == 2) || (mode == 0 && m > kNfpGemvMaxM && slots64 > (4 * e_local_)));

    if (!use_prefill) {
        TORCH_CHECK(slots64 <= 65535, "NativeFpMoe decode: M*topk > 65535; use prefill mode");
        uint8_t* wbase = static_cast<uint8_t*>(work.data_ptr());
        float* inter_buf = reinterpret_cast<float*>(wbase);
        float* down_buf  = reinterpret_cast<float*>(wbase + L.dec_inter_bytes);

        NfpMoeParams mp{};
        mp.entries = reinterpret_cast<const NativeFpExpertEntry*>(table_.data_ptr());
        mp.g2l = g2l_.has_value() ? g2l_->data_ptr<int32_t>() : nullptr;
        mp.x = x.data_ptr();
        mp.ids = topk_ids.data_ptr();
        mp.weights = topk_weights.data_ptr();
        mp.inter = inter_buf;
        mp.down_out = down_buf;
        mp.out = out.data_ptr();
        mp.m = m; mp.h = h_; mp.i_dim = i_dim_;
        mp.e_local = e_local_; mp.e_global = e_global_;
        mp.topk = static_cast<int>(topk);
        mp.x_is_bf16 = is_bf16;
        mp.ids_is_i64 = ids_i64;
        mp.w_dtype = w_dt;
        mp.act_kind = static_cast<int>(act_kind_);
        mp.accumulate = accumulate ? 1 : 0;
        mp.limit = limit_;

        const dim3 gu_grid(static_cast<unsigned>(nfp_cdiv64(i_dim_, 4)), static_cast<unsigned>(slots64));
        nfp_moe_decode_gu<<<gu_grid, 128, 0, st>>>(mp);
        nfp_launched("nfp_moe_decode_gu");

        const dim3 dn_grid(static_cast<unsigned>(nfp_cdiv64(h_, 4)), static_cast<unsigned>(slots64));
        nfp_moe_decode_down<<<dn_grid, 128, 0, st>>>(mp);
        nfp_launched("nfp_moe_decode_down");

        const dim3 sc_grid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(h_, 256)));
        nfp_moe_scatter_reduce<<<sc_grid, 256, 0, st>>>(mp);
        nfp_launched("nfp_moe_scatter_reduce");
        return;
    }

    // Prefill token-grouped expert BLAS path using exact shared NfpMoeLayout offsets (zero overlap).
    uint8_t* wbase = static_cast<uint8_t*>(work.data_ptr());
    int32_t* counts_dev  = reinterpret_cast<int32_t*>(wbase);
    int32_t* offsets_dev = counts_dev + e_local_;
    int32_t* sorted_slots_dev = offsets_dev + (e_local_ + 1);
    uint8_t* p_cur = wbase + L.pf_route_bytes;
    void*  x_sorted_buf  = p_cur; p_cur += L.pf_x_sorted_bytes;
    float* gu_out_buf    = reinterpret_cast<float*>(p_cur); p_cur += L.pf_gu_out_bytes;
    void*  act_out_buf   = p_cur; p_cur += L.pf_act_out_bytes;
    float* dn_sorted_buf = reinterpret_cast<float*>(p_cur); p_cur += L.pf_dn_sorted_bytes;
    float* dn_slots_buf  = reinterpret_cast<float*>(p_cur); p_cur += L.pf_dn_slots_bytes;
    void*  w_strip_buf   = p_cur; p_cur += L.pf_w_strip_bytes;
    void*  blas_ws       = p_cur;

    NfpMoeRouteParams rp{};
    rp.g2l = g2l_.has_value() ? g2l_->data_ptr<int32_t>() : nullptr;
    rp.ids = topk_ids.data_ptr();
    rp.x = x.data_ptr();
    rp.x_sorted = x_sorted_buf;
    rp.down_sorted = dn_sorted_buf;
    rp.down_slots = dn_slots_buf;
    rp.counts = counts_dev;
    rp.offsets = offsets_dev;
    rp.sorted_slots = sorted_slots_dev;
    rp.m = m; rp.h = h_; rp.e_local = e_local_; rp.e_global = e_global_;
    rp.topk = static_cast<int>(topk); rp.ids_is_i64 = ids_i64;

    nfp_moe_route_count<<<static_cast<unsigned>(nfp_cdiv64(e_local_, 4)), 128, 0, st>>>(rp);
    nfp_launched("nfp_moe_route_count");
    nfp_moe_route_scatter<<<static_cast<unsigned>(e_local_), 1, 0, st>>>(rp);
    nfp_launched("nfp_moe_route_scatter");

    std::vector<int32_t> h_meta(static_cast<size_t>(2 * e_local_ + 1));
    NFP_CUDA(cudaMemcpyAsync(h_meta.data(), counts_dev, h_meta.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, st));
    NFP_CUDA(cudaStreamSynchronize(st));

    const int32_t* h_counts = h_meta.data();
    const int32_t* h_offsets = h_meta.data() + e_local_;
    const int64_t n_active = static_cast<int64_t>(h_offsets[e_local_]);
    if (n_active == 0) {
        if (!accumulate) NFP_CUDA(cudaMemsetAsync(out.data_ptr(), 0, out.nbytes(), st));
        return;
    }

    // Gather x -> x_sorted[0..n_active) (16-bit elements)
    {
        NfpMoeGatherParams gp{};
        gp.sorted_slots = sorted_slots_dev; gp.src = x.data_ptr(); gp.dst = x_sorted_buf;
        gp.n_active = n_active; gp.h = h_; gp.topk = static_cast<int>(topk);
        gp.is_unsort = 0; gp.elem_bytes = 2;
        const dim3 gg(static_cast<unsigned>(n_active), static_cast<unsigned>(nfp_cdiv64(h_, 256)));
        nfp_moe_gather_rows<<<gg, 256, 0, st>>>(gp);
        nfp_launched("nfp_moe_gather_rows");
    }

    const int x_dt = is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp16;
    const int64_t gu_out_dim = (act_kind_ == kNfpActRelu2) ? i_dim_ : (2 * i_dim_);

    // Per-expert Gate+Up GEMM -> FP32 gu_out_buf (supports mixed bf16/fp16 passthrough via strip cast)
    for (int64_t e = 0; e < e_local_; ++e) {
        const int64_t cnt = static_cast<int64_t>(h_counts[e]);
        if (cnt <= 0) continue;
        const int64_t off = static_cast<int64_t>(h_offsets[e]);
        const int fmt = static_cast<int>(fmts_[static_cast<size_t>(e)]);
        const void* xe = static_cast<const uint16_t*>(x_sorted_buf) + off * h_;
        float* gue = gu_out_buf + off * gu_out_dim;

        if (fmt == kNfpFmtBf16 || fmt == kNfpFmtFp16) {
            const int w_bf16 = (fmt == kNfpFmtBf16) ? 1 : 0;
            if (w_bf16 == is_bf16) {
                nfp_blas_gemm_tn(device_, st, blas_ws, kNfpBlasWsBytes, cnt, gu_out_dim, h_,
                                 xe, gu_w_[e].data_ptr(), gue, x_dt, 1, gu_out_dim);
            } else {
                const int64_t ns = nfp_max_n_strip(gu_out_dim, h_, 2);
                for (int64_t n0 = 0; n0 < gu_out_dim; n0 += ns) {
                    const int64_t nr = nfp_imin64(ns, gu_out_dim - n0);
                    nfp_launch_cast_h16_strip(gu_w_[e].data_ptr(), w_strip_buf, gu_out_dim, h_, n0, nr, w_bf16, x_dt, st);
                    nfp_blas_gemm_tn(device_, st, blas_ws, kNfpBlasWsBytes, cnt, nr, h_,
                                     xe, w_strip_buf, gue + n0, x_dt, 1, gu_out_dim);
                }
            }
        } else {
            const int64_t sc_k = (fmt == kNfpFmtNvfp4) ? (h_ / 16) : (fmt == kNfpFmtFp8Block) ? nfp_cdiv64(h_, 128) : (fmt == kNfpFmtFp8Channel) ? 1 : (h_ / 32);
            const float* gs = gu_gs_[e].has_value() ? gu_gs_[e]->data_ptr<float>() : nullptr;
            const int64_t ns = nfp_max_n_strip(gu_out_dim, h_, 2);
            for (int64_t n0 = 0; n0 < gu_out_dim; n0 += ns) {
                const int64_t nr = nfp_imin64(ns, gu_out_dim - n0);
                nfp_launch_dequant_strip(gu_w_[e].data_ptr(), gu_s_[e]->data_ptr(), gs, w_strip_buf,
                                         gu_out_dim, h_, n0, nr, sc_k, fmt, x_dt, st);
                nfp_blas_gemm_tn(device_, st, blas_ws, kNfpBlasWsBytes, cnt, nr, h_,
                                 xe, w_strip_buf, gue + n0, x_dt, 1, gu_out_dim);
            }
        }
    }

    // Fused activation on FP32 gu_out_buf -> act_out_buf (BF16 for bf16 x, FP32 for fp16 x to prevent FP16 underflow/overflow)
    const int dn_in_dt = is_bf16 ? kNfpDtypeBf16 : kNfpDtypeFp32;
    const int dn_elem_bytes = is_bf16 ? 2 : 4;
    {
        NfpMoeActParams ap{};
        ap.gu_out = gu_out_buf; ap.act_out = act_out_buf;
        ap.n_rows = n_active; ap.i_dim = i_dim_;
        ap.act_dtype = dn_in_dt; ap.act_kind = static_cast<int>(act_kind_); ap.limit = limit_;
        const dim3 ag(static_cast<unsigned>(n_active), static_cast<unsigned>(nfp_cdiv64(i_dim_, 256)));
        nfp_moe_act_mul<<<ag, 256, 0, st>>>(ap);
        nfp_launched("nfp_moe_act_mul");
    }

    // Per-expert Down GEMM: act_out_buf -> FP32 dn_sorted_buf [n_active, H]
    for (int64_t e = 0; e < e_local_; ++e) {
        const int64_t cnt = static_cast<int64_t>(h_counts[e]);
        if (cnt <= 0) continue;
        const int64_t off = static_cast<int64_t>(h_offsets[e]);
        const int fmt = static_cast<int>(fmts_[static_cast<size_t>(e)]);
        const void* ae = static_cast<const uint8_t*>(act_out_buf) + static_cast<size_t>(off * i_dim_) * static_cast<size_t>(dn_elem_bytes);
        float* dne = dn_sorted_buf + off * h_;

        if (fmt == kNfpFmtBf16 || fmt == kNfpFmtFp16) {
            const int w_bf16 = (fmt == kNfpFmtBf16) ? 1 : 0;
            if (dn_in_dt == kNfpDtypeBf16 && w_bf16 == 1) {
                nfp_blas_gemm_tn(device_, st, blas_ws, kNfpBlasWsBytes, cnt, h_, i_dim_,
                                 ae, dn_w_[e].data_ptr(), dne, dn_in_dt, 1, h_);
            } else {
                const int64_t ns = nfp_max_n_strip(h_, i_dim_, dn_elem_bytes);
                for (int64_t n0 = 0; n0 < h_; n0 += ns) {
                    const int64_t nr = nfp_imin64(ns, h_ - n0);
                    nfp_launch_cast_h16_strip(dn_w_[e].data_ptr(), w_strip_buf, h_, i_dim_, n0, nr, w_bf16, dn_in_dt, st);
                    nfp_blas_gemm_tn(device_, st, blas_ws, kNfpBlasWsBytes, cnt, nr, i_dim_,
                                     ae, w_strip_buf, dne + n0, dn_in_dt, 1, h_);
                }
            }
        } else {
            const int64_t sc_k = (fmt == kNfpFmtNvfp4) ? (i_dim_ / 16) : (fmt == kNfpFmtFp8Block) ? nfp_cdiv64(i_dim_, 128) : (fmt == kNfpFmtFp8Channel) ? 1 : (i_dim_ / 32);
            const float* gs = dn_gs_[e].has_value() ? dn_gs_[e]->data_ptr<float>() : nullptr;
            const int64_t ns = nfp_max_n_strip(h_, i_dim_, dn_elem_bytes);
            for (int64_t n0 = 0; n0 < h_; n0 += ns) {
                const int64_t nr = nfp_imin64(ns, h_ - n0);
                nfp_launch_dequant_strip(dn_w_[e].data_ptr(), dn_s_[e]->data_ptr(), gs, w_strip_buf,
                                         h_, i_dim_, n0, nr, sc_k, fmt, dn_in_dt, st);
                nfp_blas_gemm_tn(device_, st, blas_ws, kNfpBlasWsBytes, cnt, nr, i_dim_,
                                 ae, w_strip_buf, dne + n0, dn_in_dt, 1, h_);
            }
        }
    }

    // Unsort FP32 dn_sorted_buf[pos] -> FP32 dn_slots_buf[slot]
    {
        NfpMoeGatherParams gp{};
        gp.sorted_slots = sorted_slots_dev; gp.src = dn_sorted_buf; gp.dst = dn_slots_buf;
        gp.n_active = n_active; gp.h = h_; gp.topk = static_cast<int>(topk);
        gp.is_unsort = 1; gp.elem_bytes = 4;
        const dim3 gg(static_cast<unsigned>(n_active), static_cast<unsigned>(nfp_cdiv64(h_, 256)));
        nfp_moe_gather_rows<<<gg, 256, 0, st>>>(gp);
        nfp_launched("nfp_moe_unsort_rows");
    }

    // Deterministic FP32 weighted scatter-reduce into out[M, H]
    NfpMoeParams mp{};
    mp.entries = reinterpret_cast<const NativeFpExpertEntry*>(table_.data_ptr());
    mp.g2l = g2l_.has_value() ? g2l_->data_ptr<int32_t>() : nullptr;
    mp.x = x.data_ptr();
    mp.ids = topk_ids.data_ptr();
    mp.weights = topk_weights.data_ptr();
    mp.inter = nullptr;
    mp.down_out = dn_slots_buf;
    mp.out = out.data_ptr();
    mp.m = m; mp.h = h_; mp.i_dim = i_dim_;
    mp.e_local = e_local_; mp.e_global = e_global_;
    mp.topk = static_cast<int>(topk);
    mp.x_is_bf16 = is_bf16;
    mp.ids_is_i64 = ids_i64;
    mp.w_dtype = w_dt;
    mp.act_kind = static_cast<int>(act_kind_);
    mp.accumulate = accumulate ? 1 : 0;
    mp.limit = limit_;
    const dim3 sc_grid(static_cast<unsigned>(m), static_cast<unsigned>(nfp_cdiv64(h_, 256)));
    nfp_moe_scatter_reduce<<<sc_grid, 256, 0, st>>>(mp);
    nfp_launched("nfp_moe_scatter_reduce");
}
