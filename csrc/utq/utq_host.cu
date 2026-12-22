// SPDX-License-Identifier: MIT
// Utq1LinearPlan: validation, workspace layout and launch policy of the UTQ serving kernels (pqx_ext._utq).
// Every call runs on the current stream of the plan device, allocates nothing and never synchronizes.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>
#include "utq/utq_plan.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <ATen/ops/empty.h>
#include <array>
#include <memory>
#include <mutex>
#include <numeric>
#include <tuple>
#include <unordered_map>
#include "utq/utq_mma.cuh"
#include "utq/utq_prefill.cuh"
#include "utq/utq_moe.cuh"
#if PQX_HIP
#include <hipblaslt/hipblaslt.h>
#endif

#define UTQ_CUDA(call)                                                                          \
    do {                                                                                         \
        const cudaError_t e_ = (call);                                                           \
        TORCH_CHECK(e_ == cudaSuccess, "pqx_ext._utq: ", #call, ": ", cudaGetErrorString(e_));  \
    } while (0)

static void utq_launched(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

using UtqKernel = void (*)(UtqLinearParams);

static cudaStream_t utq_stream(int device) { return at::cuda::getCurrentCUDAStream(device).stream(); }

// Dedicated per-device BLAS handle prepared once during Utq1LinearPlan construction (outside graph capture).
// Using a plan-prepared handle with caller-owned workspace from work avoids PyTorch's per-stream CublasHandlePool
// lazy allocations and stream-switch workspace resets, keeping run_into allocation-free and sync-free on every stream.
#if PQX_HIP
struct UtqHipBlasLtKey
{
    int n_strip, m_strip, k;
    bool operator==(const UtqHipBlasLtKey& o) const { return n_strip == o.n_strip && m_strip == o.m_strip && k == o.k; }
};

struct UtqHipBlasLtKeyHash
{
    size_t operator()(const UtqHipBlasLtKey& x) const
    {
        size_t h = static_cast<size_t>(x.n_strip);
        h = h * 1315423911u ^ static_cast<size_t>(x.m_strip);
        h = h * 1315423911u ^ static_cast<size_t>(x.k);
        return h;
    }
};

struct UtqHipBlasLtEntry
{
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a_layout = nullptr;
    hipblasLtMatrixLayout_t b_layout = nullptr;
    hipblasLtMatrixLayout_t c_layout = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool has_algo = false;
};
#endif

struct UtqBlasSlot
{
    std::mutex mu;
    bool prepared = false;
#if PQX_HIP
    cublasHandle_t h = nullptr;
    hipblasLtHandle_t lt = nullptr;
    hipblasLtMatmulPreference_t lt_pref = nullptr;
    std::unordered_map<UtqHipBlasLtKey, UtqHipBlasLtEntry, UtqHipBlasLtKeyHash> lt_cache;
#endif
};

static UtqBlasSlot& utq_blas_slot(int device)
{
    static std::mutex map_mu;
    static std::unordered_map<int, std::unique_ptr<UtqBlasSlot>> slots;
    std::lock_guard<std::mutex> lk(map_mu);
    auto& ptr = slots[device];
    if (!ptr) ptr = std::make_unique<UtqBlasSlot>();
    return *ptr;
}

#if PQX_HIP
static void utq_blas_set_workspace(cublasHandle_t h, void* ws, size_t bytes)
{
    TORCH_CUDABLAS_CHECK(hipblasSetWorkspace(h, ws, bytes));
}
// Plan-construction-time (outside graph capture) hipblasLt heuristic selector for large prefill shapes.
// On gfx1201, heur[0] can pick a suboptimal tile (e.g. MT64x64x64 at 108 TF vs heur[6] at 131 TF on down_proj).
// Times up to 10 heuristic candidates once per unique (n_strip, m_strip, k) per device using an RAII temporary buffer
// and publishes a candidate in slot.lt_cache only after warmup, timed execution and event completion succeed.
// run_into performs strictly read-only lookup and falls back to prepared hipBLAS with caller workspace on any miss.
static void utq_hipblaslt_tune_shape(int device, int n_strip, int m_strip, int k)
{
    if (n_strip < 1024 || k < 2048 || static_cast<int64_t>(n_strip) * m_strip * k < (1LL << 30)) return;
    UtqBlasSlot& slot = utq_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    if (slot.lt == nullptr) return;
    const UtqHipBlasLtKey key{n_strip, m_strip, k};
    if (slot.lt_cache.find(key) != slot.lt_cache.end()) return;

    UtqHipBlasLtEntry e{};
    if (hipblasLtMatmulDescCreate(&e.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return;
    hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
    const bool ok =
        hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&e.a_layout, HIP_R_16F, k, n_strip, k) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&e.b_layout, HIP_R_16F, k, m_strip, k) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&e.c_layout, HIP_R_32F, n_strip, m_strip, n_strip) == HIPBLAS_STATUS_SUCCESS;
    hipblasLtMatmulHeuristicResult_t heur[12]{};
    int returned = 0;
    if (ok &&
        hipblasLtMatmulAlgoGetHeuristic(slot.lt, e.desc, e.a_layout, e.b_layout, e.c_layout, e.c_layout,
                                        slot.lt_pref, 12, heur, &returned) == HIPBLAS_STATUS_SUCCESS &&
        returned > 0)
    {
        struct TuneGuard
        {
            hipStream_t st = nullptr;
            hipEvent_t e0 = nullptr, e1 = nullptr;
            void* buf = nullptr;
            ~TuneGuard()
            {
                if (st) (void) hipStreamSynchronize(st);
                if (e0) (void) hipEventDestroy(e0);
                if (e1) (void) hipEventDestroy(e1);
                if (st) (void) hipStreamDestroy(st);
                if (buf) (void) hipFree(buf);
            }
        } tg;
        const size_t w_b = static_cast<size_t>(utq_align(static_cast<int64_t>(n_strip) * k * 2));
        const size_t a_b = static_cast<size_t>(utq_align(static_cast<int64_t>(m_strip) * k * 2));
        const size_t c_b = static_cast<size_t>(utq_align(static_cast<int64_t>(m_strip) * n_strip * 4));
        const size_t ws_b = static_cast<size_t>(kUtqBlasWsBytes);
        if (hipStreamCreateWithFlags(&tg.st, hipStreamNonBlocking) == hipSuccess &&
            hipEventCreate(&tg.e0) == hipSuccess &&
            hipEventCreate(&tg.e1) == hipSuccess &&
            hipMalloc(&tg.buf, w_b + a_b + c_b + ws_b) == hipSuccess &&
            hipMemsetAsync(tg.buf, 0x38, w_b + a_b, tg.st) == hipSuccess)
        {
            auto* base = static_cast<uint8_t*>(tg.buf);
            const void* w_p = base;
            const void* a_p = base + w_b;
            void* c_p = base + w_b + a_b;
            void* ws_p = base + w_b + a_b + c_b;
            const float alpha = 1.0f, beta = 0.0f;
            float best_ms = 1e30f;
            const int n_try = returned < 10 ? returned : 10;
            for (int h = 0; h < n_try; ++h)
            {
                if (heur[h].state != HIPBLAS_STATUS_SUCCESS || heur[h].workspaceSize > ws_b) continue;
                if (hipblasLtMatmul(slot.lt, e.desc, &alpha, w_p, e.a_layout, a_p, e.b_layout,
                                    &beta, c_p, e.c_layout, c_p, e.c_layout,
                                    &heur[h].algo, ws_p, ws_b, tg.st) != HIPBLAS_STATUS_SUCCESS)
                    continue;
                if (hipEventRecord(tg.e0, tg.st) != hipSuccess) continue;
                bool run_ok = true;
                for (int it = 0; it < 3; ++it)
                {
                    if (hipblasLtMatmul(slot.lt, e.desc, &alpha, w_p, e.a_layout, a_p, e.b_layout,
                                        &beta, c_p, e.c_layout, c_p, e.c_layout,
                                        &heur[h].algo, ws_p, ws_b, tg.st) != HIPBLAS_STATUS_SUCCESS)
                    {
                        run_ok = false;
                        break;
                    }
                }
                if (!run_ok || hipEventRecord(tg.e1, tg.st) != hipSuccess || hipEventSynchronize(tg.e1) != hipSuccess)
                    continue;
                float ms = 0.0f;
                if (hipEventElapsedTime(&ms, tg.e0, tg.e1) == hipSuccess && ms > 0.0f && ms < best_ms)
                {
                    best_ms = ms;
                    e.algo = heur[h].algo;
                    e.has_algo = true;
                }
            }
        }
        else
        {
            (void) hipGetLastError();
        }
    }
    if (!e.has_algo)
    {
        if (e.a_layout) (void) hipblasLtMatrixLayoutDestroy(e.a_layout);
        if (e.b_layout) (void) hipblasLtMatrixLayoutDestroy(e.b_layout);
        if (e.c_layout) (void) hipblasLtMatrixLayoutDestroy(e.c_layout);
        if (e.desc) (void) hipblasLtMatmulDescDestroy(e.desc);
        e = UtqHipBlasLtEntry{};
    }
    slot.lt_cache.emplace(key, e);
}
#endif

static void utq_blas_prepare_device(int device)
{
    UtqBlasSlot& slot = utq_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    if (slot.prepared) return;
#if !PQX_HIP
    // Opt in 48 KiB dynamic shared memory for the fused prefill GEMM and large-K single-pass row_exp once outside capture.
    UTQ_CUDA(cudaFuncSetAttribute(utq_prefill_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, kUtqPrefillGemmSmem));
    UTQ_CUDA(cudaFuncSetAttribute(utq_row_exp, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
    slot.prepared = true;
#else
    struct WarmupGuard
    {
        cublasHandle_t h = nullptr;
        hipblasLtHandle_t lt = nullptr;
        hipblasLtMatmulPreference_t lt_pref = nullptr;
        cudaStream_t st = nullptr;
        void* buf = nullptr;
        bool committed = false;
        ~WarmupGuard()
        {
            if (st)
            {
                (void) cudaStreamSynchronize(st);
                if (h) (void) cublasSetStream(h, nullptr);
                (void) cudaStreamDestroy(st);
            }
            if (buf) (void) cudaFree(buf);
            if (!committed)
            {
                if (lt_pref) (void) hipblasLtMatmulPreferenceDestroy(lt_pref);
                if (lt) (void) hipblasLtDestroy(lt);
                if (h) (void) cublasDestroy(h);
            }
        }
    } g;
    TORCH_CUDABLAS_CHECK(cublasCreate(&g.h));
    TORCH_CUDABLAS_CHECK(hipblasLtCreate(&g.lt));
    TORCH_CUDABLAS_CHECK(hipblasLtMatmulPreferenceCreate(&g.lt_pref));
    const size_t max_ws = static_cast<size_t>(kUtqBlasWsBytes);
    TORCH_CUDABLAS_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        g.lt_pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));
    UTQ_CUDA(cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking));
    // Run one tiny 16x16x16 warmup GEMM on a temporary stream/buffer outside graph capture so BLAS kernel/heuristic
    // library initialization happens once at plan construction rather than inside run_into.
    const size_t mat_bytes = 512u;        // 16x16 FP16 (256-B aligned)
    const size_t c_bytes = 1024u;         // 16x16 FP32 (256-B aligned)
    const size_t ws_bytes = 1u << 20;     // 1 MiB temporary scratch
    UTQ_CUDA(cudaMalloc(&g.buf, 2u * mat_bytes + c_bytes + ws_bytes));
    UTQ_CUDA(cudaMemsetAsync(g.buf, 0, 2u * mat_bytes + c_bytes, g.st));
    auto* base = static_cast<uint8_t*>(g.buf);
    const auto* w16 = reinterpret_cast<const uint16_t*>(base);
    const auto* a16 = reinterpret_cast<const uint16_t*>(base + mat_bytes);
    auto* c32 = reinterpret_cast<float*>(base + 2u * mat_bytes);
    void* ws = base + 2u * mat_bytes + c_bytes;
    TORCH_CUDABLAS_CHECK(cublasSetStream(g.h, g.st));
    utq_blas_set_workspace(g.h, ws, ws_bytes);
    TORCH_CUDABLAS_CHECK(cublasSetPointerMode(g.h, CUBLAS_POINTER_MODE_HOST));
    const float alpha = 1.0f, beta = 0.0f;
    TORCH_CUDABLAS_CHECK(cublasGemmEx(
        g.h, CUBLAS_OP_T, CUBLAS_OP_N,
        16, 16, 16,
        &alpha, w16, CUDA_R_16F, 16,
                a16, CUDA_R_16F, 16,
        &beta,  c32, CUDA_R_32F, 16,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    {
        hipblasLtMatmulDesc_t wd = nullptr;
        hipblasLtMatrixLayout_t wa = nullptr, wb = nullptr, wc = nullptr;
        hipblasLtMatmulPreference_t wp = nullptr;
        if (hipblasLtMatmulDescCreate(&wd, HIPBLAS_COMPUTE_32F, HIP_R_32F) == HIPBLAS_STATUS_SUCCESS &&
            hipblasLtMatmulPreferenceCreate(&wp) == HIPBLAS_STATUS_SUCCESS)
        {
            hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
            (void) hipblasLtMatmulDescSetAttribute(wd, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
            (void) hipblasLtMatmulDescSetAttribute(wd, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
            (void) hipblasLtMatmulPreferenceSetAttribute(wp, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
            if (hipblasLtMatrixLayoutCreate(&wa, HIP_R_16F, 16, 16, 16) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&wb, HIP_R_16F, 16, 16, 16) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatrixLayoutCreate(&wc, HIP_R_32F, 16, 16, 16) == HIPBLAS_STATUS_SUCCESS)
            {
                hipblasLtMatmulHeuristicResult_t hr{};
                int returned = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(g.lt, wd, wa, wb, wc, wc, wp, 1, &hr, &returned) == HIPBLAS_STATUS_SUCCESS &&
                    returned > 0 && hr.state == HIPBLAS_STATUS_SUCCESS)
                {
                    (void) hipblasLtMatmul(g.lt, wd, &alpha, w16, wa, a16, wb, &beta, c32, wc, c32, wc, &hr.algo, ws, ws_bytes, g.st);
                }
            }
        }
        if (wa) (void) hipblasLtMatrixLayoutDestroy(wa);
        if (wb) (void) hipblasLtMatrixLayoutDestroy(wb);
        if (wc) (void) hipblasLtMatrixLayoutDestroy(wc);
        if (wp) (void) hipblasLtMatmulPreferenceDestroy(wp);
        if (wd) (void) hipblasLtMatmulDescDestroy(wd);
    }
    UTQ_CUDA(cudaStreamSynchronize(g.st));
    slot.h = g.h;
    slot.lt = g.lt;
    slot.lt_pref = g.lt_pref;
    slot.prepared = true;
    g.committed = true;
#endif
}

#if PQX_HIP
static void utq_blas_gemm_tn(int device, cudaStream_t st, void* blas_ws, size_t blas_ws_bytes,
                             int m_strip, int n_strip, int k,
                             const uint16_t* a16, const uint16_t* w16, float* c32)
{
    UtqBlasSlot& slot = utq_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    TORCH_CHECK(slot.h != nullptr, "Utq1LinearPlan.run_into: BLAS handle not prepared for cuda:", device);
    const float alpha = 1.0f, beta = 0.0f;
    if (slot.lt != nullptr)
    {
        const auto it = slot.lt_cache.find(UtqHipBlasLtKey{n_strip, m_strip, k});
        if (it != slot.lt_cache.end() && it->second.has_algo)
        {
            const UtqHipBlasLtEntry& e = it->second;
            TORCH_CUDABLAS_CHECK(hipblasLtMatmul(
                slot.lt, e.desc,
                &alpha, w16, e.a_layout,
                        a16, e.b_layout,
                &beta,  c32, e.c_layout,
                        c32, e.c_layout,
                &e.algo, blas_ws, blas_ws_bytes, st));
            return;
        }
    }
    TORCH_CUDABLAS_CHECK(cublasSetStream(slot.h, st));
    utq_blas_set_workspace(slot.h, blas_ws, blas_ws_bytes);
    TORCH_CUDABLAS_CHECK(cublasSetPointerMode(slot.h, CUBLAS_POINTER_MODE_HOST));
    // Row-major C[m_strip, n_strip] = A[m_strip, k] @ W[n_strip, k]^T
    // Col-major view: C_cm[n_strip, m_strip] = W_cm[k, n_strip]^T @ A_cm[k, m_strip]
    TORCH_CUDABLAS_CHECK(cublasGemmEx(
        slot.h, CUBLAS_OP_T, CUBLAS_OP_N,
        n_strip, m_strip, k,
        &alpha, w16, CUDA_R_16F, k,
                a16, CUDA_R_16F, k,
        &beta,  c32, CUDA_R_32F, n_strip,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#endif

#define PQX_UTQ_STR_IMPL(x) #x
#define PQX_UTQ_STR(x) PQX_UTQ_STR_IMPL(x)
#ifdef PQX_UTQ_CUBIN_LIST
static constexpr const char* kUtqCompiledCubins = PQX_UTQ_STR(PQX_UTQ_CUBIN_LIST);
#else
static constexpr const char* kUtqCompiledCubins = "";
#endif

int utq_is_hip() { return PQX_HIP; }

std::string utq1_target(int64_t device)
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
        cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&utq_codeword)) != cudaSuccess)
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
    return utq_cuda_target_name(prop.major, prop.minor, fa.binaryVersion, kUtqCompiledCubins);
#endif
}

static int target_code(const std::string& t) { return utq_target_code(t.c_str()); }

// A dense, contiguous, plain tensor of one of the dtypes on device, with the given sizes (-1: any), base alignment and
// a storage that holds it. Public operands need 16 B alignment (WS2 ABI v1); the workspace needs 256 B.
static void check_tensor(const at::Tensor& t, const char* name, std::initializer_list<at::ScalarType> dtypes,
                         std::initializer_list<int64_t> sizes, int device, int64_t align = 16)
{
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device().index() == device, "Utq1: ", name, " must be on cuda:", device);
    bool ok_dtype = false;
    for (const auto d : dtypes) ok_dtype = ok_dtype || t.scalar_type() == d;
    TORCH_CHECK(ok_dtype, "Utq1: ", name, " has dtype ", t.scalar_type());
    TORCH_CHECK(t.dim() == static_cast<int64_t>(sizes.size()), "Utq1: ", name, " must have ", sizes.size(), " dims");
    int i = 0;
    for (const auto s : sizes)
    {
        TORCH_CHECK(s < 0 || t.size(i) == s, "Utq1: ", name, " dim ", i, " is ", t.size(i), ", want ", s);
        ++i;
    }
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage() && t.storage_offset() >= 0,
                "Utq1: ", name, " must be a contiguous plain tensor");
    TORCH_CHECK(t.numel() == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, "Utq1: ", name,
                " must be ", align, " B aligned");
    TORCH_CHECK((t.storage_offset() + t.numel()) * t.element_size() <= static_cast<int64_t>(t.storage().nbytes()),
                "Utq1: ", name, " exceeds its storage");
}

static PqxEpiSpan span_of(const at::Tensor& t, const char* name)
{
    return pqx_epi_span(t.defined() ? t.data_ptr() : nullptr, t.defined() ? t.numel() * t.element_size() : 0, 1, name);
}

static void check_disjoint(const PqxEpiSpan* w, int nw, const PqxEpiSpan* r, int nr, const char* who)
{
    const char* why = pqx_epi_check_spans(w, nw, r, nr);
    TORCH_CHECK(why == nullptr, who, ": ", why);
}

static void refuse_capture(int device, const char* who)
{
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    UTQ_CUDA(cudaStreamIsCapturing(utq_stream(device), &st));
    TORCH_CHECK(st == cudaStreamCaptureStatusNone, who, ": construct the plan outside graph capture");
}

void utq_codeword_into(const at::Tensor& out)
{
    TORCH_CHECK(out.defined() && out.is_cuda(), "utq_codeword_into: out must be a device tensor");
    const int device = out.device().index();
    check_tensor(out, "out", {at::kHalf}, {65536}, device);
    const at::cuda::CUDAGuard guard(out.device());
    utq_codeword<<<128, kUtqThreads, 0, utq_stream(device)>>>(reinterpret_cast<uint32_t*>(out.data_ptr()));
    utq_launched("utq_codeword_into");
}

Utq1LinearPlan::Utq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                                 const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2)
{
    const char* who = "Utq1LinearPlan";
    const size_t J = trellises.size();
    TORCH_CHECK(J >= 1 && J <= kUtqMaxLeaves && su.size() == J && sv.size() == J && k2.size() == J,
                who, ": give 1 to 4 (trellis, su, sv, k2) leaves");
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellis must be a device tensor");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    utq_blas_prepare_device(device_);                                 // prepare dedicated BLAS handle outside capture
    target_ = target_code(utq1_target(device_));
    TORCH_CHECK(target_ != kUtqTargetNone, who,
                ": this build has no native UTQ code for cuda:", device_,
                " (supported: sm_80, sm_86, sm_89, sm_90, sm_120, sm_121a, gfx1201, gfx1151, or gfx1100)");
    UTQ_CUDA(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    slots_.sms = num_sms_;
    const UtqKernel gemvs[4] = {utq_gemv_r1, utq_gemv_r2, utq_gemv_r4, utq_gemv_r8};
    const UtqKernel mmas[3] = {utq_mma_small, utq_mma_tiled_c2, utq_mma_tiled_c1};
    for (int i = 0; i < 7; ++i)                                       // the split-K choice fills these slots
    {
        const UtqKernel k = i < 4 ? gemvs[i] : mmas[i - 4];
        int occ = 0;
        UTQ_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, kUtqThreads, 0));
        (i < 4 ? slots_.gemv[i] : slots_.mma[i - 4]) = static_cast<int64_t>(num_sms_) * (occ > 0 ? occ : 1);
    }
    shape_.num_leaves = static_cast<int>(J);
    shape_.K = su[0].defined() ? su[0].numel() : 0;
    for (size_t i = 0; i < J; ++i)
    {
        shape_.k2[i] = k2[i];
        shape_.n[i] = sv[i].defined() ? sv[i].numel() : 0;
    }
    const char* why = utq_check_shape(shape_);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    int rep[kUtqMaxLeaves] = {}, row[kUtqMaxLeaves] = {}, distinct = 0, group = 0, col = 0;
    for (size_t i = 0; i < J; ++i)
    {
        const int64_t K = shape_.K, N = shape_.n[i];
        const auto sdt = su[i].defined() ? su[i].scalar_type() : at::kHalf;
        TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16, who, ": leaf ", i, ": su and sv must be F16 or BF16");
        check_tensor(trellises[i], "trellis", {at::kShort}, {K / 16, N / 16, 8 * k2[i]}, device_);
        check_tensor(su[i], "su", {sdt}, {K}, device_);
        check_tensor(sv[i], "sv", {sdt}, {N}, device_);                  // a leaf's su and sv share one dtype
        rep[i] = static_cast<int>(i);                                     // equal dtype and equal bits share a row
        for (size_t j = 0; j < i; ++j)
            if (rep[j] == static_cast<int>(j) && su[j].scalar_type() == sdt && su[j].view(at::kShort).equal(su[i].view(at::kShort)))
            {
                rep[i] = static_cast<int>(j);
                break;
            }
        if (rep[i] == static_cast<int>(i)) row[i] = distinct++;
        leaf_[i] = UtqLeaf{reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                            reinterpret_cast<const uint16_t*>(su[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv[i].data_ptr()),
                            static_cast<int>(N), col, static_cast<int>(k2[i]), row[rep[i]], group, sdt == at::kBFloat16};
        group += static_cast<int>(utq_cdiv(N, kUtqGroupCols));
        col += static_cast<int>(N);
        planes_[3 * i] = span_of(trellises[i], "trellis");
        planes_[3 * i + 1] = span_of(su[i], "su");
        planes_[3 * i + 2] = span_of(sv[i], "sv");
    }
    for (size_t i = J; i < kUtqMaxLeaves; ++i) leaf_[i] = leaf_[0];
    shape_.num_su = distinct;
    total_groups_ = group;
    trellises_ = trellises;
    su_ = su;
    sv_ = sv;
#if PQX_HIP
    if (shape_.K <= kUtqBlasMaxK)
    {
        for (int li0 = 0; li0 < shape_.num_leaves; )
        {
            const int su_idx = leaf_[li0].su_idx;
            int li1 = li0 + 1;
            while (li1 < shape_.num_leaves && leaf_[li1].su_idx == su_idx) ++li1;
            const int n_span = (leaf_[li1 - 1].col_offset + leaf_[li1 - 1].n) - leaf_[li0].col_offset;
            const int64_t ms_probe[3] = {4096, 2048, 512};
            for (int pi = 0; pi < 3; ++pi)
            {
                int64_t ns = 0, ms = 0;
                utq_blas_strips(ms_probe[pi], shape_.K, n_span, ns, ms);
                const int64_t ns_list[2] = {ns, n_span % ns};
                const int64_t ms_list[2] = {ms, ms_probe[pi] % ms};
                for (int ni = 0; ni < 2; ++ni)
                    for (int mi = 0; mi < 2; ++mi)
                        if (ns_list[ni] > 0 && ms_list[mi] > 0)
                            utq_hipblaslt_tune_shape(device_, static_cast<int>(ns_list[ni]),
                                                     static_cast<int>(ms_list[mi]), static_cast<int>(shape_.K));
            }
            li0 = li1;
        }
    }
#endif
}

int64_t Utq1LinearPlan::workspace_bytes(int64_t rows, int64_t selected) const
{
    TORCH_CHECK(rows >= 0 && rows <= kUtqI32Max, "Utq1LinearPlan.workspace_bytes: rows must be in [0, 2^31)");
    TORCH_CHECK(selected >= -1, "Utq1LinearPlan.workspace_bytes: selected must be -1 (full plan) or >= 0");
    if (selected >= 0)
    {
        TORCH_CHECK(shape_.num_leaves == 1, "Utq1LinearPlan.workspace_bytes: selected columns need a single-leaf plan");
        return 0;                                   // the column route keeps every partial sum in registers
    }
    const char* why = nullptr;
    const int64_t b = utq_workspace_bytes(shape_, rows, slots_, &why);
    TORCH_CHECK(why == nullptr, "Utq1LinearPlan.workspace_bytes: ", why);
    return b;
}

void Utq1LinearPlan::decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const
{
    const char* who = "Utq1LinearPlan.decode_tiles_into";
    TORCH_CHECK(shape_.num_leaves == 1, who, ": needs a single-leaf plan");
    check_tensor(tile_ids, "tile_ids", {at::kInt}, {-1}, device_);
    const int64_t G = tile_ids.size(0), K = shape_.K;
    TORCH_CHECK(G <= std::numeric_limits<int64_t>::max() / K / 32, who, ": G * K * 16 does not fit int64 bytes");
    check_tensor(out, "out", {at::kHalf}, {G, K, 16}, device_);
    if (G == 0) return;
    const PqxEpiSpan w[1] = {span_of(out, "out")};
    const PqxEpiSpan r[4] = {span_of(tile_ids, "tile_ids"), planes_[0], planes_[1], planes_[2]};
    check_disjoint(w, 1, r, 4, who);
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const int64_t tiles_k = K / 16, per = (kUtqGrid1D * kUtqWarps) / tiles_k;   // ids per launch: grid.x <= kUtqGrid1D
    TORCH_CHECK(per >= 1, who, ": K / 16 tiles of one id exceed one launch");
    for (int64_t g0 = 0; g0 < G; g0 += per)
    {
        UtqTilesParams p;
        p.trellis = leaf_[0].trellis;
        p.ids = tile_ids.data_ptr<int32_t>() + g0;
        p.out = reinterpret_cast<uint16_t*>(out.data_ptr()) + g0 * K * 16;
        p.g = G - g0 < per ? G - g0 : per;
        p.tiles_k = static_cast<int>(tiles_k);
        p.tiles_n = static_cast<int>(shape_.n[0] / 16);
        p.k2 = static_cast<int>(shape_.k2[0]);
        const int64_t blocks = (p.g * tiles_k + kUtqWarps - 1) / kUtqWarps;
        utq_decode_tiles<<<static_cast<unsigned>(blocks), kUtqThreads, 0, utq_stream(device_)>>>(p);
        utq_launched(who);
    }
}

// The checked operands of a run or columns call: x [M, K], out [M, width] (x.dtype or F32), bias [n_total] (out.dtype).
// Fixed arrays only: a serving call performs no host heap allocation.
struct Utq1LinearPlan::Call
{
    UtqLinearParams p{};
    int64_t M = 0;
    PqxEpiSpan read[kUtqMaxSpans + 3] = {};
    int nr = 0;
};

void Utq1LinearPlan::prepare(Call& c, const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias,
                              int64_t width) const
{
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, shape_.K}, device_);
    c.M = x.size(0);
    TORCH_CHECK(c.M <= kUtqI32Max, "Utq1LinearPlan: M must fit int32");
    check_tensor(out, "out", {x.scalar_type(), at::kFloat}, {c.M, width}, device_);
    const bool has_bias = bias.has_value() && bias->defined();
    if (has_bias) check_tensor(*bias, "bias", {out.scalar_type()}, {utq_total_n(shape_)}, device_);
    UtqLinearParams& p = c.p;
    for (int i = 0; i < kUtqMaxLeaves; ++i) p.leaf[i] = leaf_[i];
    c.nr = 0;
    for (int i = 0; i < 3 * shape_.num_leaves; ++i) c.read[c.nr++] = planes_[i];
    c.read[c.nr++] = span_of(x, "x");
    if (has_bias) c.read[c.nr++] = span_of(*bias, "bias");
    p.x = reinterpret_cast<const uint16_t*>(x.data_ptr());
    p.bias = has_bias ? bias->data_ptr() : nullptr;
    p.out = out.data_ptr();
    p.m = static_cast<int>(c.M);
    p.k = static_cast<int>(shape_.K);
    p.num_leaves = shape_.num_leaves;
    p.num_su = shape_.num_su;
    p.ksplit = 1;
    p.x_bf16 = x.scalar_type() == at::kBFloat16;
    p.out_fmt = out.scalar_type() == at::kFloat ? kUtqOutF32 : p.x_bf16 ? kUtqOutBF16 : kUtqOutF16;
    p.n_total = static_cast<int>(utq_total_n(shape_));
    p.total_groups = total_groups_;
    p.row_base = 0;
    p.h16 = 0;
}

void Utq1LinearPlan::run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work,
                               const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Utq1LinearPlan.run_into";
    Call c;
    prepare(c, x, out, bias, utq_total_n(shape_));
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kUtqWorkAlign);
    if (c.M == 0) return;
    UtqLayout l;
    const char* why = utq_layout(shape_, c.M, slots_, l);             // every size checked before the first launch
    TORCH_CHECK(why == nullptr, who, ": ", why);
    TORCH_CHECK(work.numel() >= l.total, who, ": work has ", work.numel(), " bytes, the call needs ", l.total);
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};   // the whole workspace is a written span
    check_disjoint(w, 2, c.read, c.nr, who);
    UtqLinearParams& p = c.p;
    uint8_t* wb = work.data_ptr<uint8_t>();
    p.ksplit = l.ksplit;
    p.partials = l.ksplit > 1 ? reinterpret_cast<float*>(wb + l.partials) : nullptr;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = utq_stream(device_);
    if (l.rows)
    {
        const dim3 grid(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit));
        const UtqKernel gemv = l.rows == 1 ? utq_gemv_r1 : l.rows == 2 ? utq_gemv_r2 : l.rows == 4 ? utq_gemv_r4 : utq_gemv_r8;
        gemv<<<grid, kUtqThreads, 0, st>>>(p);
        utq_launched(who);
    }
    else
    {
        p.row_exp = reinterpret_cast<int32_t*>(wb + l.row_exp);
        p.a16 = reinterpret_cast<uint16_t*>(wb + l.a16);
        p.h16 = 1;
        const unsigned su_grid = (c.M < 128 && p.num_su > 1) ? static_cast<unsigned>(p.num_su) : 1u;
        const dim3 re_grid(static_cast<unsigned>(utq_grid1d(c.M)), su_grid);
        const bool re_q_smem = (p.a16 != nullptr) && (p.num_su == 1) && shape_.K > 4096 && shape_.K <= 12288;
        const bool re_x_smem = !re_q_smem && shape_.K > 4096 && shape_.K <= 16384 &&
                               ((su_grid == 1u && p.num_su > 1) || (p.a16 != nullptr && c.M >= 512));
        const size_t row_exp_smem = re_q_smem ? static_cast<size_t>(shape_.K) * 4u
                                  : re_x_smem ? static_cast<size_t>(utq_cdiv(shape_.K, 2048)) * 4096u
                                  : 0u;
        utq_row_exp<<<re_grid, kUtqThreads, row_exp_smem, st>>>(p);
        utq_launched(who);
        if (l.blas)
        {
            uint16_t* w16 = reinterpret_cast<uint16_t*>(wb + l.w16);
#if PQX_HIP
            float* c32 = reinterpret_cast<float*>(wb + l.c32);
            void* blas_ws = wb + l.blas_ws;
#endif
            for (int li0 = 0; li0 < shape_.num_leaves; )
            {
                const int su_idx = leaf_[li0].su_idx;
                int li1 = li0 + 1;
                while (li1 < shape_.num_leaves && leaf_[li1].su_idx == su_idx) ++li1;
                const int col_span_begin = leaf_[li0].col_offset;
                const int n_span = (leaf_[li1 - 1].col_offset + leaf_[li1 - 1].n) - col_span_begin;
                int64_t n_strip = 0, m_strip = 0;
                utq_blas_strips(c.M, shape_.K, n_span, n_strip, m_strip);
                TORCH_CHECK(l.w16 + utq_align(n_strip * shape_.K * 2) <= l.c32 &&
                            l.c32 + utq_align(m_strip * n_strip * 4) <= l.blas_ws &&
                            l.blas_ws + utq_align(kUtqBlasWsBytes) <= l.total,
                            who, ": BLAS strip exceeds checked workspace layout");
                const uint16_t* a16_s = p.a16 + static_cast<int64_t>(su_idx) * c.M * shape_.K;
                const int32_t* re_s = p.row_exp + static_cast<int64_t>(su_idx) * c.M;
                for (int64_t n0 = 0; n0 < n_span; n0 += n_strip)
                {
                    const int cur_n = static_cast<int>(n_span - n0 < n_strip ? n_span - n0 : n_strip);
                    UtqPrefillDeqParams dp{};
                    for (int i = 0; i < kUtqMaxLeaves; ++i) dp.leaf[i] = leaf_[i];
                    dp.w16 = w16;
                    dp.num_leaves = shape_.num_leaves;
                    dp.k = static_cast<int>(shape_.K);
                    dp.col_begin = col_span_begin + static_cast<int>(n0);
                    dp.n_strip = cur_n;
                    dp.tiles_k = static_cast<int>(shape_.K / 16);
                    dp.kb_count = static_cast<int>(utq_cdiv(dp.tiles_k, 8));
                    const unsigned deq_blocks = static_cast<unsigned>(utq_grid1d(static_cast<int64_t>(cur_n / 16) * dp.kb_count));
                    utq_dequant_nk<<<deq_blocks, kUtqThreads, 0, st>>>(dp);
                    utq_launched(who);
#if !PQX_HIP
                    const int64_t grid_n = utq_cdiv(cur_n, kUtqPrefillGemmBN);
                    const int64_t max_m_tiles = kUtqGrid1D / grid_n;
                    const int64_t max_m_grid = (max_m_tiles > 0 ? max_m_tiles : 1) * kUtqPrefillGemmBM;
                    const int64_t max_m_u32 = ((int64_t(1) << 31) / shape_.K) & ~int64_t(kUtqPrefillGemmBM - 1);
                    const int64_t max_m_u32_clamped = max_m_u32 >= kUtqPrefillGemmBM ? max_m_u32 : kUtqPrefillGemmBM;
                    const int64_t max_m_chunk = max_m_grid < max_m_u32_clamped ? max_m_grid : max_m_u32_clamped;
                    const int64_t out_elem_b = p.out_fmt == kUtqOutF32 ? 4 : 2;
                    for (int64_t m0 = 0; m0 < c.M; m0 += max_m_chunk)
                    {
                        const int64_t cur_m = c.M - m0 < max_m_chunk ? c.M - m0 : max_m_chunk;
                        UtqPrefillGemmParams gp{};
                        for (int i = 0; i < kUtqMaxLeaves; ++i) gp.leaf[i] = leaf_[i];
                        gp.a16 = a16_s + m0 * shape_.K;
                        gp.w16 = w16;
                        gp.row_exp = re_s + m0;
                        gp.bias = p.bias;
                        gp.out = static_cast<uint8_t*>(p.out) + m0 * p.n_total * out_elem_b;
                        gp.num_leaves = shape_.num_leaves;
                        gp.m = static_cast<int>(cur_m);
                        gp.k = static_cast<int>(shape_.K);
                        gp.n_total = p.n_total;
                        gp.col_begin = dp.col_begin;
                        gp.n_strip = cur_n;
                        gp.out_fmt = p.out_fmt;
                        const unsigned gemm_blocks = static_cast<unsigned>(utq_cdiv(cur_m, kUtqPrefillGemmBM) * grid_n);
                        utq_prefill_gemm<<<gemm_blocks, kUtqThreads, kUtqPrefillGemmSmem, st>>>(gp);
                        utq_launched(who);
                    }
#else
                    for (int64_t m0 = 0; m0 < c.M; m0 += m_strip)
                    {
                        const int cur_m = static_cast<int>(c.M - m0 < m_strip ? c.M - m0 : m_strip);
                        utq_blas_gemm_tn(device_, st, blas_ws, static_cast<size_t>(kUtqBlasWsBytes),
                                         cur_m, cur_n, static_cast<int>(shape_.K),
                                         a16_s + m0 * shape_.K, w16, c32);
                        UtqPrefillEpiParams ep{};
                        for (int i = 0; i < kUtqMaxLeaves; ++i) ep.leaf[i] = leaf_[i];
                        ep.c32 = c32;
                        ep.row_exp = re_s;
                        ep.bias = p.bias;
                        ep.out = p.out;
                        ep.num_leaves = shape_.num_leaves;
                        ep.m0 = static_cast<int>(m0);
                        ep.m_strip = cur_m;
                        ep.n_total = p.n_total;
                        ep.col_begin = dp.col_begin;
                        ep.n_strip = cur_n;
                        ep.out_fmt = p.out_fmt;
                        const unsigned epi_gx = static_cast<unsigned>(utq_cdiv(cur_n >> 3, 64));
                        const int64_t epi_gy_raw = utq_cdiv(cur_m, 16);
                        const unsigned epi_gy = static_cast<unsigned>(epi_gy_raw < kUtqGridY ? epi_gy_raw : kUtqGridY);
                        utq_h16_epilogue<<<dim3(epi_gx, epi_gy), dim3(64, 4), 0, st>>>(ep);
                        utq_launched(who);
                    }
#endif
                }
                li0 = li1;
            }
        }
        else
        {
            const UtqKernel mma = l.bm == 16 ? utq_mma_small : l.bm == 64 ? utq_mma_tiled_c2 : utq_mma_tiled_c1;
            for (int64_t rb = 0; rb < l.row_blocks; rb += kUtqGridY)       // grid.y parts of at most 65535 row blocks
            {
                p.row_base = static_cast<int>(rb * l.bm);
                const int64_t n = l.row_blocks - rb < kUtqGridY ? l.row_blocks - rb : kUtqGridY;
                mma<<<dim3(static_cast<unsigned>(p.total_groups), static_cast<unsigned>(n), static_cast<unsigned>(p.ksplit)),
                      kUtqThreads, 0, st>>>(p);
                utq_launched(who);
            }
            p.row_base = 0;
        }
    }
    if (p.ksplit > 1)
    {
        const dim3 grid(static_cast<unsigned>(utq_grid1d(utq_cdiv(p.n_total, kUtqReduceThreads))),
                        static_cast<unsigned>(c.M < kUtqGridY ? c.M : kUtqGridY));
        utq_splitk_reduce<<<grid, kUtqReduceThreads, 0, st>>>(p);
        utq_launched(who);
    }
}

void Utq1LinearPlan::columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                                   const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Utq1LinearPlan.columns_into";
    TORCH_CHECK(shape_.num_leaves == 1, who, ": needs a single-leaf plan");
    TORCH_CHECK(ids.defined() && (ids.dim() == 1 || ids.dim() == 2), who, ": ids must be I32 [S] or [M, S]");
    const int64_t S = ids.size(-1);
    TORCH_CHECK(S <= kUtqI32Max, who, ": S must fit int32");
    Call c;
    prepare(c, x, out, bias, S);
    if (ids.dim() == 1) check_tensor(ids, "ids", {at::kInt}, {S}, device_);
    else check_tensor(ids, "ids", {at::kInt}, {c.M, S}, device_);
    if (work.defined() && work.numel()) check_tensor(work, "work", {at::kByte}, {-1}, device_, kUtqWorkAlign);
    if (c.M == 0 || S == 0) return;
    c.read[c.nr++] = span_of(ids, "ids");
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};
    check_disjoint(w, 2, c.read, c.nr, who);
    UtqColumnsParams q{leaf_[0], c.p.x, ids.data_ptr<int32_t>(), c.p.bias, c.p.out, c.M, S, 0, c.p.k, ids.dim() == 2,
                        c.p.x_bf16, c.p.out_fmt};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const int64_t total = c.M * S, per = kUtqGrid1D * kUtqWarps;   // warps per launch
    for (q.w0 = 0; q.w0 < total; q.w0 += per)
    {
        const int64_t n = total - q.w0 < per ? total - q.w0 : per;
        utq_columns<<<static_cast<unsigned>(utq_cdiv(n, kUtqWarps)), kUtqThreads, 0, utq_stream(device_)>>>(q);
        utq_launched(who);
    }
}

std::vector<at::Tensor> Utq1LinearPlan::resident_tensors() const
{
    std::vector<at::Tensor> r;
    for (int i = 0; i < shape_.num_leaves; ++i)
    {
        r.push_back(trellises_[i]);
        r.push_back(su_[i]);
        r.push_back(sv_[i]);
    }
    return r;
}

std::map<std::string, int64_t> Utq1LinearPlan::info() const
{
    std::map<std::string, int64_t> d = {{"abi", kUtq1AbiVersion}, {"target", target_}, {"m_gemv", kUtqMGemv}, {"lut", 0},
        {"group_cols", kUtqGroupCols}, {"tile_bm_small", 16}, {"tile_bm_c2", 64}, {"tile_bm_c1", 128}, {"tile_bk", kUtqMmaBK},
        {"num_leaves", shape_.num_leaves}, {"k", shape_.K}, {"n_total", utq_total_n(shape_)}, {"num_su", shape_.num_su},
        {"num_sms", num_sms_}, {"device", device_}, {"total_groups", total_groups_},
        {"slots_gemv_r1", slots_.gemv[0]}, {"slots_gemv_r8", slots_.gemv[3]}, {"slots_mma_c2", slots_.mma[1]}, {"slots_mma_c1", slots_.mma[2]}, {"sms", slots_.sms}};
    for (int i = 0; i < shape_.num_leaves; ++i) d["scale_bf16_" + std::to_string(i)] = leaf_[i].scale_bf16;
    for (const int64_t m : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512})     // the split factor of each route at sample row counts
    {
        UtqLayout l;
        if (utq_layout(shape_, m, slots_, l) == nullptr) d[(m <= kUtqMGemv ? "ksplit_m" : "mma_ksplit_m") + std::to_string(m)] = l.ksplit;
    }
    return d;
}

// ---------------------------------------------------------------- Utq1MoePlan
static int64_t ceil_to(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

Utq1MoePlan::Utq1MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                           const std::vector<int64_t>& codec, const std::vector<int64_t>& k2, const std::vector<int64_t>& rotation,
                           const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit)
{
    const char* who = "Utq1MoePlan";
    TORCH_CHECK(activation == "silu" || activation == "gelu_tanh" || activation == "relu2_no_mul", who,
                ": activation must be silu, gelu_tanh or relu2_no_mul");
    act_ = activation == "silu" ? kUtqActSilu : activation == "gelu_tanh" ? kUtqActGeluTanh : kUtqActRelu2;
    const float lf = static_cast<float>(limit);                          // the FP32 value the kernels use
    TORCH_CHECK(std::isfinite(limit) && std::isfinite(lf) && lf >= 0.0f && (act_ == kUtqActSilu || lf == 0.0f), who,
                ": limit must be 0, or a finite positive FP32 value with silu");
    limit_ = lf;
    R_ = act_ == kUtqActRelu2 ? 2 : 3;
    const size_t n = trellises.size();
    TORCH_CHECK(n > 0 && n % R_ == 0 && su.size() == n && sv.size() == n && codec.size() == n && k2.size() == n &&
                rotation.size() == n, who, ": give E * R (trellis, su, sv, codec, k2, rotation) entries, R = ", R_);
    E_ = static_cast<int64_t>(n) / R_;
    TORCH_CHECK(E_ <= 1024, who, ": at most 1024 local experts");
    TORCH_CHECK(topk >= 1 && topk <= 32, who, ": topk must be in [1, 32]");
    TORCH_CHECK(H > 0 && I > 0 && H <= kUtqI32Max - 255 && I <= kUtqI32Max - 255, who, ": H and I must be positive and fit int32 after 128 padding");
    H_ = H; I_ = I; topk_ = topk; Ia_ = ceil_to(I, 128);
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellises must be device tensors");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    TORCH_CHECK(utq1_target(device_) != "", who, ": this build has no native UTQ code for cuda:", device_);
    check_tensor(g2l, "g2l", {at::kLong}, {-1}, device_);
    {                                                                    // every map value -1 or a unique local id < E
        const at::Tensor h = g2l.cpu();
        const int64_t* m = h.data_ptr<int64_t>();
        std::vector<char> seen(static_cast<size_t>(E_), 0);
        for (int64_t i = 0; i < h.numel(); ++i)
        {
            TORCH_CHECK(m[i] >= -1 && m[i] < E_, who, ": g2l[", i, "] = ", m[i], " is not -1 or a local expert id");
            if (m[i] >= 0)
            {
                TORCH_CHECK(!seen[m[i]], who, ": local expert ", m[i], " appears twice in g2l");
                seen[m[i]] = 1;
            }
        }
    }
    std::vector<UtqMoeEntry> entries(n);
    using Key = std::array<int64_t, 18>;            // the role tuples (codec, k2, rotation, scale dtype, Kp, Np), R <= 3
    std::vector<Key> keys(E_, Key{});
    for (size_t i = 0; i < n; ++i)
    {
        const int64_t role = static_cast<int64_t>(i) % R_, e = static_cast<int64_t>(i) / R_;
        const bool down = role == R_ - 1, utq = codec[i] == 1;
        TORCH_CHECK(codec[i] == 0 || codec[i] == 1, who, ": codec must be 1 (utq1) or 0 (legacy mul1 / rtq1)");
        staged_ = staged_ && utq;
        TORCH_CHECK(utq_valid_k2(k2[i]) && rotation[i] >= 0 && rotation[i] <= (utq ? 0 : 3), who,
                    ": entry ", i, ": k2 must be in 2..14 or 16, rotation 0 for utq1 and 0..3 for legacy");
        const int64_t K = down ? I : H, N = down ? H : I;
        const int64_t Kp = utq ? K : ceil_to(K, 128), Np = utq ? N : ceil_to(N, 128);
        TORCH_CHECK(!utq || (K % 16 == 0 && N % 16 == 0), who, ": utq1 experts need H and I to be multiples of 16");
        TORCH_CHECK(Kp / 16 <= kUtqI32Max / (Np / 16) / (4 * k2[i]), who, ": a trellis word count must fit int32");
        const auto sdt = su[i].defined() ? su[i].scalar_type() : at::kHalf;
        TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16, who, ": su and sv must be F16 or BF16");
        check_tensor(trellises[i], "trellis", {at::kShort}, {Kp / 16, Np / 16, 8 * k2[i]}, device_);
        check_tensor(su[i], "su", {sdt}, {Kp}, device_);
        check_tensor(sv[i], "sv", {sdt}, {Np}, device_);
        entries[i] = UtqMoeEntry{reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                                  reinterpret_cast<const uint16_t*>(su[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv[i].data_ptr()),
                                  static_cast<int>(k2[i]), static_cast<int>(codec[i]), static_cast<int>(rotation[i]), static_cast<int>(Kp),
                                  static_cast<int>(Np), sdt == at::kBFloat16};
        const int64_t f[6] = {codec[i], k2[i], rotation[i], sdt == at::kBFloat16, Kp, Np};
        std::copy(f, f + 6, keys[e].begin() + 6 * role);
        for (const at::Tensor* t : {&trellises[i], &su[i], &sv[i]}) planes_.push_back(span_of(*t, "plane"));
    }
    bool any_input_rot = false;
    for (int64_t i = 0; i < E_ * R_; ++i)
        if (entries[i].rot & 1) { any_input_rot = true; break; }
    can_no_a16_ = staged_ && !any_input_rot && (H_ % 128 == 0) && (I_ % 128 == 0);
    const auto same_su = [&] (int64_t a, int64_t b)
    {
        return entries[a].kp == entries[b].kp && (entries[a].rot & 1) == (entries[b].rot & 1) &&
               su[a].scalar_type() == su[b].scalar_type() &&
               (su[a].data_ptr() == su[b].data_ptr() || su[a].view(at::kShort).equal(su[b].view(at::kShort)));
    };
    bool shared_gu = (R_ == 3);
    if (shared_gu)
    {
        for (int64_t e = 0; e < E_; ++e)
            if (!same_su(e * R_, e * R_ + 1)) { shared_gu = false; break; }
    }
    bool shared_layer = (R_ == 2) || shared_gu;
    if (shared_layer)
    {
        for (int64_t e = 1; e < E_; ++e)
            if (!same_su(0, e * R_)) { shared_layer = false; break; }
    }
    shared_su_mode_ = shared_layer ? 2 : shared_gu ? 1 : 0;
    const int64_t cols = staged_ ? 64 : kUtqMoeCols;
    TORCH_CHECK(Ia_ / cols <= kUtqGrid1D && utq_cdiv(H_, cols) <= kUtqGrid1D,
                who, ": MoE column grid exceeds one launch");
    std::vector<int32_t> order(E_);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&] (int32_t a, int32_t b) { return keys[a] < keys[b]; });
    const int64_t bytes = 48 * E_ * R_ + 4 * E_;                         // exact: the frozen device table size (no padding)
    at::Tensor host = at::empty({bytes}, at::TensorOptions().dtype(at::kByte));
    std::memcpy(host.data_ptr(), entries.data(), 48 * E_ * R_);
    std::memcpy(static_cast<uint8_t*>(host.data_ptr()) + 48 * E_ * R_, order.data(), 4 * E_);
    table_ = at::empty({bytes}, at::TensorOptions().dtype(at::kByte).device(trellises[0].device()));
    table_.copy_(host);
    planes_.push_back(span_of(g2l, "g2l"));
    planes_.push_back(span_of(table_, "table"));
    const char* why = pqx_epi_check_spans(nullptr, 0, planes_.data(), static_cast<int>(planes_.size()));
    TORCH_CHECK(why == nullptr, who, ": ", why);
    planes_.erase(std::remove_if(planes_.begin(), planes_.end(), [] (const PqxEpiSpan& s) { return s.hi == s.lo; }), planes_.end());
    std::sort(planes_.begin(), planes_.end(), [] (const PqxEpiSpan& a, const PqxEpiSpan& b) { return a.lo < b.lo; });
    for (const PqxEpiSpan& s : planes_)
        plane_end_max_.push_back(plane_end_max_.empty() || s.hi > plane_end_max_.back() ? s.hi : plane_end_max_.back());
    trellises_ = trellises;
    su_ = su;
    sv_ = sv;
    g2l_ = g2l;
}

// The checked layout of M rows with pass cap max_pass. The pipeline runs in passes of at most pass token rows (the
// route, the projections and the reduce of each pass in turn; the mode, F32 or H16, follows M); the workspace holds one
// pass: S = pass * topk slots; off, sorted, ex [S, 2], act [S, Ia] and y [S, H] in 256 B parts, followed by a16 unless no_a16.
const char* Utq1MoePlan::layout_for_pass(int64_t rows, int64_t max_pass, bool no_a16, Layout& l) const
{
    l = Layout{};
    if (rows < 0 || rows > kUtqI32Max / topk_) return "M * topk must fit int32";
    const int64_t pass = rows < max_pass ? rows : max_pass;
    l.pass = pass;
    l.S = pass * topk_;
    l.off = 0;
    l.sorted = utq_align((E_ + 1) * 4);
    l.ex = l.sorted + utq_align(l.S * 4);
    l.act = l.ex + utq_align(l.S * 8);
    l.y = l.act + utq_align(l.S * Ia_ * 4);
    l.a16 = l.y + utq_align(l.S * H_ * 4);                            // H16 operands: gate/up rows, then down rows
    const int64_t hp = ceil_to(H_, 128);
    const int64_t gu_a16 = shared_su_mode_ == 2 ? pass * hp * 2
                         : shared_su_mode_ == 1 ? l.S * hp * 2
                         : l.S * (R_ - 1) * hp * 2;
    const int64_t dn_a16 = l.S * Ia_ * 2;
    const int64_t a16_bytes = no_a16 ? 0 : (gu_a16 > dn_a16 ? gu_a16 : dn_a16);
    l.total = rows > 0 ? l.a16 + (moe_h16(rows) ? utq_align(a16_bytes) : 0) : 0;
    return nullptr;
}

int64_t Utq1MoePlan::workspace_bytes(int64_t rows) const
{
    Layout l;
    const char* why = layout(rows, l);                                 // monotone in rows, constant beyond one pass
    TORCH_CHECK(why == nullptr, "Utq1MoePlan.workspace_bytes: ", why);
    return l.total;
}

void Utq1MoePlan::run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& out,
                            const at::Tensor& work) const
{
    const char* who = "Utq1MoePlan.run_into";
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, H_}, device_);
    const int64_t M = x.size(0);
    check_tensor(ids, "ids", {at::kInt, at::kLong}, {M, topk_}, device_);
    check_tensor(weights, "weights", {at::kHalf, at::kBFloat16, at::kFloat}, {M, topk_}, device_);
    check_tensor(out, "out", {x.scalar_type()}, {M, H_}, device_);
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kUtqWorkAlign);
    if (M == 0) return;
    Layout l;
    const char* why = layout(M, l);                                    // minimum 512-row buffered pass checked first
    TORCH_CHECK(why == nullptr, who, ": ", why);
    TORCH_CHECK(work.numel() >= l.total, who, ": work has ", work.numel(), " bytes, the call needs ", l.total);
    const bool h16 = moe_h16(M);
    bool use_no_a16 = false;
    if (M > kUtqMoePassRows)
    {
        for (const int64_t cand : {kUtqMoeMaxPassRows, int64_t{1024}})
        {
            Layout cl;
            if (layout_for_pass(M, cand, false, cl) == nullptr && work.numel() >= cl.total)
            {
                l = cl;
                break;
            }
        }
        // Under tighter pools where buffered a16 caps pass_rows below min(M, 2048), drop a16 only if it
        // unlocks >= 1.5x larger pass_rows (strict Pareto win on both GB10 and RDNA4).
        const int64_t target_pass = M < kUtqMoeMaxPassRows ? M : kUtqMoeMaxPassRows;
        if (h16 && can_no_a16_ && l.pass < target_pass)
        {
            for (const int64_t cand : {kUtqMoeMaxPassRows, int64_t{1024}})
            {
                Layout cl;
                if (layout_for_pass(M, cand, true, cl) == nullptr && cl.pass >= (3 * l.pass) / 2 && work.numel() >= cl.total)
                {
                    l = cl;
                    use_no_a16 = true;
                    break;
                }
            }
        }
    }
    const int64_t pass_rows = l.pass;
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};
    const PqxEpiSpan r[3] = {span_of(x, "x"), span_of(ids, "ids"), span_of(weights, "weights")};
    check_disjoint(w, 2, r, 3, who);
    for (const PqxEpiSpan& s : w) TORCH_CHECK(!writes_plane(s), who, ": a written buffer overlaps an input");
    uint8_t* wb = work.data_ptr<uint8_t>();
    const uint8_t* t = table_.data_ptr<uint8_t>();
    UtqMoeParams p{reinterpret_cast<const UtqMoeEntry*>(t), reinterpret_cast<const int32_t*>(t + 48 * E_ * R_),
                    g2l_.data_ptr<int64_t>(), x.data_ptr(), ids.data_ptr(), weights.data_ptr(), out.data_ptr(),
                    reinterpret_cast<int32_t*>(wb + l.off), reinterpret_cast<int32_t*>(wb + l.sorted), reinterpret_cast<float*>(wb + l.act),
                    reinterpret_cast<float*>(wb + l.y), reinterpret_cast<int32_t*>(wb + l.ex),
                    (h16 && !use_no_a16) ? reinterpret_cast<uint16_t*>(wb + l.a16) : nullptr, g2l_.numel(), 0,
                    static_cast<int>(M), static_cast<int>(H_), static_cast<int>(I_), static_cast<int>(Ia_), static_cast<int>(topk_),
                    static_cast<int>(E_), static_cast<int>(R_), x.scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
                    weights.scalar_type() == at::kFloat ? 2 : weights.scalar_type() == at::kBFloat16 ? 1 : 0, act_, 0,
                    static_cast<int>(ceil_to(H_, 128)), limit_, staged_, use_no_a16, shared_su_mode_};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = utq_stream(device_);
    const int64_t cols = staged_ ? 64 : kUtqMoeCols;                  // decode column group (the H16 MMA: 128)
    const unsigned g_gu = static_cast<unsigned>(Ia_ / cols), g_dn = static_cast<unsigned>(utq_cdiv(H_, cols));
    const unsigned m_gu = static_cast<unsigned>(Ia_ / 128), m_dn = static_cast<unsigned>(utq_cdiv(H_, 128));
    const int64_t route_per = (E_ + 31) / 32;
    const unsigned route_blocks = static_cast<unsigned>((E_ + route_per - 1) / route_per);
    const char* x0 = static_cast<const char*>(x.data_ptr());
    const char* i0 = static_cast<const char*>(ids.data_ptr());
    const char* w0 = static_cast<const char*>(weights.data_ptr());
    char* o0 = static_cast<char*>(out.data_ptr());
    using MoeKernel = void (*)(UtqMoeParams);
    for (int64_t m0 = 0; m0 < M; m0 += pass_rows)                      // passes of at most pass_rows rows
    {
        const int64_t rows = M - m0 < pass_rows ? M - m0 : pass_rows, S = rows * topk_;
        const bool direct_m1 = !h16 && rows == 1;
        const int64_t chunks = direct_m1 ? topk_
                                         : utq_cdiv(S, h16 ? kUtqMoeMmaRows : kUtqMoeRows) + (S < E_ ? S : E_);   // utq_moe_find
        p.x = x0 + m0 * H_ * x.element_size();
        p.ids = i0 + m0 * topk_ * ids.element_size();
        p.weights = w0 + m0 * topk_ * weights.element_size();
        p.out = o0 + m0 * H_ * out.element_size();
        p.m = static_cast<int>(rows);
        if (!direct_m1)
        {
            utq_moe_route<<<route_blocks, kUtqThreads, 0, st>>>(p);
            utq_launched(who);
        }
        for (int stage = 0; stage < 2; ++stage)
        {
            if (h16)
            {
                p.stage = stage;
                const unsigned rx = static_cast<unsigned>(stage == 0 && shared_su_mode_ == 2 ? rows : S);
                const unsigned ry = stage ? 1u : (shared_su_mode_ == 0 ? static_cast<unsigned>(R_ - 1) : 1u);
                utq_moe_rowexp<<<dim3(rx, ry), kUtqThreads, 0, st>>>(p);
                utq_launched(who);
            }
            const MoeKernel role = stage ? (h16 ? utq_moe_down_mma : utq_moe_down) : (h16 ? utq_moe_gu_mma : utq_moe_gu);
            for (p.chunk_base = 0; p.chunk_base < chunks; p.chunk_base += kUtqGridY)   // grid.y parts (static count)
            {
                const dim3 grid(h16 ? (stage ? m_dn : m_gu) : (stage ? g_dn : g_gu),
                                static_cast<unsigned>(chunks - p.chunk_base < kUtqGridY ? chunks - p.chunk_base : kUtqGridY));
                role<<<grid, kUtqThreads, 0, st>>>(p);
                utq_launched(who);
            }
        }
        const dim3 rgrid(static_cast<unsigned>(utq_grid1d(utq_cdiv(H_, kUtqMoeReduceThreads))), static_cast<unsigned>(rows));   // rows <= 2048
        utq_moe_reduce<<<rgrid, kUtqMoeReduceThreads, 0, st>>>(p);
        utq_launched(who);
    }
}

bool Utq1MoePlan::writes_plane(const PqxEpiSpan& w) const
{
    if (w.hi == w.lo) return false;
    const auto n = std::lower_bound(planes_.begin(), planes_.end(), w.hi, [] (const PqxEpiSpan& s, uintptr_t v) { return s.lo < v; }) - planes_.begin();
    return n > 0 && plane_end_max_[n - 1] > w.lo;                     // a plane starting before w ends after w starts
}

std::vector<at::Tensor> Utq1MoePlan::resident_tensors() const
{
    std::vector<at::Tensor> r;
    for (size_t i = 0; i < trellises_.size(); ++i)
    {
        r.push_back(trellises_[i]);
        r.push_back(su_[i]);
        r.push_back(sv_[i]);
    }
    r.push_back(g2l_);
    r.push_back(table_);
    return r;
}
