// SPDX-License-Identifier: MIT
// Urtq1LinearPlan: validation, workspace layout and launch policy of the URTQ serving kernels (pqx_ext._urtq).
// Every call runs on the current stream of the plan device, allocates nothing and never synchronizes.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>
#include "urtq/urtq_plan.h"
#include "urtq/urtq_target.h"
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
#include "urtq/urtq_mma.cuh"
#include "urtq/mxfp4_decode.cuh"
#include "urtq/urtq_prefill.cuh"
#include "urtq/urtq_act.cuh"
#include "urtq/urtq_moe.cuh"
#include "urtq/mxfp4_moe.cuh"
#if PQX_HIP
#include <hipblaslt/hipblaslt.h>
#endif

#define URTQ_CUDA(call)                                                                          \
    do {                                                                                         \
        const cudaError_t e_ = (call);                                                           \
        TORCH_CHECK(e_ == cudaSuccess, "pqx_ext._urtq: ", #call, ": ", cudaGetErrorString(e_));  \
    } while (0)

static void urtq_launched(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

using UrtqKernel = void (*)(UrtqLinearParams);
static const UrtqKernel kUrtqTileKernels[kUrtqTiles] = {urtq_tile_x, urtq_tile_s, urtq_tile_m, urtq_tile_l};

static cudaStream_t urtq_stream(int device) { return at::cuda::getCurrentCUDAStream(device).stream(); }

// Dedicated per-device BLAS handle prepared once during Urtq1LinearPlan construction (outside graph capture).
// Using a plan-prepared handle with caller-owned workspace from work avoids PyTorch's per-stream CublasHandlePool
// lazy allocations and stream-switch workspace resets, keeping run_into allocation-free and sync-free on every stream.
#if PQX_HIP
struct UrtqHipBlasLtKey
{
    int n_strip, m_strip, k;
    bool operator==(const UrtqHipBlasLtKey& o) const { return n_strip == o.n_strip && m_strip == o.m_strip && k == o.k; }
};

struct UrtqHipBlasLtKeyHash
{
    size_t operator()(const UrtqHipBlasLtKey& x) const
    {
        size_t h = static_cast<size_t>(x.n_strip);
        h = h * 1315423911u ^ static_cast<size_t>(x.m_strip);
        h = h * 1315423911u ^ static_cast<size_t>(x.k);
        return h;
    }
};

struct UrtqHipBlasLtEntry
{
    hipblasLtMatmulDesc_t desc = nullptr;
    hipblasLtMatrixLayout_t a_layout = nullptr;
    hipblasLtMatrixLayout_t b_layout = nullptr;
    hipblasLtMatrixLayout_t c_layout = nullptr;
    hipblasLtMatmulAlgo_t algo{};
    bool has_algo = false;
};
#endif

struct UrtqBlasSlot
{
    std::mutex mu;
    bool prepared = false;
#if PQX_HIP
    cublasHandle_t h = nullptr;
    hipblasLtHandle_t lt = nullptr;
    hipblasLtMatmulPreference_t lt_pref = nullptr;
    hipStream_t tune_st = nullptr;
    std::unordered_map<UrtqHipBlasLtKey, UrtqHipBlasLtEntry, UrtqHipBlasLtKeyHash> lt_cache;
#endif
};

static UrtqBlasSlot& urtq_blas_slot(int device)
{
    static std::mutex map_mu;
    static std::unordered_map<int, std::unique_ptr<UrtqBlasSlot>> slots;
    std::lock_guard<std::mutex> lk(map_mu);
    auto& ptr = slots[device];
    if (!ptr) ptr = std::make_unique<UrtqBlasSlot>();
    return *ptr;
}

#if PQX_HIP
static void urtq_blas_set_workspace(cublasHandle_t h, void* ws, size_t bytes)
{
    TORCH_CUDABLAS_CHECK(hipblasSetWorkspace(h, ws, bytes));
}
// Plan-construction-time (outside graph capture) hipblasLt heuristic selector for large prefill shapes.
// On gfx1201, heur[0] can pick a suboptimal tile (e.g. MT64x64x64 at 108 TF vs heur[6] at 131 TF on down_proj).
// Times up to 10 heuristic candidates per unique (n_strip, m_strip, k) and device using an RAII temporary buffer
// and publishes a candidate in slot.lt_cache only after warmup, timed execution and event completion succeed.
// run_into performs strictly read-only lookup and falls back to prepared hipBLAS with caller workspace on any miss.
static void urtq_hipblaslt_tune_shape(int device, int n_strip, int m_strip, int k)
{
    if (n_strip < 1024 || k < 2048 || static_cast<int64_t>(n_strip) * m_strip * k < (1LL << 30)) return;
    UrtqBlasSlot& slot = urtq_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    if (slot.lt == nullptr) return;
    const UrtqHipBlasLtKey key{n_strip, m_strip, k};
    if (slot.lt_cache.find(key) != slot.lt_cache.end()) return;

    const int lda = static_cast<int>(urtq_lda(k));
    UrtqHipBlasLtEntry e{};
    if (hipblasLtMatmulDescCreate(&e.desc, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS) return;
    hipblasOperation_t opT = HIPBLAS_OP_T, opN = HIPBLAS_OP_N;
    const bool ok =
        hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatmulDescSetAttribute(e.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN)) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&e.a_layout, HIP_R_16F, k, n_strip, lda) == HIPBLAS_STATUS_SUCCESS &&
        hipblasLtMatrixLayoutCreate(&e.b_layout, HIP_R_16F, k, m_strip, lda) == HIPBLAS_STATUS_SUCCESS &&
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
                if (buf) (void) hipFree(buf);
            }
        } tg;
        tg.st = slot.tune_st;
        const size_t w_b = static_cast<size_t>(urtq_align(static_cast<int64_t>(n_strip) * lda * 2));
        const size_t a_b = static_cast<size_t>(urtq_align(static_cast<int64_t>(m_strip) * lda * 2));
        const size_t c_b = static_cast<size_t>(urtq_align(static_cast<int64_t>(m_strip) * n_strip * 4));
        const size_t ws_b = static_cast<size_t>(kUrtqBlasWsBytes);
        if (tg.st != nullptr &&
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
            for (int i = 0; i < 3 * n_try; ++i)                       // three rounds, the best time of each: the first one finds an idle clock
            {
                const int h = i % n_try;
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
        e = UrtqHipBlasLtEntry{};
    }
    slot.lt_cache.emplace(key, e);
}
#endif

static void urtq_blas_prepare_device(int device)
{
    UrtqBlasSlot& slot = urtq_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    if (slot.prepared) return;
#if !PQX_HIP
    // Opt in the dynamic shared memory of the fused tiles, the prefill GEMM and the large-K single-pass row_exp once outside capture.
    for (int t = 0; t < kUrtqTiles; ++t)
        URTQ_CUDA(cudaFuncSetAttribute(kUrtqTileKernels[t], cudaFuncAttributeMaxDynamicSharedMemorySize, urtq_tile_smem(t, 32)));
    URTQ_CUDA(cudaFuncSetAttribute(urtq_prefill_gemm, cudaFuncAttributeMaxDynamicSharedMemorySize, kUrtqPrefillGemmSmem));
    URTQ_CUDA(cudaFuncSetAttribute(urtq_row_exp, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152));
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
                if (!committed) (void) cudaStreamDestroy(st);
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
    const size_t max_ws = static_cast<size_t>(kUrtqBlasWsBytes);
    TORCH_CUDABLAS_CHECK(hipblasLtMatmulPreferenceSetAttribute(
        g.lt_pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws, sizeof(max_ws)));
    URTQ_CUDA(cudaStreamCreateWithFlags(&g.st, cudaStreamNonBlocking));
    // Run one tiny 16x16x16 warmup GEMM on a temporary stream/buffer outside graph capture so BLAS kernel/heuristic
    // library initialization happens once at plan construction rather than inside run_into.
    const size_t mat_bytes = 512u;        // 16x16 FP16 (256-B aligned)
    const size_t c_bytes = 1024u;         // 16x16 FP32 (256-B aligned)
    const size_t ws_bytes = 1u << 20;     // 1 MiB temporary scratch
    URTQ_CUDA(cudaMalloc(&g.buf, 2u * mat_bytes + c_bytes + ws_bytes));
    URTQ_CUDA(cudaMemsetAsync(g.buf, 0, 2u * mat_bytes + c_bytes, g.st));
    auto* base = static_cast<uint8_t*>(g.buf);
    const auto* w16 = reinterpret_cast<const uint16_t*>(base);
    const auto* a16 = reinterpret_cast<const uint16_t*>(base + mat_bytes);
    auto* c32 = reinterpret_cast<float*>(base + 2u * mat_bytes);
    void* ws = base + 2u * mat_bytes + c_bytes;
    TORCH_CUDABLAS_CHECK(cublasSetStream(g.h, g.st));
    urtq_blas_set_workspace(g.h, ws, ws_bytes);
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
    URTQ_CUDA(cudaStreamSynchronize(g.st));
    slot.h = g.h;
    slot.lt = g.lt;
    slot.lt_pref = g.lt_pref;
    slot.tune_st = g.st;
    slot.prepared = true;
    g.committed = true;
#endif
}

#if PQX_HIP
static void urtq_blas_gemm_tn(int device, cudaStream_t st, void* blas_ws, size_t blas_ws_bytes,
                             int m_strip, int n_strip, int k,
                             const uint16_t* a16, const uint16_t* w16, float* c32)
{
    UrtqBlasSlot& slot = urtq_blas_slot(device);
    std::lock_guard<std::mutex> lk(slot.mu);
    TORCH_CHECK(slot.h != nullptr, "Urtq1LinearPlan.run_into: BLAS handle not prepared for cuda:", device);
    const float alpha = 1.0f, beta = 0.0f;
    if (slot.lt != nullptr)
    {
        const auto it = slot.lt_cache.find(UrtqHipBlasLtKey{n_strip, m_strip, k});
        if (it != slot.lt_cache.end() && it->second.has_algo)
        {
            const UrtqHipBlasLtEntry& e = it->second;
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
    urtq_blas_set_workspace(slot.h, blas_ws, blas_ws_bytes);
    TORCH_CUDABLAS_CHECK(cublasSetPointerMode(slot.h, CUBLAS_POINTER_MODE_HOST));
    const int lda = static_cast<int>(urtq_lda(k));
    // Row-major C[m_strip, n_strip] = A[m_strip, k] @ W[n_strip, k]^T, rows of A and W at stride lda
    // Col-major view: C_cm[n_strip, m_strip] = W_cm[k, n_strip]^T @ A_cm[k, m_strip]
    TORCH_CUDABLAS_CHECK(cublasGemmEx(
        slot.h, CUBLAS_OP_T, CUBLAS_OP_N,
        n_strip, m_strip, k,
        &alpha, w16, CUDA_R_16F, lda,
                a16, CUDA_R_16F, lda,
        &beta,  c32, CUDA_R_32F, n_strip,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}
#endif

int urtq_is_hip() { return PQX_HIP; }

std::string urtq1_target(int64_t device) { return urtq_native_target(device, reinterpret_cast<const void*>(&urtq_codeword)); }

static int target_code(const std::string& t) { return urtq_target_code(t.c_str()); }

// A dense, contiguous, plain tensor of one of the dtypes on device, with the given sizes (-1: any), base alignment and
// a storage that holds it. Public operands need 16 B alignment (WS2 ABI v1); the workspace needs 256 B.
static void check_tensor(const at::Tensor& t, const char* name, std::initializer_list<at::ScalarType> dtypes,
                         std::initializer_list<int64_t> sizes, int device, int64_t align = 16)
{
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device().index() == device, "Urtq1: ", name, " must be on cuda:", device);
    bool ok_dtype = false;
    for (const auto d : dtypes) ok_dtype = ok_dtype || t.scalar_type() == d;
    TORCH_CHECK(ok_dtype, "Urtq1: ", name, " has dtype ", t.scalar_type());
    TORCH_CHECK(t.dim() == static_cast<int64_t>(sizes.size()), "Urtq1: ", name, " must have ", sizes.size(), " dims");
    int i = 0;
    for (const auto s : sizes)
    {
        TORCH_CHECK(s < 0 || t.size(i) == s, "Urtq1: ", name, " dim ", i, " is ", t.size(i), ", want ", s);
        ++i;
    }
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage() && t.storage_offset() >= 0,
                "Urtq1: ", name, " must be a contiguous plain tensor");
    TORCH_CHECK(t.numel() == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, "Urtq1: ", name,
                " must be ", align, " B aligned");
    TORCH_CHECK((t.storage_offset() + t.numel()) * t.element_size() <= static_cast<int64_t>(t.storage().nbytes()),
                "Urtq1: ", name, " exceeds its storage");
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
    URTQ_CUDA(cudaStreamIsCapturing(urtq_stream(device), &st));
    TORCH_CHECK(st == cudaStreamCaptureStatusNone, who, ": construct the plan outside graph capture");
}

static void check_native(int device, const char* who)
{
    TORCH_CHECK(target_code(urtq1_target(device)) != kUrtqTargetNone, who, ": this build has no native URTQ code for cuda:", device,
                " (supported: sm_80, sm_86, sm_89, sm_90, sm_120, sm_121a, gfx1201, gfx1151, or gfx1100)");
}

static void check_g2l(const at::Tensor& g2l, int64_t experts, bool complete, int device, const char* who)
{
    check_tensor(g2l, "g2l", {at::kLong}, {-1}, device);
    const at::Tensor h = g2l.cpu();
    const char* why = urtq_moe_map(h.data_ptr<int64_t>(), h.numel(), experts, complete);
    TORCH_CHECK(why == nullptr, who, ": ", why);
}

// A device tensor that belongs to a plan. Nobody can resize its storage, not even through resident_tensors().
static at::Tensor owned(at::Tensor t)
{
    t.storage().unsafeGetStorageImpl()->set_resizable(false);
    return t;
}

void PqxPlanes::add(const at::Tensor& t, const char* name)
{
    tensors_.push_back(t.detach());
    spans_.push_back(span_of(t, name));
    const c10::StorageImpl* s = t.storage().unsafeGetStorageImpl();
    if (s->resizable()) memory_.push_back({s, s->data(), s->nbytes()});
}

void PqxPlanes::seal(const char* who)
{
    std::sort(memory_.begin(), memory_.end(), [] (const Memory& a, const Memory& b) { return a.storage < b.storage; });
    memory_.erase(std::unique(memory_.begin(), memory_.end(), [] (const Memory& a, const Memory& b) { return a.storage == b.storage; }), memory_.end());
    check_disjoint(nullptr, 0, spans_.data(), static_cast<int>(spans_.size()), who);
    spans_.erase(std::remove_if(spans_.begin(), spans_.end(), [] (const PqxEpiSpan& s) { return s.hi == s.lo; }), spans_.end());
    std::sort(spans_.begin(), spans_.end(), [] (const PqxEpiSpan& a, const PqxEpiSpan& b) { return a.lo < b.lo; });
    for (const PqxEpiSpan& s : spans_) end_max_.push_back(end_max_.empty() || s.hi > end_max_.back() ? s.hi : end_max_.back());
}

void PqxPlanes::check(const PqxEpiSpan* w, int nw, const char* who) const
{
    for (const Memory& m : memory_)
        TORCH_CHECK(m.storage->data() == m.data && m.storage->nbytes() == m.bytes, who, ": the storage of a bound tensor was resized");
    for (int i = 0; i < nw; ++i)
    {
        if (w[i].hi == w[i].lo) continue;
        // The tensors that start before w[i] ends must all end before it starts
        const auto n = std::lower_bound(spans_.begin(), spans_.end(), w[i].hi, [] (const PqxEpiSpan& s, uintptr_t v) { return s.lo < v; }) - spans_.begin();
        TORCH_CHECK(n == 0 || end_max_[n - 1] <= w[i].lo, who, ": a written buffer overlaps an input");
    }
}

std::vector<at::Tensor> PqxPlanes::tensors() const
{
    std::vector<at::Tensor> r;
    for (const at::Tensor& t : tensors_) r.push_back(t.detach());
    return r;
}

static bool mx_host_plane(const at::Tensor& t, at::ScalarType type, int dims)
{
    return t.device().is_cpu() && t.scalar_type() == type && t.dim() == dims && t.is_contiguous() &&
           !t.is_neg() && t.has_storage() && t.storage_offset() >= 0 &&
           t.storage_offset() + t.numel() <= int64_t(t.storage().nbytes() / t.element_size());
}

at::Tensor mxfp4_plane(const at::Tensor& scales, const at::Tensor& weights)
{
    TORCH_CHECK(mx_host_plane(scales, at::kByte, 2) && scales.size(1) <= INT32_MAX / 32,
                "MXL1 expects contiguous CPU U8 [N,K/32]");
    TORCH_CHECK((mx_host_plane(weights, at::kChar, 2) || mx_host_plane(weights, at::kByte, 2)) &&
                weights.size(0) == scales.size(0) && weights.size(1) == scales.size(1)*16,
                "MXL1 expects contiguous packed CPU I8 or U8 [N,K/2]");
    const auto data = mx4::pack(scales.data_ptr<uint8_t>(), scales.size(0), scales.size(1)*32,
                                static_cast<const uint8_t*>(weights.data_ptr()));
    auto plane = at::empty({int64_t(data.size())}, at::TensorOptions().dtype(at::kShort).device(at::kCPU));
    std::memcpy(plane.data_ptr(), data.data(), data.size()*2);
    return plane;
}

// One checked [n, k] matrix. kept gets the only device copy of its plane.
static MxDecode mx_matrix(const at::Tensor& trellis, const at::Tensor& plane, int64_t n, int64_t k, int dev, at::Tensor& kept)
{
    const int64_t q = trellis.defined() && trellis.dim() == 3 ? trellis.size(2)/4 : 0;
    TORCH_CHECK(mx4::rate(q), "invalid MXL1 rate");
    check_tensor(trellis, "trellis", {at::kShort}, {k/16, n/16, 4*q}, dev);
    TORCH_CHECK(plane.defined() && mx_host_plane(plane, at::kShort, 1), "MXL1 expects a CPU I16 plane");
    const auto copy = plane.clone();
    const auto* h = static_cast<const uint16_t*>(copy.data_ptr());
    TORCH_CHECK(mx4::valid(h, copy.numel(), n, k), "invalid MXL1 plane");
    kept = owned(copy.to(trellis.device()));
    const int lo = h[2] & 255, span = h[2] >> 8, common = h[3];
    const auto* p = static_cast<const uint16_t*>(kept.data_ptr());
    const auto* pages = p + mx4::header_words + 2*span;
    return {static_cast<const uint32_t*>(trellis.data_ptr()), p, pages, pages + (n*k/512 + 31)/32 * mx4::page_words,
            int(k), int(n), int(q), 1, lo, span, common};
}

Mxfp4LatticePlan::Mxfp4LatticePlan(const at::Tensor& trellis, const at::Tensor& plane)
{
    TORCH_CHECK(trellis.is_cuda() && trellis.dim() == 3 && trellis.size(0) <= INT32_MAX / 16 &&
                trellis.size(1) <= INT32_MAX / 16, "MXL1 expects device I16 [K/16,N/16,4*q]");
    device_ = trellis.device().index();
    const at::cuda::CUDAGuard guard(trellis.device());
    refuse_capture(device_, "MXL1");
    check_native(device_, "MXL1");
    const int64_t n = trellis.size(1)*16, k = trellis.size(0)*16;
    TORCH_CHECK(mx4::one_launch(mx4::decode_blocks(n, k), 256) && mx4::one_launch(mx4::linear_blocks(n), kMxThreads), "MXL1: the matrix exceeds one launch");
    at::Tensor kept;
    p_ = mx_matrix(trellis, plane, n, k, device_, kept);
    kept_.add(trellis, "trellis");
    kept_.add(kept, "plane");
    kept_.seal("MXL1");
}

void Mxfp4LatticePlan::apply(const at::Tensor* x, const at::Tensor& out) const
{
    const int64_t n = p_.n, k = p_.k;
    if (x)
    {
        check_tensor(*x, "x", {at::kHalf, at::kBFloat16}, {-1, k}, device_);
        TORCH_CHECK(x->size(0) > 0 && x->size(0) <= 65535*16, "invalid MXL1 row count");
        check_tensor(out, "out", {at::kFloat}, {x->size(0), n}, device_);
    }
    else check_tensor(out, "out", {at::kHalf, at::kBFloat16}, {n, k}, device_);
    const PqxEpiSpan w = span_of(out, "out"), r = x ? span_of(*x, "x") : PqxEpiSpan{};
    check_disjoint(&w, 1, &r, x != nullptr, "MXL1");
    kept_.check(&w, 1, "MXL1");
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    MxDecode p = p_;
    p.bf16 = (x ? *x : out).scalar_type() == at::kBFloat16;
    if (x)
    {
        const int m = int(x->size(0)), rows = m > kMxWideCall ? kMxWideRows : kMxRows;
        const auto kernel = m > kMxWideCall ? mx_linear_wide : mx_linear;
        kernel<<<dim3(mx4::linear_blocks(n), (m + rows-1)/rows), kMxThreads, 0, urtq_stream(device_)>>>(
            p, static_cast<const uint32_t*>(x->data_ptr()), out.data_ptr<float>(), m);
    }
    else
        mx_decode<<<mx4::decode_blocks(n, k), 256, 0, urtq_stream(device_)>>>(p, static_cast<uint16_t*>(out.data_ptr()));
    urtq_launched("MXL1");
}

void urtq_codeword_into(const at::Tensor& out)
{
    TORCH_CHECK(out.defined() && out.is_cuda(), "urtq_codeword_into: out must be a device tensor");
    const int device = out.device().index();
    check_tensor(out, "out", {at::kHalf}, {65536}, device);
    const at::cuda::CUDAGuard guard(out.device());
    urtq_codeword<<<128, kUrtqThreads, 0, urtq_stream(device)>>>(reinterpret_cast<uint32_t*>(out.data_ptr()));
    urtq_launched("urtq_codeword_into");
}

static UrtqSlots urtq_query_slots(int num_sms, int target, bool lo_gemv)
{
    UrtqSlots slots;
    slots.sms = num_sms;
    slots.target = target;
    const int occ_cap = urtq_split_model(target).occ_cap;
    const UrtqKernel kernels[5] = {
        lo_gemv ? urtq_gemv_lo_r1 : urtq_gemv_r1,
        lo_gemv ? urtq_gemv_lo_r2 : urtq_gemv_r2,
        lo_gemv ? urtq_gemv_lo_r4 : urtq_gemv_r4,
        lo_gemv ? urtq_gemv_lo_r8 : urtq_gemv_r8,
        urtq_mma_small,
    };
    for (int i = 0; i < 5; ++i)                                       // effective concurrent blocks for split-K
    {
        int occ = 0;
        URTQ_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernels[i], kUrtqThreads, 0));
        int eff = occ > 0 ? occ : 1;
        if (eff > occ_cap) eff = occ_cap;
        (i < 4 ? slots.gemv[i] : slots.small) = static_cast<int64_t>(num_sms) * eff;
    }
    return slots;
}

static int checked_k4(const at::Tensor& t, int64_t rate, bool v2, int64_t codec, const char* who)
{
    const int q = urtq_leaf_k4(rate, v2, codec, t.defined() && t.dim() == 3 ? t.size(2) : -1);
    if (!q)
    {
        TORCH_CHECK(v2 || urtq_valid_k2(rate), who, ": k2 must be in 2..14 or 16");
        TORCH_CHECK(!v2 || urtq_valid_k4(rate), who, ": invalid k4");
        TORCH_CHECK(codec == 1 || (codec == 0 && (!v2 || urtq_old_k4(rate))), who, ": invalid codec for rate");
        TORCH_CHECK(t.defined() && t.dim() == 3, who, ": trellis must have 3 dims");
        TORCH_CHECK(false, who, ": trellis dim 2 is ", t.size(2), ", want ", (v2 ? 4 : 8) * rate);
    }
    return q;
}

Urtq1LinearPlan::Urtq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                                 const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2, const std::vector<std::string>& act, bool grouped)
    : Urtq1LinearPlan(false, trellises, su, sv, k2, act, grouped) {}

Urtq1LinearPlan::Urtq1LinearPlan(bool v2, const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                                 const std::vector<at::Tensor>& sv, const std::vector<int64_t>& rates, const std::vector<std::string>& act, bool grouped)
    : v2_(v2), grouped_(grouped)
{
    const char* who = v2 ? "Urtq1LinearPlanV2" : "Urtq1LinearPlan";
    const size_t J = trellises.size();
    TORCH_CHECK(J >= 1 && J <= kUrtqMaxLeaves && su.size() == J && sv.size() == J && rates.size() == J,
                who, ": give 1 to 4 (trellis, su, sv, rate) leaves");
    shape_.num_leaves = static_cast<int>(J);
    shape_.K = su[0].defined() ? su[0].numel() : 0;
    for (size_t i = 0; i < J; ++i)
    {
        shape_.k4[i] = checked_k4(trellises[i], rates[i], v2, 1, who);
        shape_.n[i] = sv[i].defined() ? sv[i].numel() : 0;
    }
    const char* why = urtq_check_shape(shape_);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    for (size_t i = 0; i < J; ++i)
        k4_max_ = shape_.k4[i] > k4_max_ ? static_cast<int>(shape_.k4[i]) : k4_max_;
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellis must be a device tensor");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    urtq_blas_prepare_device(device_);                                 // prepare dedicated BLAS handle outside capture
    check_native(device_, who);
    target_ = target_code(urtq1_target(device_));
    URTQ_CUDA(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    slots_ = urtq_query_slots(num_sms_, target_, k4_max_ <= 16);
    int rep[kUrtqMaxLeaves] = {}, row[kUrtqMaxLeaves] = {}, distinct = 0, group = 0, tile = 0, col = 0;
    for (size_t i = 0; i < J; ++i)
    {
        const int64_t K = shape_.K, N = shape_.n[i];
        const auto sdt = su[i].defined() ? su[i].scalar_type() : at::kHalf;
        TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16, who, ": leaf ", i, ": su and sv must be F16 or BF16");
        check_tensor(trellises[i], "trellis", {at::kShort}, {K / 16, N / 16, 4 * shape_.k4[i]}, device_);
        check_tensor(su[i], "su", {sdt}, {K}, device_);
        check_tensor(sv[i], "sv", {sdt}, {N}, device_);                  // a leaf's su and sv share one dtype
        rep[i] = static_cast<int>(i);                                     // equal dtype and equal bits share a row
        for (size_t j = 0; j < i && !grouped; ++j)                        // a grouped leaf has its own input, so its own row
            if (rep[j] == static_cast<int>(j) && su[j].scalar_type() == sdt && su[j].view(at::kShort).equal(su[i].view(at::kShort)))
            {
                rep[i] = static_cast<int>(j);
                break;
            }
        if (rep[i] == static_cast<int>(i)) row[i] = distinct++;
        leaf_[i] = UrtqLeaf{reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                            reinterpret_cast<const uint16_t*>(su[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv[i].data_ptr()),
                            static_cast<int>(N), col, static_cast<int>(shape_.k4[i]), row[rep[i]], group, sdt == at::kBFloat16};
        tile_leaf_[i] = leaf_[i];
        tile_leaf_[i].group_begin = tile;
        group += static_cast<int>(urtq_cdiv(N, kUrtqGroupCols));
        tile += static_cast<int>(urtq_cdiv(N, kUrtqTileBN));
        col += static_cast<int>(N);
        planes_[3 * i] = span_of(trellises[i], "trellis");
        planes_[3 * i + 1] = span_of(su[i], "su");
        planes_[3 * i + 2] = span_of(sv[i], "sv");
    }
    for (size_t i = J; i < kUrtqMaxLeaves; ++i) { leaf_[i] = leaf_[0]; tile_leaf_[i] = tile_leaf_[0]; }
    shape_.num_su = distinct;
    total_groups_ = group;
    stride_ = col;
    trellises_ = trellises;
    su_ = su;
    sv_ = sv;
    set_modes(act);
#if PQX_HIP
    if (shape_.K <= kUrtqDenseMaxK)
    {
        for (int li0 = 0; li0 < shape_.num_leaves; )
        {
            const int su_idx = leaf_[li0].su_idx;
            int li1 = li0 + 1;
            while (li1 < shape_.num_leaves && leaf_[li1].su_idx == su_idx) ++li1;
            const int n_span = (leaf_[li1 - 1].col_offset + leaf_[li1 - 1].n) - leaf_[li0].col_offset;
            const int64_t ms_probe[3] = {4096, 2048, 1024};
            for (int pi = 0; pi < 3; ++pi)
            {
                int64_t ns = 0, ms = 0;
                urtq_dense_strips(ms_probe[pi], shape_.K, n_span, ns, ms);
                const int64_t ns_list[2] = {ns, n_span % ns};
                const int64_t ms_list[2] = {ms, ms_probe[pi] % ms};
                for (int ni = 0; ni < 2; ++ni)
                    for (int mi = 0; mi < 2; ++mi)
                        if (ns_list[ni] > 0 && ms_list[mi] > 0)
                            urtq_hipblaslt_tune_shape(device_, static_cast<int>(ns_list[ni]),
                                                     static_cast<int>(ms_list[mi]), static_cast<int>(shape_.K));
            }
            li0 = li1;
        }
    }
#endif
}

UrtqLinearRun Urtq1LinearPlan::workspace_run(const Run& r) const
{
    UrtqLinearRun run{r.mode, r.leaves.data(), static_cast<int>(r.leaves.size())};
    if (r.mode == kActA16) { run.a16 = &r.a16[0].shape_; run.slots = &r.a16[0].slots_; }
    return run;
}

int64_t Urtq1LinearPlan::workspace_bytes(int64_t rows, int64_t selected) const
{
    UrtqLinearRun runs[kUrtqMaxLeaves];
    int count = 0;
    for (const Run& r : runs_) runs[count++] = workspace_run(r);
    int64_t bytes;
    const char* why = urtq_linear_workspace_bytes(shape_, slots_, leaf_, runs, count, rows, selected, bytes, grouped_, split_tile_cols_);
    TORCH_CHECK(why == nullptr, "Urtq1LinearPlan.workspace_bytes: ", why);
    return bytes;
}

void Urtq1LinearPlan::decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const
{
    const char* who = "Urtq1LinearPlan.decode_tiles_into";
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
    const int64_t tiles_k = K / 16, per = (kUrtqGrid1D * kUrtqWarps) / tiles_k;   // ids per launch: grid.x <= kUrtqGrid1D
    TORCH_CHECK(per >= 1, who, ": K / 16 tiles of one id exceed one launch");
    for (int64_t g0 = 0; g0 < G; g0 += per)
    {
        UrtqTilesParams p;
        p.trellis = leaf_[0].trellis;
        p.ids = tile_ids.data_ptr<int32_t>() + g0;
        p.out = reinterpret_cast<uint16_t*>(out.data_ptr()) + g0 * K * 16;
        p.g = G - g0 < per ? G - g0 : per;
        p.tiles_k = static_cast<int>(tiles_k);
        p.tiles_n = static_cast<int>(shape_.n[0] / 16);
        p.k4 = static_cast<int>(shape_.k4[0]);
        const int64_t blocks = (p.g * tiles_k + kUrtqWarps - 1) / kUrtqWarps;
        urtq_decode_tiles<<<static_cast<unsigned>(blocks), kUrtqThreads, 0, urtq_stream(device_)>>>(p);
        urtq_launched(who);
    }
}

// The checked operands of a run or columns call: x [M, K], out [M, width] (x.dtype or F32), bias [n_total] (out.dtype).
// Fixed arrays only: a serving call performs no host heap allocation.
struct Urtq1LinearPlan::Call
{
    UrtqLinearParams p{};
    int64_t M = 0;
    PqxEpiSpan read[kUrtqMaxSpans + 3] = {};
    int nr = 0;
};

void Urtq1LinearPlan::prepare(Call& c, const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias,
                              int64_t width) const
{
    const int64_t ldx = grouped_ ? shape_.num_leaves * shape_.K : shape_.K;
    TORCH_CHECK(ldx <= kUrtqI32Max, "Urtq1LinearPlan: the grouped input width must fit int32");
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, ldx}, device_);
    c.M = x.size(0);
    TORCH_CHECK(c.M <= kUrtqI32Max, "Urtq1LinearPlan: M must fit int32");
    check_tensor(out, "out", {x.scalar_type(), at::kFloat}, {c.M, width}, device_);
    const bool has_bias = bias.has_value() && bias->defined();
    if (has_bias) check_tensor(*bias, "bias", {out.scalar_type()}, {urtq_total_n(shape_)}, device_);
    UrtqLinearParams& p = c.p;
    for (int i = 0; i < kUrtqMaxLeaves; ++i) p.leaf[i] = leaf_[i];
    c.nr = 0;
    for (int i = 0; i < 3 * shape_.num_leaves; ++i) c.read[c.nr++] = planes_[i];
    c.read[c.nr++] = span_of(x, "x");
    if (has_bias) c.read[c.nr++] = span_of(*bias, "bias");
    p.x = reinterpret_cast<const uint16_t*>(x.data_ptr());
    p.bias = has_bias ? bias->data_ptr() : nullptr;
    p.out = out.data_ptr();
    p.m = static_cast<int>(c.M);
    p.k = static_cast<int>(shape_.K);
    p.ldx = static_cast<int>(ldx);
    p.x_group = grouped_ ? p.k : 0;
    p.lda = static_cast<int>(urtq_lda(shape_.K));
    p.num_leaves = shape_.num_leaves;
    p.num_su = shape_.num_su;
    p.ksplit = 1;
    p.x_bf16 = x.scalar_type() == at::kBFloat16;
    p.out_fmt = out.scalar_type() == at::kFloat ? kUrtqOutF32 : p.x_bf16 ? kUrtqOutBF16 : kUrtqOutF16;
    p.n_total = static_cast<int>(stride_);
    p.total_groups = total_groups_;
    p.row_base = 0;
    p.h16 = 0;
}

void Urtq1LinearPlan::run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work,
                               const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Urtq1LinearPlan.run_into";
    Call c;
    prepare(c, x, out, bias, urtq_total_n(shape_));
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kUrtqWorkAlign);
    if (c.M == 0) return;
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};   // the whole workspace is a written span
    check_disjoint(w, 2, c.read, c.nr, who);
    uint8_t* wb = work.data_ptr<uint8_t>();
    // Every size is checked before the first launch. Few rows stay at A16: it is the fastest route there, and the finest
    const bool mixed = !runs_.empty() && c.M > kUrtqMBlas;
    UrtqLayout l[kUrtqMaxLeaves];
    UrtqActLayout low[kUrtqMaxLeaves];
    for (size_t i = 0; i < (mixed ? runs_.size() : 1); ++i)
    {
        const Urtq1LinearPlan* a16 = !mixed ? this : runs_[i].mode == kActA16 ? &runs_[i].a16[0] : nullptr;
        const char* why = a16 ? urtq_layout(a16->shape_, c.M, a16->slots_, l[i], a16->split_tile_cols_)
                              : urtq_act_layout(shape_, leaf_, workspace_run(runs_[i]), target_, c.M, low[i]);
        TORCH_CHECK(why == nullptr, who, ": ", why);
        const int64_t need = a16 ? l[i].total : low[i].total;
        TORCH_CHECK(work.numel() >= need, who, ": work has ", work.numel(), " bytes, the call needs ", need);
    }
    if (!mixed) return run_a16(c, wb, l[0]);
    for (size_t i = 0; i < runs_.size(); ++i)                          // one after the other: they share the workspace
        if (runs_[i].mode == kActA16)
        {
            const Urtq1LinearPlan& s = runs_[i].a16[0];
            Call sc = c;
            for (int j = 0; j < kUrtqMaxLeaves; ++j) sc.p.leaf[j] = s.leaf_[j];
            sc.p.num_leaves = s.shape_.num_leaves; sc.p.num_su = s.shape_.num_su; sc.p.total_groups = s.total_groups_;
            s.run_a16(sc, wb, l[i]);
        }
        else run_low(runs_[i], c, wb, low[i]);
}

void Urtq1LinearPlan::run_a16(Call& c, uint8_t* wb, const UrtqLayout& l) const
{
    const char* who = "Urtq1LinearPlan.run_into";
    UrtqLinearParams& p = c.p;
    p.ksplit = l.ksplit;
    p.partials = l.ksplit > 1 ? reinterpret_cast<float*>(wb + l.partials) : nullptr;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = urtq_stream(device_);
    if (l.route == kUrtqRouteGemv)
    {
        const dim3 grid(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit));
        const bool lo = k4_max_ <= 16;
        const UrtqKernel gemv = lo ? (l.rows == 1 ? urtq_gemv_lo_r1 : l.rows == 2 ? urtq_gemv_lo_r2 : l.rows == 4 ? urtq_gemv_lo_r4 : urtq_gemv_lo_r8)
                                  : (l.rows == 1 ? urtq_gemv_r1 : l.rows == 2 ? urtq_gemv_r2 : l.rows == 4 ? urtq_gemv_r4 : urtq_gemv_r8);
        gemv<<<grid, kUrtqThreads, 0, st>>>(p);
        urtq_launched(who);
    }
    else
    {
        p.row_exp = reinterpret_cast<int32_t*>(wb + l.row_exp);
        p.a16 = l.a16 ? reinterpret_cast<uint16_t*>(wb + l.a16) : nullptr;
        p.h16 = 1;
        const unsigned su_grid = ((c.M < 128 || grouped_) && p.num_su > 1) ? static_cast<unsigned>(p.num_su) : 1u;
        const dim3 re_grid(static_cast<unsigned>(urtq_grid1d(c.M)), su_grid);
        const bool re_q_smem = (p.a16 != nullptr) && (p.num_su == 1) && shape_.K > 4096 && shape_.K <= 12288;
        const bool re_x_smem = !re_q_smem && shape_.K > 4096 && shape_.K <= 16384 &&
                               ((su_grid == 1u && p.num_su > 1) || (p.a16 != nullptr && c.M >= 512));
        const size_t row_exp_smem = re_q_smem ? static_cast<size_t>(shape_.K) * 4u
                                  : re_x_smem ? static_cast<size_t>(urtq_cdiv(shape_.K, 2048)) * 4096u
                                  : 0u;
        urtq_row_exp<<<re_grid, kUrtqThreads, row_exp_smem, st>>>(p);
        urtq_launched(who);
        if (l.route == kUrtqRouteSmall)
        {
            urtq_mma_small<<<dim3(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit)), kUrtqThreads, 0, st>>>(p);
            urtq_launched(who);
        }
        else if (l.route == kUrtqRouteTile)
        {
            const int64_t cols = urtq_tile_cols(shape_), per = kUrtqGrid1D / cols;     // row blocks of one launch
            UrtqLinearParams t = p;
            for (int i = 0; i < kUrtqMaxLeaves; ++i) t.leaf[i] = tile_leaf_[i];
            t.total_groups = static_cast<int>(cols);
            const UrtqKernel tile = kUrtqTileKernels[l.tile];
            const size_t smem = static_cast<size_t>(urtq_tile_smem(l.tile, k4_max_));
            for (int64_t rb = 0; rb < l.row_blocks; rb += per)
            {
                t.row_base = static_cast<int>(rb * l.bm);
                const int64_t n = l.row_blocks - rb < per ? l.row_blocks - rb : per;
                tile<<<dim3(static_cast<unsigned>(n * cols), 1, static_cast<unsigned>(t.ksplit)), kUrtqThreads, smem, st>>>(t);
                urtq_launched(who);
            }
        }
        else
        {
            uint16_t* w16 = reinterpret_cast<uint16_t*>(wb + l.w16);
            for (int li0 = 0; li0 < shape_.num_leaves; )
            {
                const int su_idx = leaf_[li0].su_idx;
                int li1 = li0 + 1;
                while (li1 < shape_.num_leaves && leaf_[li1].su_idx == su_idx) ++li1;
                const int col_span_begin = leaf_[li0].col_offset;
                const int n_span = (leaf_[li1 - 1].col_offset + leaf_[li1 - 1].n) - col_span_begin;
                int64_t n_strip = 0, m_strip = 0;
                urtq_dense_strips(c.M, shape_.K, n_span, n_strip, m_strip);
                TORCH_CHECK(l.w16 + urtq_align(n_strip * p.lda * 2) <= (l.route == kUrtqRouteBlas ? l.c32 : l.total) &&
                            (l.route != kUrtqRouteBlas || l.c32 + urtq_align(m_strip * n_strip * 4) <= l.blas_ws),
                            who, ": dequant strip exceeds checked workspace layout");
                const uint16_t* a16_s = p.a16 + static_cast<int64_t>(su_idx) * c.M * p.lda;
                const int32_t* re_s = p.row_exp + static_cast<int64_t>(su_idx) * c.M;
                for (int64_t n0 = 0; n0 < n_span; n0 += n_strip)
                {
                    const int cur_n = static_cast<int>(n_span - n0 < n_strip ? n_span - n0 : n_strip);
                    UrtqPrefillDeqParams dp{};
                    for (int i = 0; i < kUrtqMaxLeaves; ++i) dp.leaf[i] = leaf_[i];
                    dp.w16 = w16;
                    dp.num_leaves = shape_.num_leaves;
                    dp.k = p.k;
                    dp.lda = p.lda;
                    dp.col_begin = col_span_begin + static_cast<int>(n0);
                    dp.n_strip = cur_n;
                    dp.tiles_k = static_cast<int>(shape_.K / 16);
                    dp.kb_count = static_cast<int>(urtq_cdiv(dp.tiles_k, 8));
                    const unsigned deq_blocks = static_cast<unsigned>(urtq_grid1d(static_cast<int64_t>(cur_n / 16) * dp.kb_count));
                    urtq_dequant_nk<<<deq_blocks, kUrtqThreads, 0, st>>>(dp);
                    urtq_launched(who);
#if !PQX_HIP
                    // row chunks of 32-bit block counts and element offsets
                    const int64_t grid_n = urtq_cdiv(cur_n, kUrtqTileBN);
                    const int64_t per_grid = kUrtqGrid1D / grid_n, per_u32 = (int64_t(1) << 31) / p.lda / kUrtqPrefillGemmBM;
                    const int64_t chunk = (per_grid < per_u32 ? per_grid : per_u32) * kUrtqPrefillGemmBM;   // K <= kUrtqDenseMaxK: >= 1 tile
                    for (int64_t m0 = 0; m0 < c.M; m0 += chunk)
                    {
                        UrtqPrefillGemmParams gp;
                        static_cast<UrtqLinearParams&>(gp) = p;
                        gp.a16 = const_cast<uint16_t*>(a16_s) + m0 * p.lda;
                        gp.w16 = w16;
                        gp.row_exp = const_cast<int32_t*>(re_s) + m0;
                        gp.out = static_cast<uint8_t*>(p.out) + m0 * p.n_total * (p.out_fmt == kUrtqOutF32 ? 4 : 2);
                        gp.m = static_cast<int>(c.M - m0 < chunk ? c.M - m0 : chunk);
                        gp.col_begin = dp.col_begin;
                        gp.n_strip = cur_n;
                        const unsigned blocks = static_cast<unsigned>(urtq_cdiv(gp.m, kUrtqPrefillGemmBM) * grid_n);
                        urtq_prefill_gemm<<<blocks, kUrtqThreads, kUrtqPrefillGemmSmem, st>>>(gp);
                        urtq_launched(who);
                    }
#else
                    for (int64_t m0 = 0; m0 < c.M; m0 += m_strip)
                    {
                        const int cur_m = static_cast<int>(c.M - m0 < m_strip ? c.M - m0 : m_strip);
                        float* c32 = reinterpret_cast<float*>(wb + l.c32);
                        urtq_blas_gemm_tn(device_, st, wb + l.blas_ws, static_cast<size_t>(kUrtqBlasWsBytes),
                                         cur_m, cur_n, static_cast<int>(shape_.K),
                                         a16_s + m0 * p.lda, w16, c32);
                        UrtqPrefillEpiParams ep{};
                        for (int i = 0; i < kUrtqMaxLeaves; ++i) ep.leaf[i] = leaf_[i];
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
                        const unsigned epi_gx = static_cast<unsigned>(urtq_cdiv(cur_n >> 3, 64));
                        const int64_t epi_gy_raw = urtq_cdiv(cur_m, 16);
                        const unsigned epi_gy = static_cast<unsigned>(epi_gy_raw < kUrtqGridY ? epi_gy_raw : kUrtqGridY);
                        urtq_h16_epilogue<<<dim3(epi_gx, epi_gy), dim3(64, 4), 0, st>>>(ep);
                        urtq_launched(who);
                    }
#endif
                }
                li0 = li1;
            }
        }
    }
    if (p.ksplit > 1)
    {
        const dim3 grid(static_cast<unsigned>(urtq_grid1d(urtq_cdiv(urtq_total_n(shape_), kUrtqReduceThreads))),
                        static_cast<unsigned>(c.M < kUrtqGridY ? c.M : kUrtqGridY));
        urtq_splitk_reduce<<<grid, kUrtqReduceThreads, 0, st>>>(p);
        urtq_launched(who);
    }
}

// ---------------------------------------------------------------- 8-bit and 4-bit prefill activations (urtq_act.cuh)
std::vector<std::string> Urtq1LinearPlan::activation_formats(int64_t rows) const
{
    TORCH_CHECK(rows >= -1, "Urtq1LinearPlan.activation_formats: rows must be -1 (a long call) or >= 0");
    std::vector<std::string> f;
    for (int i = 0; i < shape_.num_leaves; ++i) f.push_back(kActNames[rows >= 0 && rows <= kUrtqMBlas ? kActA16 : act_[i]]);
    return f;
}

// Leaves first .. first + count - 1 of `whole` as an A16 plan that writes its columns of the whole output rows
Urtq1LinearPlan::Urtq1LinearPlan(const Urtq1LinearPlan& whole, int first, int count) : v2_(whole.v2_), shape_(whole.shape_), device_(whole.device_),
    num_sms_(whole.num_sms_), target_(whole.target_), slots_(whole.slots_), stride_(whole.stride_),
    split_tile_cols_(urtq_tile_cols(whole.shape_))
{
    int row[kUrtqMaxLeaves] = {-1, -1, -1, -1}, tile = 0;
    shape_.num_leaves = count; shape_.num_su = 0;
    for (int i = 0; i < count; ++i)
    {
        UrtqLeaf& L = leaf_[i] = whole.leaf_[first + i];
        shape_.n[i] = whole.shape_.n[first + i]; shape_.k4[i] = whole.shape_.k4[first + i];
        if (row[L.su_idx] < 0) row[L.su_idx] = shape_.num_su++;
        L.su_idx = row[L.su_idx]; L.group_begin = total_groups_;
        tile_leaf_[i] = L;
        tile_leaf_[i].group_begin = tile;
        k4_max_ = shape_.k4[i] > k4_max_ ? static_cast<int>(shape_.k4[i]) : k4_max_;
        total_groups_ += static_cast<int>(urtq_cdiv(L.n, kUrtqGroupCols));
        tile += static_cast<int>(urtq_cdiv(L.n, kUrtqTileBN));
    }
    for (int i = count; i < kUrtqMaxLeaves; ++i) { leaf_[i] = leaf_[0]; tile_leaf_[i] = tile_leaf_[0]; }
    if ((k4_max_ <= 16) != (whole.k4_max_ <= 16))
        slots_ = urtq_query_slots(num_sms_, target_, k4_max_ <= 16);
}

void Urtq1LinearPlan::set_modes(const std::vector<std::string>& act)
{
    const int J = shape_.num_leaves;
    TORCH_CHECK(act.empty() || act.size() == static_cast<size_t>(J), "Urtq1LinearPlan: give one act per leaf");
    TORCH_CHECK(!grouped_ || std::all_of(act.begin(), act.end(), [] (const std::string& a) { return a == kActNames[kActA16]; }),
                "Urtq1LinearPlan: a grouped plan runs A16");
    bool low = false;
    for (int i = 0; i < J && !act.empty(); ++i)
    {
        const int mode = static_cast<int>(std::find(kActNames, kActNames + kActModes, act[i]) - kActNames);
        TORCH_CHECK(mode < kActModes, "Urtq1LinearPlan: unknown activation format ", act[i]);
        act_[i] = urtq_has_act(target_, mode) && shape_.K <= kUrtqDenseMaxK ? mode : kActA16;
        if (act_[i] == kActA16) continue;
        low = true;
        int e = 0;
        const double top = su_[i].to(at::kFloat).abs().max().item<double>();
        const double m = std::frexp(top * 1.5068359375, &e);
        // NVFP4 folds su into the weights: |C su| 2^-el <= 256, |C| <= 1.5068
        leaf_exp_[i] = act_[i] == kActFp8 ? -6 : act_[i] == kActNvfp4 && top > 0.0 ? (m == 0.5 ? e - 1 : e) - 8 : 0;
        TORCH_CHECK(std::isfinite(top) && leaf_exp_[i] > -150 && leaf_exp_[i] < 127, "Urtq1LinearPlan: su of leaf ", i, " is not finite or out of range");
    }
    if (!low) return;
    bool a16[kUrtqMaxLeaves] = {};                                     // leaves of a shared-su span that holds an A16 leaf
    for (int i = 0; i < J; ++i)
    {
        if (act_[i] != kActA16) continue;
        a16[i] = true;
        for (int j = i; j > 0 && leaf_[j - 1].su_idx == leaf_[i].su_idx; --j) a16[j - 1] = true;
        for (int j = i; j + 1 < J && leaf_[j + 1].su_idx == leaf_[i].su_idx; ++j) a16[j + 1] = true;
    }
    for (int i = 0; i < J; ++i)
        if (a16[i])
        {
            if (i == 0 || !a16[i - 1]) runs_.push_back(Run{{}, kActA16, {}});
            runs_.back().leaves.push_back(i);
        }
    for (int i = 0; i < J; ++i)                                // one activation pass, weight pass and GEMM per low-bit format
    {
        if (act_[i] == kActA16) continue;
        Run* r = nullptr;
        for (Run& o : runs_) if (o.mode == act_[i]) r = &o;
        if (!r) { runs_.push_back(Run{{}, act_[i], {}}); r = &runs_.back(); }
        r->leaves.push_back(i);
    }
    for (Run& r : runs_)
        if (r.mode == kActA16) r.a16.push_back(Urtq1LinearPlan(*this, r.leaves.front(), static_cast<int>(r.leaves.size())));
#if !PQX_HIP
    URTQ_CUDA(cudaFuncSetAttribute(urtq_act_gemm<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, UrtqActTile<1>::SMEM));
    URTQ_CUDA(cudaFuncSetAttribute(urtq_act_gemm<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, UrtqActTile<2>::SMEM));
    URTQ_CUDA(cudaFuncSetAttribute(urtq_act_gemm<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, UrtqActTile<3>::SMEM));
#endif
}

void Urtq1LinearPlan::run_low(const Run& r, const Call& c, uint8_t* wb, const UrtqActLayout& l) const
{
    const char* who = "Urtq1LinearPlan.run_into";
    UrtqActParams p{};
    p.num_leaves = static_cast<int>(r.leaves.size());
    for (int i = 0; i < p.num_leaves; ++i)
    {
        UrtqLeaf& L = p.leaf[i] = leaf_[r.leaves[i]];
        p.leaf_exp[i] = leaf_exp_[r.leaves[i]];
        L.su_idx = l.su[i];
        L.group_begin = l.tile[i];
    }
    p.tiles_n = l.tiles_n;
    p.num_a = l.num_a;
    p.x = c.p.x; p.x_bf16 = c.p.x_bf16; p.bias = c.p.bias; p.out = c.p.out; p.out_fmt = c.p.out_fmt; p.n_total = c.p.n_total;
    p.m = c.p.m; p.k = c.p.k; p.ld = l.ld;
    p.row_exp = reinterpret_cast<int32_t*>(wb); p.a = wb + l.a; p.w = wb + l.w; p.sa = wb + l.sa; p.sw = wb + l.sw;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = urtq_stream(device_);
    if (urtq_act_is_int(r.mode))
    {
        p.sa_exp = reinterpret_cast<int16_t*>(wb + l.sa_exp);
        p.wide_flag = reinterpret_cast<uint32_t*>(wb + l.wide_flag);
#if PQX_HIP
        URTQ_CUDA(hipMemsetAsync(p.wide_flag, 0, sizeof(uint32_t), st));
#else
        URTQ_CUDA(cudaMemsetAsync(p.wide_flag, 0, sizeof(uint32_t), st));
#endif
    }
    const unsigned rows = static_cast<unsigned>(urtq_grid1d(static_cast<int64_t>(p.num_a) * p.m));
    const unsigned decodes = static_cast<unsigned>(urtq_grid1d(static_cast<int64_t>(p.tiles_n) * (kActTile / 16) * urtq_cdiv(l.ld / 16, 16)));
    const unsigned fixups = static_cast<unsigned>(urtq_grid1d(static_cast<int64_t>(p.num_leaves) * p.m));
    const auto launch = [&](auto m)
    {
        constexpr int SLOT = decltype(m)::value, MODE = urtq_act_kernel_mode(SLOT, PQX_HIP != 0);
        using G = UrtqActTile<SLOT>;
        const auto weights_fn = urtq_act_weights<SLOT>, rows_fn = urtq_act_rows<SLOT>, gemm_fn = urtq_act_gemm<SLOT>;
        weights_fn<<<decodes, kUrtqThreads, 0, st>>>(p); urtq_launched(who);
        rows_fn<<<rows, kUrtqThreads, 0, st>>>(p); urtq_launched(who);
        gemm_fn<<<static_cast<unsigned>(l.grid), G::THR, G::SMEM, st>>>(p);
        if constexpr (urtq_act_is_int(MODE))
        {
            urtq_launched(who);
            urtq_act_wide_fixup<<<fixups, kUrtqThreads, 0, st>>>(p, MODE == kActInt4 ? 1 : 0);
        }
    };
    if (r.mode == kActFp8) launch(std::integral_constant<int, 1>{});
    else if (r.mode == kActInt8) launch(std::integral_constant<int, 2>{});
    else launch(std::integral_constant<int, 3>{});
    urtq_launched(who);
}

void Urtq1LinearPlan::columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                                   const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Urtq1LinearPlan.columns_into";
    TORCH_CHECK(!grouped_, who, ": not supported on a grouped plan");
    TORCH_CHECK(shape_.num_leaves == 1, who, ": needs a single-leaf plan");
    TORCH_CHECK(ids.defined() && (ids.dim() == 1 || ids.dim() == 2), who, ": ids must be I32 [S] or [M, S]");
    const int64_t S = ids.size(-1);
    TORCH_CHECK(S <= kUrtqI32Max, who, ": S must fit int32");
    Call c;
    prepare(c, x, out, bias, S);
    if (ids.dim() == 1) check_tensor(ids, "ids", {at::kInt}, {S}, device_);
    else check_tensor(ids, "ids", {at::kInt}, {c.M, S}, device_);
    if (work.defined() && work.numel()) check_tensor(work, "work", {at::kByte}, {-1}, device_, kUrtqWorkAlign);
    if (c.M == 0 || S == 0) return;
    c.read[c.nr++] = span_of(ids, "ids");
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};
    check_disjoint(w, 2, c.read, c.nr, who);
    UrtqColumnsParams q{leaf_[0], c.p.x, ids.data_ptr<int32_t>(), c.p.bias, c.p.out, c.M, S, 0, c.p.k, ids.dim() == 2,
                        c.p.x_bf16, c.p.out_fmt};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const int64_t total = c.M * S, per = kUrtqGrid1D * kUrtqWarps;   // warps per launch
    for (q.w0 = 0; q.w0 < total; q.w0 += per)
    {
        const int64_t n = total - q.w0 < per ? total - q.w0 : per;
        urtq_columns<<<static_cast<unsigned>(urtq_cdiv(n, kUrtqWarps)), kUrtqThreads, 0, urtq_stream(device_)>>>(q);
        urtq_launched(who);
    }
}

std::vector<at::Tensor> Urtq1LinearPlan::resident_tensors() const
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

std::map<std::string, int64_t> Urtq1LinearPlan::info() const
{
    std::map<std::string, int64_t> d = {{"abi", v2_ ? 2 : kUrtq1AbiVersion}, {"target", target_}, {"m_gemv", kUrtqMGemv}, {"lut", 0},
        {"group_cols", kUrtqGroupCols}, {"tile_cols", kUrtqTileBN}, {"tile_last_m", urtq_tile_last_m(target_, shape_.K)},
        {"num_leaves", shape_.num_leaves}, {"k", shape_.K}, {"n_total", urtq_total_n(shape_)}, {"num_su", shape_.num_su},
        {"num_sms", num_sms_}, {"device", device_}, {"total_groups", total_groups_},
        {"slots_gemv_r1", slots_.gemv[0]}, {"slots_gemv_r8", slots_.gemv[3]}, {"slots_mma_small", slots_.small}, {"sms", slots_.sms}};
    for (int i = 0; i < shape_.num_leaves; ++i) d["scale_bf16_" + std::to_string(i)] = leaf_[i].scale_bf16;
    for (const int64_t m : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512})     // the split factor of each route at sample row counts
    {
        UrtqLayout l;
        if (urtq_layout(shape_, m, slots_, l) == nullptr) d[(m <= kUrtqMGemv ? "ksplit_m" : "mma_ksplit_m") + std::to_string(m)] = l.ksplit;
    }
    return d;
}

// ---------------------------------------------------------------- Urtq1MoePlan
Urtq1MoePlan::Urtq1MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                           const std::vector<int64_t>& codec, const std::vector<int64_t>& k2, const std::vector<int64_t>& rotation,
                           const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit,
                           bool reference, bool round_expert_bf16)
    : Urtq1MoePlan(false, trellises, su, sv, codec, k2, rotation, g2l, H, I, topk, activation, limit, reference, round_expert_bf16) {}

Urtq1MoePlan::Urtq1MoePlan(bool v2, const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                           const std::vector<int64_t>& codec, const std::vector<int64_t>& rates, const std::vector<int64_t>& rotation,
                           const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit,
                           bool reference, bool round_expert_bf16)
    : v2_(v2)
{
    const char* who = v2 ? "Urtq1MoePlanV2" : "Urtq1MoePlan";
    TORCH_CHECK(activation == "silu" || activation == "gelu_tanh" || activation == "relu2_no_mul", who,
                ": activation must be silu, gelu_tanh or relu2_no_mul");
    act_ = activation == "silu" ? kUrtqActSilu : activation == "gelu_tanh" ? kUrtqActGeluTanh : kUrtqActRelu2;
    const float lf = static_cast<float>(limit);                          // the FP32 value the kernels use
    TORCH_CHECK(std::isfinite(limit) && std::isfinite(lf) && lf >= 0.0f && (act_ == kUrtqActSilu || lf == 0.0f), who,
                ": limit must be 0, or a finite positive FP32 value with silu");
    limit_ = lf;
    const char* bad = urtq_moe_reference(reference, round_expert_bf16, act_ == kUrtqActSilu, reference_);
    TORCH_CHECK(bad == nullptr, who, ": ", bad);
    R_ = act_ == kUrtqActRelu2 ? 2 : 3;
    const size_t n = trellises.size();
    TORCH_CHECK(n > 0 && n % R_ == 0 && su.size() == n && sv.size() == n && codec.size() == n && rates.size() == n &&
                rotation.size() == n, who, ": give E * R (trellis, su, sv, codec, rate, rotation) entries, R = ", R_);
    E_ = static_cast<int64_t>(n) / R_;
    bad = urtq_moe_dimensions({H, I, topk, E_, 0, R_, 0, reference});
    TORCH_CHECK(bad == nullptr, who, ": ", bad);
    H_ = H; I_ = I; topk_ = topk; Ia_ = urtq_moe_pad(I);
    for (size_t i = 0; i < n; ++i)
    {
        const int q = checked_k4(trellises[i], rates[i], v2, codec[i], who);
        if (q > k4_max_) k4_max_ = q;
    }
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellises must be device tensors");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    check_native(device_, who);
    check_g2l(g2l, E_, false, device_, who);
    std::vector<UrtqMoeEntry> entries(n);
    using Key = std::array<int64_t, 18>;            // the role tuples (codec, rate, rotation, scale dtype, Kp, Np), R <= 3
    std::vector<Key> keys(E_, Key{});
    for (size_t i = 0; i < n; ++i)
    {
        const int64_t role = static_cast<int64_t>(i) % R_, e = static_cast<int64_t>(i) / R_;
        const bool down = role == R_ - 1, urtq = codec[i] == 1;
        TORCH_CHECK(codec[i] == 0 || codec[i] == 1, who, ": codec must be 1 (urtq1) or 0 (legacy mul1 / rtq1)");
        staged_ = staged_ && urtq;
        const int64_t q = v2 ? rates[i] : 2 * rates[i];
        TORCH_CHECK(rotation[i] >= 0 && rotation[i] <= (urtq ? 0 : 3), who,
                    ": entry ", i, ": rotation 0 for urtq1 and 0..3 for legacy");
        const int64_t K = down ? I : H, N = down ? H : I;
        const int64_t Kp = urtq ? K : urtq_moe_pad(K), Np = urtq ? N : urtq_moe_pad(N);
        TORCH_CHECK(!urtq || (K % 16 == 0 && N % 16 == 0), who, ": urtq1 experts need H and I to be multiples of 16");
        TORCH_CHECK(Kp / 16 <= kUrtqI32Max / (Np / 16) / (2 * q), who, ": a trellis word count must fit int32");
        const auto sdt = su[i].defined() ? su[i].scalar_type() : at::kHalf;
        TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16, who, ": su and sv must be F16 or BF16");
        check_tensor(trellises[i], "trellis", {at::kShort}, {Kp / 16, Np / 16, 4 * q}, device_);
        check_tensor(su[i], "su", {sdt}, {Kp}, device_);
        check_tensor(sv[i], "sv", {sdt}, {Np}, device_);
        entries[i] = UrtqMoeEntry{reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                                  reinterpret_cast<const uint16_t*>(su[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv[i].data_ptr()),
                                  static_cast<int>(rates[i]), static_cast<int>(codec[i]), static_cast<int>(rotation[i]), static_cast<int>(Kp),
                                  static_cast<int>(Np), sdt == at::kBFloat16};
        const int64_t f[6] = {codec[i], rates[i], rotation[i], sdt == at::kBFloat16, Kp, Np};
        std::copy(f, f + 6, keys[e].begin() + 6 * role);
        for (const at::Tensor* t : {&trellises[i], &su[i], &sv[i]}) kept_.add(*t, "plane");
    }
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
    const int64_t cols = staged_ ? 64 : kUrtqMoeCols;
    TORCH_CHECK(Ia_ / cols <= kUrtqGrid1D && urtq_cdiv(H_, cols) <= kUrtqGrid1D,
                who, ": MoE column grid exceeds one launch");
    std::vector<int32_t> order(E_);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&] (int32_t a, int32_t b) { return keys[a] < keys[b]; });
    const int64_t bytes = 48 * E_ * R_ + 4 * E_;                         // exact: the frozen device table size (no padding)
    at::Tensor host = at::empty({bytes}, at::TensorOptions().dtype(at::kByte));
    std::memcpy(host.data_ptr(), entries.data(), 48 * E_ * R_);
    std::memcpy(static_cast<uint8_t*>(host.data_ptr()) + 48 * E_ * R_, order.data(), 4 * E_);
    table_ = owned(host.to(trellises[0].device()));
    g2l_ = g2l.detach();
    kept_.add(g2l_, "g2l");
    kept_.add(table_, "table");
    kept_.seal(who);
}

int64_t Urtq1MoePlan::workspace_bytes(int64_t rows) const
{
    const char* why;
    const int64_t bytes = urtq_moe_workspace_bytes(moe_shape(), rows, &why);
    TORCH_CHECK(why == nullptr, "Urtq1MoePlan.workspace_bytes: ", why);
    return bytes;
}

void Urtq1MoePlan::run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& out,
                            const at::Tensor& work) const
{
    const char* who = "Urtq1MoePlan.run_into";
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, H_}, device_);
    const int64_t M = x.size(0);
    check_tensor(ids, "ids", {at::kInt, at::kLong}, {M, topk_}, device_);
    check_tensor(weights, "weights", {at::kHalf, at::kBFloat16, at::kFloat}, {M, topk_}, device_);
    check_tensor(out, "out", {reference_ == kUrtqMoePartialF32 ? at::kFloat : x.scalar_type(), at::kFloat}, {M, H_}, device_);
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kUrtqWorkAlign);
    if (M == 0) return;
    UrtqMoeLayout l;
    const char* why = urtq_moe_choose_pass(moe_shape(), M, work.numel(), l);
    TORCH_CHECK(why == nullptr, who, ": ", why, " (work has ", work.numel(), " bytes, the call needs ", l.total, ")");
    const bool h16 = l.h16;
    const int64_t pass_rows = l.pass;
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};
    const PqxEpiSpan r[3] = {span_of(x, "x"), span_of(ids, "ids"), span_of(weights, "weights")};
    check_disjoint(w, 2, r, 3, who);
    kept_.check(w, 2, who);
    uint8_t* wb = work.data_ptr<uint8_t>();
    const uint8_t* t = table_.data_ptr<uint8_t>();
    UrtqMoeParams p{reinterpret_cast<const UrtqMoeEntry*>(t), reinterpret_cast<const int32_t*>(t + 48 * E_ * R_),
                    g2l_.data_ptr<int64_t>(), x.data_ptr(), ids.data_ptr(), weights.data_ptr(), out.data_ptr(),
                    reinterpret_cast<int32_t*>(wb + l.off), reinterpret_cast<int32_t*>(wb + l.sorted), reinterpret_cast<float*>(wb + l.act),
                    reinterpret_cast<float*>(wb + l.y), reinterpret_cast<int32_t*>(wb + l.ex),
                    nullptr, g2l_.numel(), 0,
                    static_cast<int>(M), static_cast<int>(H_), static_cast<int>(I_), static_cast<int>(Ia_), static_cast<int>(topk_),
                    static_cast<int>(E_), static_cast<int>(R_), x.scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
                    weights.scalar_type() == at::kFloat ? 2 : weights.scalar_type() == at::kBFloat16 ? 1 : 0, act_, 0,
                    static_cast<int>(urtq_moe_pad(H_)), limit_, staged_, shared_su_mode_, 0, reference_, v2_ ? 1 : 2,
                    out.scalar_type() == at::kFloat ? kUrtqOutF32 : x.scalar_type() == at::kBFloat16 ? kUrtqOutBF16 : kUrtqOutF16};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = urtq_stream(device_);
    const int64_t cols = staged_ ? 64 : kUrtqMoeCols;                  // decode column group (the H16 MMA: 128)
    const unsigned g_gu = static_cast<unsigned>(Ia_ / cols), g_dn = static_cast<unsigned>(urtq_cdiv(H_, cols));
    const unsigned m_gu = static_cast<unsigned>(Ia_ / 128), m_dn = static_cast<unsigned>(urtq_cdiv(H_, 128));
    const int64_t route_per = (E_ + 31) / 32;
    const unsigned route_blocks = static_cast<unsigned>((E_ + route_per - 1) / route_per);
    const char* x0 = static_cast<const char*>(x.data_ptr());
    const char* i0 = static_cast<const char*>(ids.data_ptr());
    const char* w0 = static_cast<const char*>(weights.data_ptr());
    char* o0 = static_cast<char*>(out.data_ptr());
    const bool staged_lo = staged_ && k4_max_ <= 16;
    using MoeKernel = void (*)(UrtqMoeParams);
    for (int64_t m0 = 0; m0 < M; m0 += pass_rows)                      // passes of at most pass_rows rows
    {
        const int64_t rows = M - m0 < pass_rows ? M - m0 : pass_rows, S = rows * topk_;
        // Direct slot mapping skips urtq_moe_route and urtq_moe_find at M == 1 and sparse small-M decode.
        // On HIP (RDNA4), keep 4 * S == E routed (e.g. M == 8 on E=256 topk=8) so popular experts share weight reads.
        // Fused direct-slot down + reduce wins on M >= 2 on CUDA (M == 1 prefers 256 contiguous blocks on cold DRAM)
        // and on all direct_decode rows (M >= 1) on HIP (exact wave fill on 32 WGPs + higher reduce launch cost).
        const bool direct_decode = !h16 && (rows == 1 || (rows <= kUrtqMGemv && (PQX_HIP ? 4 * S < E_ : 4 * S <= E_)));
        const bool fused_down = direct_decode && staged_lo && (PQX_HIP || rows >= 2) && (H_ / 16 <= kUrtqGrid1D);
        const int64_t chunks = direct_decode ? S
                                             : urtq_cdiv(S, h16 ? kUrtqMoeMmaRows : kUrtqMoeRows) + (S < E_ ? S : E_);
        p.x = x0 + m0 * H_ * x.element_size();
        p.ids = i0 + m0 * topk_ * ids.element_size();
        p.weights = w0 + m0 * topk_ * weights.element_size();
        p.out = o0 + m0 * H_ * out.element_size();
        p.m = static_cast<int>(rows);
        p.direct_slots = direct_decode ? 1 : 0;
        if (!direct_decode)
        {
            urtq_moe_route<<<route_blocks, kUrtqThreads, 0, st>>>(p);
            urtq_launched(who);
        }
        for (int stage = 0; stage < 2; ++stage)
        {
            if (stage == 1 && fused_down)
            {
                const dim3 fgrid(static_cast<unsigned>(H_ / 16), static_cast<unsigned>(rows));
                urtq_moe_down_reduce_lo_r1<<<fgrid, kUrtqThreads, 0, st>>>(p);
                urtq_launched(who);
                break;
            }
            if (h16)
            {
                p.stage = stage;
                p.a16 = reinterpret_cast<uint16_t*>(wb + (stage ? l.a16 : l.y));
                const unsigned rx = static_cast<unsigned>(stage == 0 && shared_su_mode_ == 2 ? rows : S);
                const unsigned ry = stage ? 1u : (shared_su_mode_ == 0 ? static_cast<unsigned>(R_ - 1) : 1u);
                urtq_moe_rowexp<<<dim3(rx, ry), kUrtqThreads, 0, st>>>(p);
                urtq_launched(who);
            }
            const MoeKernel dec_gu = staged_lo ? (direct_decode ? urtq_moe_gu_lo_r1 : urtq_moe_gu_lo) : urtq_moe_gu;
            const MoeKernel dec_dn = staged_lo ? (direct_decode ? urtq_moe_down_lo_r1 : urtq_moe_down_lo) : urtq_moe_down;
            const MoeKernel role = stage ? (h16 ? urtq_moe_down_mma : dec_dn) : (h16 ? urtq_moe_gu_mma : dec_gu);
            for (p.chunk_base = 0; p.chunk_base < chunks; p.chunk_base += kUrtqGridY)   // grid.y parts (static count)
            {
                const dim3 grid(h16 ? (stage ? m_dn : m_gu) : (stage ? g_dn : g_gu),
                                static_cast<unsigned>(chunks - p.chunk_base < kUrtqGridY ? chunks - p.chunk_base : kUrtqGridY));
                role<<<grid, kUrtqThreads, 0, st>>>(p);
                urtq_launched(who);
            }
        }
        if (!fused_down)
        {
            const dim3 rgrid(static_cast<unsigned>(urtq_grid1d(urtq_cdiv(H_, kUrtqMoeReduceThreads))), static_cast<unsigned>(rows));
            urtq_moe_reduce<<<rgrid, kUrtqMoeReduceThreads, 0, st>>>(p);
            urtq_launched(who);
        }
    }
}

// ---------------------------------------------------------------- Mxfp4MoePlan
Mxfp4MoePlan::Mxfp4MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& planes, const at::Tensor& g2l, int64_t H,
                           int64_t I, int64_t topk, double limit, bool round_expert_bf16)
    : H_(H), I_(I), topk_(topk), E_(static_cast<int64_t>(trellises.size()) / 3), limit_(static_cast<float>(limit)), round_(round_expert_bf16)
{
    const char* who = "Mxfp4MoePlan";
    TORCH_CHECK(E_ >= 1 && E_ <= 1024 && trellises.size() % 3 == 0 && planes.size() == trellises.size(), who,
                ": give (w1, w3, w2) of 1 to 1024 local experts, each with a trellis and a plane");
    TORCH_CHECK(H > 0 && I > 0 && H % 32 == 0 && I % 32 == 0 && H <= kUrtqI32Max && I <= kUrtqI32Max, who, ": H and I must be positive multiples of 32");
    TORCH_CHECK(mx4::one_launch(mx4::linear_blocks(H > I ? H : I), kMxThreads), who, ": H or I exceeds one launch");
    TORCH_CHECK(topk >= 1 && topk <= 32, who, ": topk must be in [1, 32]");
    TORCH_CHECK(limit >= 0 && std::isfinite(limit_) && (limit_ > 0) == (limit > 0), who, ": limit must be 0 (no clamp) or a positive finite FP32 value");
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellises must be device tensors");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    check_native(device_, who);
    check_g2l(g2l, E_, true, device_, who);
    std::vector<at::Tensor> kept(planes.size());
    const at::Tensor host = at::empty({static_cast<int64_t>(sizeof(MxMoeEntry)) * 3 * E_}, at::TensorOptions().dtype(at::kByte));
    auto* entries = reinterpret_cast<MxMoeEntry*>(host.data_ptr());
    for (size_t i = 0; i < trellises.size(); ++i)
    {
        const bool down = i % 3 == 2;
        entries[i] = mx_matrix(trellises[i], planes[i], down ? H : I, down ? I : H, device_, kept[i]);
    }
    g2l_ = owned(g2l.clone());                                           // g2l may be a view of more memory than its 8 bytes for each global id
    table_ = owned(host.to(trellises[0].device()));
    for (const at::Tensor& t : trellises) kept_.add(t, "trellis");
    for (const at::Tensor& t : kept) kept_.add(t, "plane");
    kept_.add(g2l_, "g2l");
    kept_.add(table_, "table");
    kept_.seal(who);
}

int64_t Mxfp4MoePlan::workspace_bytes(int64_t rows) const
{
    TORCH_CHECK(rows >= 0, "Mxfp4MoePlan.workspace_bytes: rows must be >= 0");
    return mx4::pass(rows, topk_, E_, I_).bytes;
}

void Mxfp4MoePlan::run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& terms,
                            const at::Tensor& work) const
{
    const char* who = "Mxfp4MoePlan.run_into";
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, H_}, device_);
    const int64_t M = x.size(0);
    check_tensor(ids, "ids", {at::kInt, at::kLong}, {M, topk_}, device_);
    check_tensor(weights, "weights", {at::kHalf, at::kBFloat16, at::kFloat}, {M, topk_}, device_);
    check_tensor(terms, "terms", {at::kFloat}, {M * topk_, H_}, device_);
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kUrtqWorkAlign);
    TORCH_CHECK(work.numel() >= workspace_bytes(M), who, ": work has ", work.numel(), " bytes, the call needs ", workspace_bytes(M));
    if (M == 0) return;
    const PqxEpiSpan w[2] = {span_of(terms, "terms"), span_of(work, "work")};
    const PqxEpiSpan r[3] = {span_of(x, "x"), span_of(ids, "ids"), span_of(weights, "weights")};
    check_disjoint(w, 2, r, 3, who);
    kept_.check(w, 2, who);
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = urtq_stream(device_);
    const unsigned groups_i = static_cast<unsigned>(mx4::linear_blocks(I_)), groups_h = static_cast<unsigned>(mx4::linear_blocks(H_));
    for (int64_t m0 = 0; m0 < M; m0 += mx4::pass_rows)
    {
        const int64_t rows = M - m0 < mx4::pass_rows ? M - m0 : mx4::pass_rows;
        const mx4::Pass pass = mx4::pass(rows, topk_, E_, I_);
        // Few slots rarely share an expert. Then a block for each slot costs less than the route and its chunks.
        const bool direct = rows == 1 || 4 * pass.slots <= E_;
        MxMoeParams p{};
        p.table = reinterpret_cast<const MxMoeEntry*>(table_.data_ptr());
        p.g2l = g2l_.data_ptr<int64_t>();
        p.x = static_cast<const char*>(x.data_ptr()) + m0 * H_ * x.element_size();
        p.ids = static_cast<const char*>(ids.data_ptr()) + m0 * topk_ * ids.element_size();
        p.weights = static_cast<const char*>(weights.data_ptr()) + m0 * topk_ * weights.element_size();
        p.terms = terms.data_ptr<float>() + m0 * topk_ * H_;
        p.sorted = reinterpret_cast<int32_t*>(work.data_ptr<uint8_t>());
        p.mid = reinterpret_cast<uint16_t*>(work.data_ptr<uint8_t>() + pass.mid);
        p.e_global = g2l_.numel();
        p.m = static_cast<int>(rows);
        p.h = static_cast<int>(H_);
        p.i = static_cast<int>(I_);
        p.topk = static_cast<int>(topk_);
        p.e = static_cast<int>(E_);
        p.chunks = static_cast<int>(direct ? pass.slots : pass.chunks);
        p.x_bf16 = x.scalar_type() == at::kBFloat16;
        p.ids_i64 = ids.scalar_type() == at::kLong;
        p.w_fmt = weights.scalar_type() == at::kFloat ? 2 : weights.scalar_type() == at::kBFloat16;
        p.reference = round_ ? kUrtqMoeExpertBf16 : kUrtqMoePartialF32;
        p.limit = limit_;
        if (!direct)
        {
            const unsigned route = static_cast<unsigned>(urtq_cdiv(E_, urtq_cdiv(E_, 32)));
            mx_moe_route<<<route, kUrtqThreads, 0, st>>>(p);
            urtq_launched(who);
        }
        const auto gu = direct ? mx_moe_gu<kMxRows> : mx_moe_gu<kMxMoeRows>, down = direct ? mx_moe_down<kMxRows> : mx_moe_down<kMxMoeRows>;
        gu<<<dim3(groups_i, static_cast<unsigned>(p.chunks)), kMxThreads, 0, st>>>(p);
        urtq_launched(who);
        down<<<dim3(groups_h, static_cast<unsigned>(p.chunks)), kMxThreads, 0, st>>>(p);
        urtq_launched(who);
    }
}
