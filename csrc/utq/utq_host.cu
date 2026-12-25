// SPDX-License-Identifier: MIT
// Utq1LinearPlan: validation, workspace layout and launch policy of the UTQ serving kernels (pqx_ext._utq).
// Every call runs on the current stream of the plan device, allocates nothing and never synchronizes.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>
#include "utq/utq_plan.h"
#include "utq/utq_target.h"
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
#include "utq/utq_act.cuh"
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
static const UtqKernel kUtqTileKernels[kUtqTiles] = {utq_tile_x, utq_tile_s, utq_tile_m, utq_tile_l};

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
    hipStream_t tune_st = nullptr;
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
// Times up to 10 heuristic candidates per unique (n_strip, m_strip, k) and device using an RAII temporary buffer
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

    const int lda = static_cast<int>(utq_lda(k));
    UtqHipBlasLtEntry e{};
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
        const size_t w_b = static_cast<size_t>(utq_align(static_cast<int64_t>(n_strip) * lda * 2));
        const size_t a_b = static_cast<size_t>(utq_align(static_cast<int64_t>(m_strip) * lda * 2));
        const size_t c_b = static_cast<size_t>(utq_align(static_cast<int64_t>(m_strip) * n_strip * 4));
        const size_t ws_b = static_cast<size_t>(kUtqBlasWsBytes);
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
    // Opt in the dynamic shared memory of the fused tiles, the prefill GEMM and the large-K single-pass row_exp once outside capture.
    for (int t = 0; t < kUtqTiles; ++t)
        UTQ_CUDA(cudaFuncSetAttribute(kUtqTileKernels[t], cudaFuncAttributeMaxDynamicSharedMemorySize, utq_tile_smem(t, 16)));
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
    slot.tune_st = g.st;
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
    const int lda = static_cast<int>(utq_lda(k));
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

int utq_is_hip() { return PQX_HIP; }

std::string utq1_target(int64_t device) { return utq_native_target(device, reinterpret_cast<const void*>(&utq_codeword)); }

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

static UtqSlots utq_query_slots(int num_sms, int target, bool lo_gemv)
{
    UtqSlots slots;
    slots.sms = num_sms;
    slots.target = target;
    const int occ_cap = utq_split_model(target).occ_cap;
    const UtqKernel kernels[5] = {
        lo_gemv ? utq_gemv_lo_r1 : utq_gemv_r1,
        lo_gemv ? utq_gemv_lo_r2 : utq_gemv_r2,
        lo_gemv ? utq_gemv_lo_r4 : utq_gemv_r4,
        lo_gemv ? utq_gemv_lo_r8 : utq_gemv_r8,
        utq_mma_small,
    };
    for (int i = 0; i < 5; ++i)                                       // effective concurrent blocks for split-K
    {
        int occ = 0;
        UTQ_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, kernels[i], kUtqThreads, 0));
        int eff = occ > 0 ? occ : 1;
        if (eff > occ_cap) eff = occ_cap;
        (i < 4 ? slots.gemv[i] : slots.small) = static_cast<int64_t>(num_sms) * eff;
    }
    return slots;
}

Utq1LinearPlan::Utq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                                 const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2, const std::vector<std::string>& act)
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
    shape_.num_leaves = static_cast<int>(J);
    shape_.K = su[0].defined() ? su[0].numel() : 0;
    for (size_t i = 0; i < J; ++i)
    {
        shape_.k2[i] = k2[i];
        shape_.n[i] = sv[i].defined() ? sv[i].numel() : 0;
    }
    const char* why = utq_check_shape(shape_);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    for (size_t i = 0; i < J; ++i)
        k2_max_ = k2[i] > k2_max_ ? static_cast<int>(k2[i]) : k2_max_;
    slots_ = utq_query_slots(num_sms_, target_, k2_max_ <= 8);
    int rep[kUtqMaxLeaves] = {}, row[kUtqMaxLeaves] = {}, distinct = 0, group = 0, tile = 0, col = 0;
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
        tile_leaf_[i] = leaf_[i];
        tile_leaf_[i].group_begin = tile;
        group += static_cast<int>(utq_cdiv(N, kUtqGroupCols));
        tile += static_cast<int>(utq_cdiv(N, kUtqTileBN));
        col += static_cast<int>(N);
        planes_[3 * i] = span_of(trellises[i], "trellis");
        planes_[3 * i + 1] = span_of(su[i], "su");
        planes_[3 * i + 2] = span_of(sv[i], "sv");
    }
    for (size_t i = J; i < kUtqMaxLeaves; ++i) { leaf_[i] = leaf_[0]; tile_leaf_[i] = tile_leaf_[0]; }
    shape_.num_su = distinct;
    total_groups_ = group;
    stride_ = col;
    trellises_ = trellises;
    su_ = su;
    sv_ = sv;
    set_modes(act);
#if PQX_HIP
    if (shape_.K <= kUtqDenseMaxK)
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
                utq_dense_strips(ms_probe[pi], shape_.K, n_span, ns, ms);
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
    int64_t b = utq_workspace_bytes(shape_, runs_.empty() || rows <= kUtqMBlas ? rows : kUtqMBlas, slots_, &why, split_tile_cols_);
    TORCH_CHECK(why == nullptr, "Utq1LinearPlan.workspace_bytes: ", why);
    if (rows > kUtqMBlas)
        for (const Run& r : runs_)
        {
            const int64_t n = r.mode == kActA16 ? r.a16[0].workspace_bytes(rows, -1) : low_bytes(r, rows);
            b = n > b ? n : b;
        }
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
    p.lda = static_cast<int>(utq_lda(shape_.K));
    p.num_leaves = shape_.num_leaves;
    p.num_su = shape_.num_su;
    p.ksplit = 1;
    p.x_bf16 = x.scalar_type() == at::kBFloat16;
    p.out_fmt = out.scalar_type() == at::kFloat ? kUtqOutF32 : p.x_bf16 ? kUtqOutBF16 : kUtqOutF16;
    p.n_total = static_cast<int>(stride_);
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
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};   // the whole workspace is a written span
    check_disjoint(w, 2, c.read, c.nr, who);
    uint8_t* wb = work.data_ptr<uint8_t>();
    // Every size is checked before the first launch. Few rows stay at A16: it is the fastest route there, and the finest
    const bool mixed = !runs_.empty() && c.M > kUtqMBlas;
    UtqLayout l[kUtqMaxLeaves];
    for (size_t i = 0; i < (mixed ? runs_.size() : 1); ++i)
    {
        const Utq1LinearPlan* a16 = !mixed ? this : runs_[i].mode == kActA16 ? &runs_[i].a16[0] : nullptr;
        const char* why = a16 ? utq_layout(a16->shape_, c.M, a16->slots_, l[i], a16->split_tile_cols_) : nullptr;
        TORCH_CHECK(why == nullptr, who, ": ", why);
        const int64_t need = a16 ? l[i].total : low_bytes(runs_[i], c.M);
        TORCH_CHECK(work.numel() >= need, who, ": work has ", work.numel(), " bytes, the call needs ", need);
    }
    if (!mixed) return run_a16(c, wb, l[0]);
    for (size_t i = 0; i < runs_.size(); ++i)                          // one after the other: they share the workspace
        if (runs_[i].mode == kActA16)
        {
            const Utq1LinearPlan& s = runs_[i].a16[0];
            Call sc = c;
            for (int j = 0; j < kUtqMaxLeaves; ++j) sc.p.leaf[j] = s.leaf_[j];
            sc.p.num_leaves = s.shape_.num_leaves; sc.p.num_su = s.shape_.num_su; sc.p.total_groups = s.total_groups_;
            s.run_a16(sc, wb, l[i]);
        }
        else run_low(runs_[i], c, wb);
}

void Utq1LinearPlan::run_a16(Call& c, uint8_t* wb, const UtqLayout& l) const
{
    const char* who = "Utq1LinearPlan.run_into";
    UtqLinearParams& p = c.p;
    p.ksplit = l.ksplit;
    p.partials = l.ksplit > 1 ? reinterpret_cast<float*>(wb + l.partials) : nullptr;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = utq_stream(device_);
    if (l.route == kUtqRouteGemv)
    {
        const dim3 grid(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit));
        const bool lo = k2_max_ <= 8;
        const UtqKernel gemv = lo ? (l.rows == 1 ? utq_gemv_lo_r1 : l.rows == 2 ? utq_gemv_lo_r2 : l.rows == 4 ? utq_gemv_lo_r4 : utq_gemv_lo_r8)
                                  : (l.rows == 1 ? utq_gemv_r1 : l.rows == 2 ? utq_gemv_r2 : l.rows == 4 ? utq_gemv_r4 : utq_gemv_r8);
        gemv<<<grid, kUtqThreads, 0, st>>>(p);
        utq_launched(who);
    }
    else
    {
        p.row_exp = reinterpret_cast<int32_t*>(wb + l.row_exp);
        p.a16 = l.a16 ? reinterpret_cast<uint16_t*>(wb + l.a16) : nullptr;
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
        if (l.route == kUtqRouteSmall)
        {
            utq_mma_small<<<dim3(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit)), kUtqThreads, 0, st>>>(p);
            utq_launched(who);
        }
        else if (l.route == kUtqRouteTile)
        {
            const int64_t cols = utq_tile_cols(shape_), per = kUtqGrid1D / cols;     // row blocks of one launch
            UtqLinearParams t = p;
            for (int i = 0; i < kUtqMaxLeaves; ++i) t.leaf[i] = tile_leaf_[i];
            t.total_groups = static_cast<int>(cols);
            const UtqKernel tile = kUtqTileKernels[l.tile];
            const size_t smem = static_cast<size_t>(utq_tile_smem(l.tile, k2_max_));
            for (int64_t rb = 0; rb < l.row_blocks; rb += per)
            {
                t.row_base = static_cast<int>(rb * l.bm);
                const int64_t n = l.row_blocks - rb < per ? l.row_blocks - rb : per;
                tile<<<dim3(static_cast<unsigned>(n * cols), 1, static_cast<unsigned>(t.ksplit)), kUtqThreads, smem, st>>>(t);
                utq_launched(who);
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
                utq_dense_strips(c.M, shape_.K, n_span, n_strip, m_strip);
                TORCH_CHECK(l.w16 + utq_align(n_strip * p.lda * 2) <= (l.route == kUtqRouteBlas ? l.c32 : l.total) &&
                            (l.route != kUtqRouteBlas || l.c32 + utq_align(m_strip * n_strip * 4) <= l.blas_ws),
                            who, ": dequant strip exceeds checked workspace layout");
                const uint16_t* a16_s = p.a16 + static_cast<int64_t>(su_idx) * c.M * p.lda;
                const int32_t* re_s = p.row_exp + static_cast<int64_t>(su_idx) * c.M;
                for (int64_t n0 = 0; n0 < n_span; n0 += n_strip)
                {
                    const int cur_n = static_cast<int>(n_span - n0 < n_strip ? n_span - n0 : n_strip);
                    UtqPrefillDeqParams dp{};
                    for (int i = 0; i < kUtqMaxLeaves; ++i) dp.leaf[i] = leaf_[i];
                    dp.w16 = w16;
                    dp.num_leaves = shape_.num_leaves;
                    dp.k = p.k;
                    dp.lda = p.lda;
                    dp.col_begin = col_span_begin + static_cast<int>(n0);
                    dp.n_strip = cur_n;
                    dp.tiles_k = static_cast<int>(shape_.K / 16);
                    dp.kb_count = static_cast<int>(utq_cdiv(dp.tiles_k, 8));
                    const unsigned deq_blocks = static_cast<unsigned>(utq_grid1d(static_cast<int64_t>(cur_n / 16) * dp.kb_count));
                    utq_dequant_nk<<<deq_blocks, kUtqThreads, 0, st>>>(dp);
                    utq_launched(who);
#if !PQX_HIP
                    // row chunks of 32-bit block counts and element offsets
                    const int64_t grid_n = utq_cdiv(cur_n, kUtqTileBN);
                    const int64_t per_grid = kUtqGrid1D / grid_n, per_u32 = (int64_t(1) << 31) / p.lda / kUtqPrefillGemmBM;
                    const int64_t chunk = (per_grid < per_u32 ? per_grid : per_u32) * kUtqPrefillGemmBM;   // K <= kUtqDenseMaxK: >= 1 tile
                    for (int64_t m0 = 0; m0 < c.M; m0 += chunk)
                    {
                        UtqPrefillGemmParams gp;
                        static_cast<UtqLinearParams&>(gp) = p;
                        gp.a16 = const_cast<uint16_t*>(a16_s) + m0 * p.lda;
                        gp.w16 = w16;
                        gp.row_exp = const_cast<int32_t*>(re_s) + m0;
                        gp.out = static_cast<uint8_t*>(p.out) + m0 * p.n_total * (p.out_fmt == kUtqOutF32 ? 4 : 2);
                        gp.m = static_cast<int>(c.M - m0 < chunk ? c.M - m0 : chunk);
                        gp.col_begin = dp.col_begin;
                        gp.n_strip = cur_n;
                        const unsigned blocks = static_cast<unsigned>(utq_cdiv(gp.m, kUtqPrefillGemmBM) * grid_n);
                        utq_prefill_gemm<<<blocks, kUtqThreads, kUtqPrefillGemmSmem, st>>>(gp);
                        utq_launched(who);
                    }
#else
                    for (int64_t m0 = 0; m0 < c.M; m0 += m_strip)
                    {
                        const int cur_m = static_cast<int>(c.M - m0 < m_strip ? c.M - m0 : m_strip);
                        float* c32 = reinterpret_cast<float*>(wb + l.c32);
                        utq_blas_gemm_tn(device_, st, wb + l.blas_ws, static_cast<size_t>(kUtqBlasWsBytes),
                                         cur_m, cur_n, static_cast<int>(shape_.K),
                                         a16_s + m0 * p.lda, w16, c32);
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
    }
    if (p.ksplit > 1)
    {
        const dim3 grid(static_cast<unsigned>(utq_grid1d(utq_cdiv(utq_total_n(shape_), kUtqReduceThreads))),
                        static_cast<unsigned>(c.M < kUtqGridY ? c.M : kUtqGridY));
        utq_splitk_reduce<<<grid, kUtqReduceThreads, 0, st>>>(p);
        utq_launched(who);
    }
}

// ---------------------------------------------------------------- 8-bit and 4-bit prefill activations (utq_act.cuh)
static bool utq_has_act(int target, int mode)                         // add a target here together with its tile
{
    return mode == kActA16 || (mode <= 3 && target == (PQX_HIP ? kUtqTargetGfx1201 : kUtqTargetSm121a));
}

std::vector<std::string> Utq1LinearPlan::activation_formats(int64_t rows) const
{
    TORCH_CHECK(rows >= -1, "Utq1LinearPlan.activation_formats: rows must be -1 (a long call) or >= 0");
    std::vector<std::string> f;
    for (int i = 0; i < shape_.num_leaves; ++i) f.push_back(kActNames[rows >= 0 && rows <= kUtqMBlas ? kActA16 : act_[i]]);
    return f;
}

// Leaves first .. first + count - 1 of `whole` as an A16 plan that writes its columns of the whole output rows
Utq1LinearPlan::Utq1LinearPlan(const Utq1LinearPlan& whole, int first, int count) : shape_(whole.shape_), device_(whole.device_),
    num_sms_(whole.num_sms_), target_(whole.target_), slots_(whole.slots_), stride_(whole.stride_),
    split_tile_cols_(utq_tile_cols(whole.shape_))
{
    int row[kUtqMaxLeaves] = {-1, -1, -1, -1}, tile = 0;
    shape_.num_leaves = count; shape_.num_su = 0;
    for (int i = 0; i < count; ++i)
    {
        UtqLeaf& L = leaf_[i] = whole.leaf_[first + i];
        shape_.n[i] = whole.shape_.n[first + i]; shape_.k2[i] = whole.shape_.k2[first + i];
        if (row[L.su_idx] < 0) row[L.su_idx] = shape_.num_su++;
        L.su_idx = row[L.su_idx]; L.group_begin = total_groups_;
        tile_leaf_[i] = L;
        tile_leaf_[i].group_begin = tile;
        k2_max_ = shape_.k2[i] > k2_max_ ? static_cast<int>(shape_.k2[i]) : k2_max_;
        total_groups_ += static_cast<int>(utq_cdiv(L.n, kUtqGroupCols));
        tile += static_cast<int>(utq_cdiv(L.n, kUtqTileBN));
    }
    for (int i = count; i < kUtqMaxLeaves; ++i) { leaf_[i] = leaf_[0]; tile_leaf_[i] = tile_leaf_[0]; }
    if ((k2_max_ <= 8) != (whole.k2_max_ <= 8))
        slots_ = utq_query_slots(num_sms_, target_, k2_max_ <= 8);
}

void Utq1LinearPlan::set_modes(const std::vector<std::string>& act)
{
    const int J = shape_.num_leaves;
    TORCH_CHECK(act.empty() || act.size() == static_cast<size_t>(J), "Utq1LinearPlan: give one act per leaf");
    bool low = false;
    for (int i = 0; i < J && !act.empty(); ++i)
    {
        const int mode = static_cast<int>(std::find(kActNames, kActNames + kActModes, act[i]) - kActNames);
        TORCH_CHECK(mode < kActModes, "Utq1LinearPlan: unknown activation format ", act[i]);
        act_[i] = utq_has_act(target_, mode) && shape_.K <= kUtqDenseMaxK ? mode : kActA16;
        low = low || act_[i] != kActA16;
        if (act_[i] == kActA16) continue;
        int e = 0;
        const double top = su_[i].to(at::kFloat).abs().max().item<double>();
        const double m = std::frexp(top * 1.5068359375, &e);
        // NVFP4 folds su into the weights: |C su| 2^-el <= 256, |C| <= 1.5068
        leaf_exp_[i] = act_[i] == kActFp8 ? -6 : act_[i] == kActNvfp4 && top > 0.0 ? (m == 0.5 ? e - 1 : e) - 8 : 0;
        TORCH_CHECK(std::isfinite(top) && leaf_exp_[i] > -150 && leaf_exp_[i] < 127, "Utq1LinearPlan: su of leaf ", i, " is not finite or out of range");
    }
    bool a16[kUtqMaxLeaves] = {};                                     // leaves of a shared-su span that holds an A16 leaf
    for (int i = 0; i < J; ++i)
    {
        if (act_[i] != kActA16) continue;
        a16[i] = true;
        for (int j = i; j > 0 && leaf_[j - 1].su_idx == leaf_[i].su_idx; --j) a16[j - 1] = true;
        for (int j = i; j + 1 < J && leaf_[j + 1].su_idx == leaf_[i].su_idx; ++j) a16[j + 1] = true;
    }
    for (int i = 0; low && i < J; ++i)
        if (a16[i])
        {
            if (i == 0 || !a16[i - 1]) runs_.push_back(Run{{}, kActA16, {}});
            runs_.back().leaves.push_back(i);
        }
    for (int i = 0; low && i < J; ++i)                                // one activation pass, weight pass and GEMM per low-bit format
    {
        if (act_[i] == kActA16) continue;
        Run* r = nullptr;
        for (Run& o : runs_) if (o.mode == act_[i]) r = &o;
        if (!r) { runs_.push_back(Run{{}, act_[i], {}}); r = &runs_.back(); }
        r->leaves.push_back(i);
    }
    for (Run& r : runs_)
        if (r.mode == kActA16) r.a16.push_back(Utq1LinearPlan(*this, r.leaves.front(), static_cast<int>(r.leaves.size())));
#if !PQX_HIP
    if (low)
    {
        UTQ_CUDA(cudaFuncSetAttribute(utq_act_gemm<kActFp8>, cudaFuncAttributeMaxDynamicSharedMemorySize, UtqActTile<kActFp8>::SMEM));
        UTQ_CUDA(cudaFuncSetAttribute(utq_act_gemm<kActInt8>, cudaFuncAttributeMaxDynamicSharedMemorySize, UtqActTile<kActInt8>::SMEM));
        UTQ_CUDA(cudaFuncSetAttribute(utq_act_gemm<kActNvfp4>, cudaFuncAttributeMaxDynamicSharedMemorySize, UtqActTile<kActNvfp4>::SMEM));
    }
#endif
}

// 128-column tiles of a leaf. The gfx1201 FP8 tile is 256 columns of one leaf, so every leaf there gets an even number
static int utq_act_tiles(int64_t n) { return static_cast<int>(PQX_HIP ? 2 * utq_cdiv(n, 2 * kActTile) : utq_cdiv(n, kActTile)); }

// Workspace of a low-bit run: row exponents, activation operands, weight operands and their scales
struct UtqActLayout { int64_t a = 0, w = 0, sa = 0, sw = 0, sa_exp = 0, wide_flag = 0, total = 0; int ld = 0, tiles_n = 0, num_a = 0; };
static UtqActLayout utq_act_layout(const UtqShape& s, const UtqLeaf* leaf, const std::vector<int>& leaves, int mode, int64_t M)
{
    UtqActLayout l;
    const bool nv = mode == kActNvfp4;                                  // block scales on both operands
    const bool is_int = utq_act_is_int(mode);
    l.ld = static_cast<int>(utq_cdiv(s.K, kActTile) * kActTile);
    int seen = 0;
    for (int i : leaves) { l.tiles_n += utq_act_tiles(s.n[i]); seen |= 1 << leaf[i].su_idx; }
    for (; seen; seen &= seen - 1) ++l.num_a;
    if (nv) l.num_a = 1;
    const int64_t div = utq_act_is4(mode) ? 2 : 1, cols = static_cast<int64_t>(l.tiles_n) * kActTile;
    l.a = utq_align(static_cast<int64_t>(leaves.size()) * M * 4);
    l.w = l.a + utq_align(l.num_a * M * l.ld / div);
    l.sa = l.w + utq_align(cols * l.ld / div);
    l.sw = l.sa + (nv ? utq_align(utq_cdiv(M, kActTile) * kActTile * l.ld / 16)
                      : is_int ? utq_align(l.num_a * utq_act_rows_pad(M) * utq_act_groups(l.ld) * 4) : 0);
    l.sa_exp = l.sw + (nv ? utq_align(cols * l.ld / 16) : 0);
    l.wide_flag = l.sa_exp + (is_int ? utq_align(l.num_a * utq_act_rows_pad(M) * utq_act_groups(l.ld) * 2) : 0);
    l.total = l.wide_flag + (is_int ? utq_align(sizeof(uint32_t)) : 0);
    return l;
}

static int64_t utq_act_grid(int mode, int64_t M, int64_t tiles_n)     // blocks of the GEMM launch
{
    const int bn = mode == kActFp8 ? UtqActTile<kActFp8>::BN : mode == kActInt8 ? UtqActTile<kActInt8>::BN : UtqActTile<3>::BN;
    return utq_cdiv(M, UtqActTile<kActFp8>::BM) * (tiles_n * kActTile / bn);
}

int64_t Utq1LinearPlan::low_bytes(const Run& r, int64_t rows) const    // also the check of every size before the first launch
{
    TORCH_CHECK(rows <= kUtqI32Max / kActTile, "Utq1LinearPlan: too many rows for one low-bit launch");
    const UtqActLayout l = utq_act_layout(shape_, leaf_, r.leaves, r.mode, rows);
    TORCH_CHECK(utq_act_grid(r.mode, rows, l.tiles_n) <= kUtqGrid1D, "Utq1LinearPlan: the low-bit grid does not fit one launch");
    return l.total;
}

void Utq1LinearPlan::run_low(const Run& r, const Call& c, uint8_t* wb) const
{
    const char* who = "Utq1LinearPlan.run_into";
    const UtqActLayout l = utq_act_layout(shape_, leaf_, r.leaves, r.mode, c.M);
    UtqActParams p{};
    int row[kUtqMaxLeaves] = {-1, -1, -1, -1};
    p.num_leaves = static_cast<int>(r.leaves.size());
    for (int i = 0; i < p.num_leaves; ++i)
    {
        UtqLeaf& L = p.leaf[i] = leaf_[r.leaves[i]];
        p.leaf_exp[i] = leaf_exp_[r.leaves[i]];
        if (row[L.su_idx] < 0) row[L.su_idx] = p.num_a++;
        L.su_idx = r.mode == kActNvfp4 ? 0 : row[L.su_idx];
        L.group_begin = p.tiles_n;
        p.tiles_n += utq_act_tiles(L.n);
    }
    p.num_a = l.num_a;
    p.x = c.p.x; p.x_bf16 = c.p.x_bf16; p.bias = c.p.bias; p.out = c.p.out; p.out_fmt = c.p.out_fmt; p.n_total = c.p.n_total;
    p.m = c.p.m; p.k = c.p.k; p.ld = l.ld;
    p.row_exp = reinterpret_cast<int32_t*>(wb); p.a = wb + l.a; p.w = wb + l.w; p.sa = wb + l.sa; p.sw = wb + l.sw;
    p.sa_exp = utq_act_is_int(r.mode) ? reinterpret_cast<int16_t*>(wb + l.sa_exp) : nullptr;
    p.wide_flag = utq_act_is_int(r.mode) ? reinterpret_cast<uint32_t*>(wb + l.wide_flag) : nullptr;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = utq_stream(device_);
    if (p.wide_flag)
    {
#if PQX_HIP
        UTQ_CUDA(hipMemsetAsync(p.wide_flag, 0, sizeof(uint32_t), st));
#else
        UTQ_CUDA(cudaMemsetAsync(p.wide_flag, 0, sizeof(uint32_t), st));
#endif
    }
    const unsigned rows = static_cast<unsigned>(utq_grid1d(static_cast<int64_t>(p.num_a) * p.m));
    const unsigned decodes = static_cast<unsigned>(utq_grid1d(static_cast<int64_t>(p.tiles_n) * (kActTile / 16) * utq_cdiv(l.ld / 16, 16)));
    const unsigned fixups = static_cast<unsigned>(utq_grid1d(static_cast<int64_t>(p.num_leaves) * p.m));
    const auto launch = [&](auto m)
    {
        constexpr int MODE = decltype(m)::value;
        using G = UtqActTile<MODE>;
        const int64_t tiles = utq_act_grid(MODE, p.m, p.tiles_n);
        const auto weights_fn = utq_act_weights<MODE>, rows_fn = utq_act_rows<MODE>, gemm_fn = utq_act_gemm<MODE>;
        weights_fn<<<decodes, kUtqThreads, 0, st>>>(p); utq_launched(who);
        rows_fn<<<rows, kUtqThreads, 0, st>>>(p); utq_launched(who);
        gemm_fn<<<static_cast<unsigned>(tiles), G::THR, G::SMEM, st>>>(p);
        if constexpr (utq_act_is_int(MODE))
        {
            utq_launched(who);
            utq_act_wide_fixup<<<fixups, kUtqThreads, 0, st>>>(p, MODE == kActInt4 ? 1 : 0);
        }
    };
    if (r.mode == kActFp8) launch(std::integral_constant<int, kActFp8>{});
    else if (r.mode == kActInt8) launch(std::integral_constant<int, kActInt8>{});
    else launch(std::integral_constant<int, 3>{});
    utq_launched(who);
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
        {"group_cols", kUtqGroupCols}, {"tile_cols", kUtqTileBN}, {"tile_last_m", utq_tile_last_m(target_, shape_.K)},
        {"num_leaves", shape_.num_leaves}, {"k", shape_.K}, {"n_total", utq_total_n(shape_)}, {"num_su", shape_.num_su},
        {"num_sms", num_sms_}, {"device", device_}, {"total_groups", total_groups_},
        {"slots_gemv_r1", slots_.gemv[0]}, {"slots_gemv_r8", slots_.gemv[3]}, {"slots_mma_small", slots_.small}, {"sms", slots_.sms}};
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
        k2_max_ = k2[i] > k2_max_ ? static_cast<int>(k2[i]) : k2_max_;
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
// pass: S = pass * topk slots; off, sorted, ex [S, 2], act [S, Ia] and y [S, H] in 256 B parts, then the H16 operands of the down
// role. Those of gate and up start at y: the down role writes y after their last read.
const char* Utq1MoePlan::layout(int64_t rows, int64_t max_pass, Layout& l) const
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
    l.a16 = l.y + utq_align(l.S * H_ * 4);
    const int64_t hp = ceil_to(H_, 128);
    const int64_t gu_a16 = shared_su_mode_ == 2 ? pass * hp * 2
                         : shared_su_mode_ == 1 ? l.S * hp * 2
                         : l.S * (R_ - 1) * hp * 2;
    const int64_t gu_end = l.y + utq_align(gu_a16), dn_end = l.a16 + utq_align(l.S * Ia_ * 2);
    l.total = rows == 0 ? 0 : !moe_h16(rows) ? l.a16 : gu_end > dn_end ? gu_end : dn_end;
    return nullptr;
}

int64_t Utq1MoePlan::workspace_bytes(int64_t rows) const
{
    Layout l;
    const char* why = layout(rows, kUtqMoePassRows, l);                // monotone in rows, constant beyond one pass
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
    const char* why = layout(M, kUtqMoeMinPassRows, l);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    TORCH_CHECK(work.numel() >= l.total, who, ": work has ", work.numel(), " bytes, the call needs ", l.total);
    const bool h16 = moe_h16(M);
    if (M > kUtqMoeMinPassRows)                                        // the largest pass that work holds, then equal passes
    {
        int64_t lo = kUtqMoeMinPassRows, hi = M < kUtqMoeMaxPassRows ? M : kUtqMoeMaxPassRows;
        while (lo < hi)
        {
            const int64_t mid = (lo + hi + 1) / 2;
            layout(M, mid, l);
            if (l.total <= work.numel()) lo = mid; else hi = mid - 1;
        }
        layout(M, utq_cdiv(M, utq_cdiv(M, lo)), l);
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
                    nullptr, g2l_.numel(), 0,
                    static_cast<int>(M), static_cast<int>(H_), static_cast<int>(I_), static_cast<int>(Ia_), static_cast<int>(topk_),
                    static_cast<int>(E_), static_cast<int>(R_), x.scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
                    weights.scalar_type() == at::kFloat ? 2 : weights.scalar_type() == at::kBFloat16 ? 1 : 0, act_, 0,
                    static_cast<int>(ceil_to(H_, 128)), limit_, staged_, shared_su_mode_, 0};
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
    const bool staged_lo = staged_ && k2_max_ <= 8;
    using MoeKernel = void (*)(UtqMoeParams);
    for (int64_t m0 = 0; m0 < M; m0 += pass_rows)                      // passes of at most pass_rows rows
    {
        const int64_t rows = M - m0 < pass_rows ? M - m0 : pass_rows, S = rows * topk_;
        // Direct slot mapping skips utq_moe_route and utq_moe_find at M == 1 and sparse small-M decode.
        // On HIP (RDNA4), keep 4 * S == E routed (e.g. M == 8 on E=256 topk=8) so popular experts share weight reads.
        // Fused direct-slot down + reduce wins on M >= 2 on CUDA (M == 1 prefers 256 contiguous blocks on cold DRAM)
        // and on all direct_decode rows (M >= 1) on HIP (exact wave fill on 32 WGPs + higher reduce launch cost).
        const bool direct_decode = !h16 && (rows == 1 || (rows <= kUtqMGemv && (PQX_HIP ? 4 * S < E_ : 4 * S <= E_)));
        const bool fused_down = direct_decode && staged_lo && (PQX_HIP || rows >= 2) && (H_ / 16 <= kUtqGrid1D);
        const int64_t chunks = direct_decode ? S
                                             : utq_cdiv(S, h16 ? kUtqMoeMmaRows : kUtqMoeRows) + (S < E_ ? S : E_);
        p.x = x0 + m0 * H_ * x.element_size();
        p.ids = i0 + m0 * topk_ * ids.element_size();
        p.weights = w0 + m0 * topk_ * weights.element_size();
        p.out = o0 + m0 * H_ * out.element_size();
        p.m = static_cast<int>(rows);
        p.direct_slots = direct_decode ? 1 : 0;
        if (!direct_decode)
        {
            utq_moe_route<<<route_blocks, kUtqThreads, 0, st>>>(p);
            utq_launched(who);
        }
        for (int stage = 0; stage < 2; ++stage)
        {
            if (stage == 1 && fused_down)
            {
                const dim3 fgrid(static_cast<unsigned>(H_ / 16), static_cast<unsigned>(rows));
                utq_moe_down_reduce_lo_r1<<<fgrid, kUtqThreads, 0, st>>>(p);
                utq_launched(who);
                break;
            }
            if (h16)
            {
                p.stage = stage;
                p.a16 = reinterpret_cast<uint16_t*>(wb + (stage ? l.a16 : l.y));
                const unsigned rx = static_cast<unsigned>(stage == 0 && shared_su_mode_ == 2 ? rows : S);
                const unsigned ry = stage ? 1u : (shared_su_mode_ == 0 ? static_cast<unsigned>(R_ - 1) : 1u);
                utq_moe_rowexp<<<dim3(rx, ry), kUtqThreads, 0, st>>>(p);
                utq_launched(who);
            }
            const MoeKernel dec_gu = staged_lo ? (direct_decode ? utq_moe_gu_lo_r1 : utq_moe_gu_lo) : utq_moe_gu;
            const MoeKernel dec_dn = staged_lo ? (direct_decode ? utq_moe_down_lo_r1 : utq_moe_down_lo) : utq_moe_down;
            const MoeKernel role = stage ? (h16 ? utq_moe_down_mma : dec_dn) : (h16 ? utq_moe_gu_mma : dec_gu);
            for (p.chunk_base = 0; p.chunk_base < chunks; p.chunk_base += kUtqGridY)   // grid.y parts (static count)
            {
                const dim3 grid(h16 ? (stage ? m_dn : m_gu) : (stage ? g_dn : g_gu),
                                static_cast<unsigned>(chunks - p.chunk_base < kUtqGridY ? chunks - p.chunk_base : kUtqGridY));
                role<<<grid, kUtqThreads, 0, st>>>(p);
                utq_launched(who);
            }
        }
        if (!fused_down)
        {
            const dim3 rgrid(static_cast<unsigned>(utq_grid1d(utq_cdiv(H_, kUtqMoeReduceThreads))), static_cast<unsigned>(rows));
            utq_moe_reduce<<<rgrid, kUtqMoeReduceThreads, 0, st>>>(p);
            utq_launched(who);
        }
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
