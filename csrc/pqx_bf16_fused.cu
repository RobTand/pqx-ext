// SPDX-License-Identifier: MIT
// Kernels and entrypoints of the fused BF16 decode helpers of pqx_ext._C (contract, guards and scalar math in
// pqx_bf16_fused.cuh). Each kernel takes 256 threads and makes no assumption about the wave size. Each entrypoint
// checks every tensor before it launches and runs on the current stream of the device of its first tensor.
// bf16_rescale_to_fp16 and fp32_unscale_to_bf16_into never synchronize and allocate only the outputs that the caller
// does not give. pqx_multi_gemv_bf16 does the same on the warm path only: the first exl3_gemm call of a device or of a
// shape sets up the device context, tunes the shape with host synchronization and, on ROCm, allocates the parameter
// block of the device. Run each shape once outside graph capture first.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>
#include <tuple>
#include <vector>

#include "pqx_bf16_fused.cuh"
#include "pqx_gemv_bf16_epilogue.cuh"
#include "quant/exl3_devctx.cuh"
#include "quant/exl3_gemm.cuh"
#if defined(USE_ROCM)
#include <cstdlib>
#include <mutex>
#include "rocm/quant/exl3_gemv_multirow_rdna.cuh"
#endif

static_assert(kPqxBf16MaxGemmDevices == MAX_DEVICES, "pqx_bf16_fused: the device bound differs from exl3_devctx.cuh");
static_assert(static_cast<int>(PqxBf16Mode::kAuto) == kPqxEpiAuto && static_cast<int>(PqxBf16Mode::kClamp) == kPqxEpiClamp &&
              static_cast<int>(PqxBf16Mode::kOff) == kPqxEpiOff, "pqx_bf16_fused: the stacked kernels number the modes as PqxBf16Mode");

namespace {

constexpr int kThreads = 256;
constexpr int64_t kGridMax = 65535;

__device__ __forceinline__ uint32_t bf16x2_amax(uint32_t u, uint32_t acc)
{
    acc = pqx_bf16_umax(acc, u & 0x7FFFu);
    return pqx_bf16_umax(acc, (u >> 16) & 0x7FFFu);
}

__device__ __forceinline__ uint32_t bf16x2_to_f16x2_off(uint32_t u)
{
    return static_cast<uint32_t>(pqx_bf16_to_f16_off(static_cast<uint16_t>(u))) |
           (static_cast<uint32_t>(pqx_bf16_to_f16_off(static_cast<uint16_t>(u >> 16))) << 16);
}

// x (M, K) bf16 -> out (M, K) fp16 and scale (M, 2), mode "auto". The thread block takes rows in turn.
// Fast path: when pqx_bf16_auto_is_unit_scale(row_amax, suh_max) holds (normal decode rows where s == 1.0 is
// mathematically guaranteed under 0 <= suh_abs[k] <= suh_max), skips the suh_abs pass and double sqrt/div completely
// and converts bf16 -> fp16 directly (single 128-bit load/store per thread in registers when K <= 4096 and aligned).
// Slow path: computes each row as the host test computes it (pqx_bf16_lane_sum and pqx_bf16_block_bound in the same
// order), with maxima reduced in a wave-size-agnostic 2-stage SMEM tree.
// One block per multiprocessor is enough (a block per row), so ptxas may keep every value in a register.
__global__ void __launch_bounds__(kThreads, 1) pqx_bf16_rescale_auto_kernel(
    const uint16_t* __restrict__ x, const float* __restrict__ suh_abs, const float* __restrict__ suh_max_p,
    uint16_t* __restrict__ out, float* __restrict__ scale, int64_t M, int64_t K)
{
    union Smem { float f[kThreads]; uint32_t u[kThreads]; };
    __shared__ Smem smem;
    const int t = threadIdx.x, lane = t % kPqxBf16Lanes, group = t / kPqxBf16Lanes;
    const int64_t blocks = K >> 7;
    const int64_t n_vec = K >> 3;                          // K is a positive multiple of 128 -> K / 8 >= 16
    const float suh_max = suh_max_p[0];
    #pragma unroll 1
    for (int64_t row = blockIdx.x; row < M; row += gridDim.x)
    {
        const uint16_t* xr = x + row * K;
        uint16_t* orow = out + row * K;
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(xr) | reinterpret_cast<uintptr_t>(orow)) & 15u) == 0u;
        const bool reg_cached = aligned16 && n_vec <= 2 * kThreads;   // K <= 4096: <= 2 uint4 (16 bf16) per thread
        uint4 v0 = make_uint4(0u, 0u, 0u, 0u), v1 = make_uint4(0u, 0u, 0u, 0u);
        uint32_t amax = 0;                                 // the largest |x| as bf16 bits; a NaN is above Inf
        if (reg_cached)
        {
            const uint4* xv = reinterpret_cast<const uint4*>(xr);
            if (t < n_vec)
            {
                v0 = xv[t];
                amax = bf16x2_amax(v0.x, amax); amax = bf16x2_amax(v0.y, amax);
                amax = bf16x2_amax(v0.z, amax); amax = bf16x2_amax(v0.w, amax);
            }
            if (t + kThreads < n_vec)
            {
                v1 = xv[t + kThreads];
                amax = bf16x2_amax(v1.x, amax); amax = bf16x2_amax(v1.y, amax);
                amax = bf16x2_amax(v1.z, amax); amax = bf16x2_amax(v1.w, amax);
            }
        }
        else if (aligned16)
        {
            const uint4* xv = reinterpret_cast<const uint4*>(xr);
            #pragma unroll 1
            for (int64_t k = t; k < n_vec; k += kThreads)
            {
                const uint4 v = xv[k];
                amax = bf16x2_amax(v.x, amax); amax = bf16x2_amax(v.y, amax);
                amax = bf16x2_amax(v.z, amax); amax = bf16x2_amax(v.w, amax);
            }
        }
        else
        {
            #pragma unroll 1
            for (int64_t k = t; k < K; k += kThreads)
                amax = pqx_bf16_umax(amax, xr[k] & 0x7FFFu);
        }
        if (row != blockIdx.x)
            __syncthreads();                               // the previous row has read smem
        smem.u[t] = amax;
        __syncthreads();
        if (t < 16)
        {
            uint32_t mv = smem.u[t];
            #pragma unroll
            for (int s = 16; s < kThreads; s += 16)
                mv = pqx_bf16_umax(mv, smem.u[t + s]);
            smem.u[t] = mv;
        }
        __syncthreads();
        uint32_t row_amax = smem.u[0];
        #pragma unroll
        for (int s = 1; s < 16; ++s)
            row_amax = pqx_bf16_umax(row_amax, smem.u[s]);
        if (pqx_bf16_auto_is_unit_scale(row_amax, suh_max))
        {
            if (t == 0)
            {
                scale[2 * row] = 1.0f;
                scale[2 * row + 1] = 1.0f;
            }
            if (reg_cached)
            {
                uint4* ov = reinterpret_cast<uint4*>(orow);
                if (t < n_vec)
                    ov[t] = make_uint4(bf16x2_to_f16x2_off(v0.x), bf16x2_to_f16x2_off(v0.y),
                                       bf16x2_to_f16x2_off(v0.z), bf16x2_to_f16x2_off(v0.w));
                if (t + kThreads < n_vec)
                    ov[t + kThreads] = make_uint4(bf16x2_to_f16x2_off(v1.x), bf16x2_to_f16x2_off(v1.y),
                                                  bf16x2_to_f16x2_off(v1.z), bf16x2_to_f16x2_off(v1.w));
            }
            else if (aligned16)
            {
                const uint4* xv = reinterpret_cast<const uint4*>(xr);
                uint4* ov = reinterpret_cast<uint4*>(orow);
                #pragma unroll 1
                for (int64_t k = t; k < n_vec; k += kThreads)
                {
                    const uint4 v = xv[k];
                    ov[k] = make_uint4(bf16x2_to_f16x2_off(v.x), bf16x2_to_f16x2_off(v.y),
                                       bf16x2_to_f16x2_off(v.z), bf16x2_to_f16x2_off(v.w));
                }
            }
            else
            {
                #pragma unroll 1
                for (int64_t k = t; k < K; k += kThreads)
                    orow[k] = pqx_bf16_to_f16_off(xr[k]);
            }
            continue;
        }
        const float peak = pqx_bf16_peak(row_amax);
        float top = pqx_bf16_ffrom(0xFF800000u);           // -Inf: max(max_k norm_k, bound) of the row so far
        for (int64_t b0 = 0; b0 < blocks; b0 += kThreads / kPqxBf16Lanes)
        {
            const int64_t b = b0 + group;
            __syncthreads();                               // smem (row_amax) or the previous lane sums are read
            smem.f[t] = b < blocks ? pqx_bf16_lane_sum(xr, suh_abs, b * 128 + lane * kPqxBf16LaneCols, peak, suh_max, top)
                                   : 0.0f;
            __syncthreads();
            if (lane == 0 && b < blocks)
                top = pqx_fmax_nan(top, pqx_bf16_block_bound(smem.f + t));
        }
        __syncthreads();
        smem.f[t] = top;
        __syncthreads();
        if (t < 16)
        {
            float mv = smem.f[t];
            #pragma unroll
            for (int s = 16; s < kThreads; s += 16)
                mv = pqx_fmax_nan(mv, smem.f[t + s]);
            smem.f[t] = mv;
        }
        __syncthreads();
        float row_top = smem.f[0];
        #pragma unroll
        for (int s = 1; s < 16; ++s)
            row_top = pqx_fmax_nan(row_top, smem.f[s]);
        float first, second;
        pqx_bf16_row_scale(peak, suh_max, row_top, first, second);
        if (t == 0)
        {
            scale[2 * row] = first;
            scale[2 * row + 1] = second;
        }
        const bool unit = pqx_bf16_fbits(first) == 0x3F800000u && pqx_bf16_fbits(second) == 0x3F800000u;
        #pragma unroll 1
        for (int64_t k = t; k < K; k += kThreads)
            orow[k] = unit ? pqx_bf16_to_f16_off(xr[k]) : pqx_bf16_rescale_one(xr[k], first, second);
    }
}

// The element kernels: blockIdx.y and blockIdx.x step over rows and 256-column tiles, both capped at kGridMax. At
// decode shapes each loop runs once; "unroll 1" keeps nvcc from a 64-bit division for the trip count of an unrolled loop.
__global__ void __launch_bounds__(kThreads) pqx_bf16_to_fp16_off_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int64_t M, int64_t K)
{
    #pragma unroll 1
    for (int64_t row = blockIdx.y; row < M; row += gridDim.y)
    {
        #pragma unroll 1
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; c < K;
             c += static_cast<int64_t>(gridDim.x) * kThreads)
            out[row * K + c] = pqx_bf16_to_f16_off(x[row * K + c]);
    }
}

__global__ void __launch_bounds__(kThreads) pqx_bf16_to_fp16_clamp_kernel(
    const uint16_t* __restrict__ x, uint16_t* __restrict__ out, int64_t M, int64_t K)
{
    #pragma unroll 1
    for (int64_t row = blockIdx.y; row < M; row += gridDim.y)
    {
        #pragma unroll 1
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; c < K;
             c += static_cast<int64_t>(gridDim.x) * kThreads)
            out[row * K + c] = pqx_bf16_to_f16_clamp(x[row * K + c]);
    }
}

// y (M, y_cols) fp32 -> out[:, col_offset : col_offset + n] bf16; scale (M, 2) and bias (n) may be null
__global__ void __launch_bounds__(kThreads) pqx_fp32_unscale_to_bf16_kernel(
    const float* __restrict__ y, int64_t y_cols, const float* __restrict__ scale, const uint16_t* __restrict__ bias,
    uint16_t* __restrict__ out, int64_t out_cols, int64_t col_offset, int64_t n, int64_t M)
{
    const bool scaled = scale != nullptr, biased = bias != nullptr;
    #pragma unroll 1
    for (int64_t row = blockIdx.y; row < M; row += gridDim.y)
    {
        const float first = scaled ? scale[2 * row] : 1.0f, second = scaled ? scale[2 * row + 1] : 1.0f;
        #pragma unroll 1
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; c < n;
             c += static_cast<int64_t>(gridDim.x) * kThreads)
            out[row * out_cols + col_offset + c] =
                pqx_bf16_unscale_one(y[row * y_cols + c], scaled, first, second, biased, biased ? bias[c] : uint16_t(0));
    }
}

// y (M, y_cols) fp16 -> out[:, col_offset : col_offset + n] bf16; bias (n) may be null
__global__ void __launch_bounds__(kThreads) pqx_fp16_to_bf16_into_kernel(
    const uint16_t* __restrict__ y, int64_t y_cols, const uint16_t* __restrict__ bias, uint16_t* __restrict__ out,
    int64_t out_cols, int64_t col_offset, int64_t n, int64_t M)
{
    const bool biased = bias != nullptr;
    #pragma unroll 1
    for (int64_t row = blockIdx.y; row < M; row += gridDim.y)
    {
        #pragma unroll 1
        for (int64_t c = static_cast<int64_t>(blockIdx.x) * kThreads + threadIdx.x; c < n;
             c += static_cast<int64_t>(gridDim.x) * kThreads)
            out[row * out_cols + col_offset + c] = pqx_bf16_unscale_one(pqx_f16_to_f32(y[row * y_cols + c]), false, 1.0f,
                                                                        1.0f, biased, biased ? bias[c] : uint16_t(0));
    }
}

dim3 element_grid(int64_t cols, int64_t rows)
{
    return dim3(static_cast<unsigned>(pqx_imin((cols + kThreads - 1) / kThreads, kGridMax)),
                static_cast<unsigned>(pqx_imin(rows, kGridMax)));
}

void check_launch(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": kernel launch failed: ", cudaGetErrorString(e));
}

template <class T> T* ptr(const at::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
template <class T> const T* ptr(const c10::optional<at::Tensor>& t) { return t ? reinterpret_cast<const T*>(t->data_ptr()) : nullptr; }

at::Device device_of(const at::Tensor& t, const char* who, const char* name)
{
    TORCH_CHECK(t.defined() && t.is_cuda(), who, ": ", name, " must be a device tensor");
    return t.device();
}

// The bytes of t after the checks that the kernels do not make: device, dtype, shape (-1: any size), layout, storage
// and alignment
PqxBf16Span tensor_span(const at::Tensor& t, const char* who, const char* name, const at::Device& dev,
                        at::ScalarType dtype, at::IntArrayRef sizes, uintptr_t align)
{
    TORCH_CHECK(t.defined() && t.device() == dev, who, ": ", name, " must be a tensor on ", dev);
    bool shape = t.dim() == static_cast<int64_t>(sizes.size());
    for (size_t i = 0; shape && i < sizes.size(); ++i)
        shape = sizes[i] < 0 || t.size(static_cast<int64_t>(i)) == sizes[i];
    TORCH_CHECK(t.scalar_type() == dtype && shape, who, ": ", name, " must be a ", dtype, " tensor of shape ", sizes,
                " (-1: any size), got ", t.scalar_type(), " ", t.sizes());
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage(), who, ": ", name,
                " must be contiguous with storage, and not a negated or conjugated view");
    return pqx_bf16_bytes(reinterpret_cast<uintptr_t>(t.data_ptr()), t.numel(), t.element_size(), t.storage_offset(),
                          t.storage().nbytes(), align, who, name);
}

// The inputs of a rescale: x (M, K) bf16 and, for "auto", suh_abs (K) and suh_max (0-D or (1,)) float32
std::vector<PqxBf16Span> rescale_reads(const at::Tensor& x, const c10::optional<at::Tensor>& suh_abs,
                                       const c10::optional<at::Tensor>& suh_max, PqxBf16Mode mode, bool has_out_scale,
                                       const at::Device& dev, const char* who)
{
    std::vector<PqxBf16Span> read{ tensor_span(x, who, "x_bf16", dev, at::kBFloat16, { -1, -1 }, 2) };
    pqx_bf16_check_rescale(x.size(0), x.size(1), mode, suh_abs.has_value(), suh_max.has_value(), has_out_scale, who);
    if (mode == PqxBf16Mode::kAuto)
    {
        read.push_back(tensor_span(*suh_abs, who, "suh_abs", dev, at::kFloat, { x.size(1) }, 4));
        const std::vector<int64_t> max_shape(suh_max->dim() == 0 ? 0 : 1, 1);
        read.push_back(tensor_span(*suh_max, who, "suh_max", dev, at::kFloat, max_shape, 4));
    }
    return read;
}

// Checked (M >= 1) launches of the rescale and of the unscale of columns [col_offset, col_offset + n) of out
void launch_rescale(PqxBf16Mode mode, const at::Tensor& x, const c10::optional<at::Tensor>& suh_abs,
                    const c10::optional<at::Tensor>& suh_max, const at::Tensor& x16,
                    const c10::optional<at::Tensor>& scale, cudaStream_t stream, const char* who)
{
    const int64_t M = x.size(0), K = x.size(1);
    const uint16_t* xp = ptr<uint16_t>(x);
    uint16_t* op = ptr<uint16_t>(x16);
    const dim3 rows(static_cast<unsigned>(pqx_imin(M, kGridMax))), tiles = element_grid(K, M);
    if (mode == PqxBf16Mode::kAuto)
        pqx_bf16_rescale_auto_kernel<<<rows, kThreads, 0, stream>>>(
            xp, ptr<float>(*suh_abs), ptr<float>(*suh_max), op, ptr<float>(*scale), M, K);
    else if (mode == PqxBf16Mode::kClamp)
        pqx_bf16_to_fp16_clamp_kernel<<<tiles, kThreads, 0, stream>>>(xp, op, M, K);
    else
        pqx_bf16_to_fp16_off_kernel<<<tiles, kThreads, 0, stream>>>(xp, op, M, K);
    check_launch(who);
}

void launch_unscale(const at::Tensor& y, const float* scale, const uint16_t* bias, at::Tensor& out, int64_t col_offset,
                    int64_t n, cudaStream_t stream, const char* who)
{
    const int64_t M = y.size(0);
    const dim3 tiles = element_grid(n, M);
    if (y.scalar_type() == at::kHalf)
        pqx_fp16_to_bf16_into_kernel<<<tiles, kThreads, 0, stream>>>(
            ptr<uint16_t>(y), y.size(1), bias, ptr<uint16_t>(out), out.size(1), col_offset, n, M);
    else
        pqx_fp32_unscale_to_bf16_kernel<<<tiles, kThreads, 0, stream>>>(
            ptr<float>(y), y.size(1), scale, bias, ptr<uint16_t>(out), out.size(1), col_offset, n, M);
    check_launch(who);
}

// Upper bound on exl3_gemm gridDim.x (num_slices) on dev: num_sms on CUDA; num_sms * max blocks/WGP on ROCm
int64_t gemm_max_slices(int dev, const char* who)
{
    int num_sms = 0;
    cudaError_t e = cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, dev);
    TORCH_CHECK(e == cudaSuccess && num_sms > 0, who, ": cudaDeviceGetAttribute(multiProcessorCount) failed on device ",
                dev, ": ", cudaGetErrorString(e));
#if defined(USE_ROCM)
    int max_threads = 0;
    e = cudaDeviceGetAttribute(&max_threads, cudaDevAttrMaxThreadsPerMultiProcessor, dev);
    TORCH_CHECK(e == cudaSuccess && max_threads > 0, who,
                ": cudaDeviceGetAttribute(maxThreadsPerMultiProcessor) failed on device ", dev, ": ",
                cudaGetErrorString(e));
    const int64_t max_occ = max_threads >= 256 ? static_cast<int64_t>(max_threads / 256) : 1;
    return static_cast<int64_t>(num_sms) * max_occ;
#else
    return static_cast<int64_t>(num_sms);
#endif
}

// The multiprocessor count of dev, and (ROCm) the 32-lane waves that the stacked kernels need. No synchronization.
int64_t epi_num_sms(int64_t dev, const char* who)
{
    int n = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, static_cast<int>(dev));
    TORCH_CHECK(e == cudaSuccess && n > 0, who, ": cudaDeviceGetAttribute(multiProcessorCount) failed on device ", dev, ": ",
                cudaGetErrorString(e));
    return n;
}

void epi_check_waves(int64_t dev, const char* who)
{
#if PQX_HIP
    int warp = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, static_cast<int>(dev));
    TORCH_CHECK(e == cudaSuccess && warp == 32, who, ": the stacked kernels need 32-lane waves; device ", dev,
                " has warpSize ", warp);
#else
    (void) dev;
    (void) who;
#endif
}

#if defined(USE_ROCM)
// The device calls of pqx_bf16_ordered (pqx_bf16_fused.cuh) on one device
struct RocmOrderOps
{
    int dev;
    const char* who;
    void check(cudaError_t e, const char* what) const
    {
        TORCH_CHECK(e == cudaSuccess, who, ": ", what, " failed: ", cudaGetErrorString(e));
    }
    int warp_size() const
    {
        int w = 0;
        check(cudaDeviceGetAttribute(&w, cudaDevAttrWarpSize, dev), "cudaDeviceGetAttribute");
        return w;
    }
    bool capturing(cudaStream_t s) const
    {
        cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
        check(cudaStreamIsCapturing(s, &st), "cudaStreamIsCapturing");
        return st != cudaStreamCaptureStatusNone;
    }
    void prewarm(cudaStream_t stream) const
    {
        exl3_gemv_multirow_prewarm(dev);
        const int max_m = exl3_gemv_max_m();
        const char* m1_env = std::getenv("EXL3_GEMV_MR_M1");
        if (max_m < 2 && m1_env && std::atoi(m1_env) == 0)
            return;   // multirow GEMV is disabled for every M by environment; slot 0 is not used
        // exl3_gemv_multirow_prewarm returns void and swallows allocation errors: prove slot 0 exists via a minimal
        // multirow probe (returns false immediately without falling through to coop autotune when slot 0 is null).
        const int probe_m = max_m >= 2 ? 2 : 1;
        const auto opts = at::TensorOptions().device(at::kCUDA, dev);
        const at::Tensor a = at::zeros({ probe_m, 128 }, opts.dtype(at::kHalf));
        const at::Tensor b = at::zeros({ 8, 8, 64 }, opts.dtype(at::kShort));
        const at::Tensor c = at::zeros({ probe_m, 128 }, opts.dtype(at::kFloat));
        const at::Tensor suh = at::ones({ 128 }, opts.dtype(at::kHalf));
        const at::Tensor a_had = at::zeros({ probe_m, 128 }, opts.dtype(at::kHalf));
        const at::Tensor svh = at::ones({ 128 }, opts.dtype(at::kHalf));
        const bool ok = exl3_gemv_multirow_try_launch(
            reinterpret_cast<const half*>(a.data_ptr()),
            reinterpret_cast<const uint16_t*>(b.data_ptr()),
            c.data_ptr(),
            reinterpret_cast<const half*>(suh.data_ptr()),
            reinterpret_cast<half*>(a_had.data_ptr()),
            reinterpret_cast<const half*>(svh.data_ptr()),
            probe_m, 128, 128, 4, 2, true, dev, stream, nullptr);
        TORCH_CHECK(ok, who, ": exl3_gemv_multirow_prewarm failed to allocate the slot-0 parameter block on device ", dev);
        check(cudaPeekAtLastError(), "exl3_gemv_multirow_try_launch");
    }
    cudaEvent_t new_event() const   // kept for the life of the process
    {
        cudaEvent_t e = nullptr;
        check(cudaEventCreateWithFlags(&e, cudaEventDisableTiming), "cudaEventCreateWithFlags");
        return e;
    }
    void wait(cudaStream_t s, cudaEvent_t e) const { check(cudaStreamWaitEvent(s, e, 0), "cudaStreamWaitEvent"); }
    void record(cudaEvent_t e, cudaStream_t s) const { check(cudaEventRecord(e, s), "cudaEventRecord"); }
};
#endif

}  // namespace

std::tuple<at::Tensor, c10::optional<at::Tensor>> bf16_rescale_to_fp16(
    const at::Tensor& x_bf16,
    const c10::optional<at::Tensor>& suh_abs,
    const c10::optional<at::Tensor>& suh_max,
    const std::string& mode,
    const c10::optional<at::Tensor>& out_fp16,
    const c10::optional<at::Tensor>& out_scale)
{
    const char* who = "bf16_rescale_to_fp16";
    const PqxBf16Mode m = pqx_bf16_mode(mode, who);
    const at::Device dev = device_of(x_bf16, who, "x_bf16");
    const at::cuda::CUDAGuard device_guard(dev);
    const std::vector<PqxBf16Span> read = rescale_reads(x_bf16, suh_abs, suh_max, m, out_scale.has_value(), dev, who);
    const int64_t M = x_bf16.size(0), K = x_bf16.size(1);
    const auto opts = x_bf16.options();
    const at::Tensor x16 = out_fp16 ? *out_fp16 : at::empty({ M, K }, opts.dtype(at::kHalf));
    std::vector<PqxBf16Span> written{ tensor_span(x16, who, "out_fp16", dev, at::kHalf, { M, K }, 2) };
    c10::optional<at::Tensor> scale;
    if (m == PqxBf16Mode::kAuto)
    {
        scale = out_scale ? *out_scale : at::empty({ M, 2 }, opts.dtype(at::kFloat));
        written.push_back(tensor_span(*scale, who, "out_scale", dev, at::kFloat, { M, 2 }, 4));
    }
    pqx_bf16_check_disjoint(written.data(), written.size(), read.data(), read.size(), who);
    if (M > 0)
        launch_rescale(m, x_bf16, suh_abs, suh_max, x16, scale, at::cuda::getCurrentCUDAStream(dev.index()).stream(), who);
    return { x16, scale };
}

void fp32_unscale_to_bf16_into(
    const at::Tensor& y,
    const c10::optional<at::Tensor>& scale,
    at::Tensor& out_bf16,
    int64_t col_offset,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<int64_t>& width)
{
    const char* who = "fp32_unscale_to_bf16_into";
    const at::Device dev = device_of(y, who, "y");
    const at::cuda::CUDAGuard device_guard(dev);
    const bool y_half = y.scalar_type() == at::kHalf;
    std::vector<PqxBf16Span> read{ tensor_span(y, who, "y", dev, y_half ? at::kHalf : at::kFloat, { -1, -1 },
                                               y_half ? 2 : 4) };
    const PqxBf16Span out = tensor_span(out_bf16, who, "out_bf16", dev, at::kBFloat16, { -1, -1 }, 2);
    const int64_t M = y.size(0);
    const int64_t n = pqx_bf16_check_unscale(M, y.size(1), y_half, scale.has_value(), out_bf16.size(0), out_bf16.size(1),
                                             col_offset, width.has_value(), width.value_or(0), bias.has_value(),
                                             bias && bias->dim() == 1 ? bias->size(0) : -1, who);
    if (scale)
        read.push_back(tensor_span(*scale, who, "scale", dev, at::kFloat, { M, 2 }, 4));
    if (bias)
        read.push_back(tensor_span(*bias, who, "bias", dev, at::kBFloat16, { n }, 2));
    pqx_bf16_check_disjoint(&out, 1, read.data(), read.size(), who);
    if (M > 0)
        launch_unscale(y, ptr<float>(scale), ptr<uint16_t>(bias), out_bf16, col_offset, n,
                       at::cuda::getCurrentCUDAStream(dev.index()).stream(), who);
}

void pqx_multi_gemv_bf16(
    const at::Tensor& x_bf16,
    const std::vector<at::Tensor>& trellises,
    const std::vector<c10::optional<at::Tensor>>& suhs,
    const std::vector<c10::optional<at::Tensor>>& svhs,
    const std::vector<int64_t>& widths,
    const std::vector<bool>& fp32_flags,
    at::Tensor& out_bf16,
    const c10::optional<at::Tensor>& suh_abs,
    const c10::optional<at::Tensor>& suh_max,
    const std::string& mode,
    const c10::optional<at::Tensor>& bias,
    bool mcg,
    bool mul1,
    const c10::optional<at::Tensor>& x_fp16_buf,
    const c10::optional<at::Tensor>& a_had_buf,
    const c10::optional<at::Tensor>& scale_buf,
    const c10::optional<at::Tensor>& c_buf)
{
    static const char* const kTrellis[] = { "trellises[0]", "trellises[1]", "trellises[2]", "trellises[3]" };
    static const char* const kSuh[] = { "suhs[0]", "suhs[1]", "suhs[2]", "suhs[3]" };
    static const char* const kSvh[] = { "svhs[0]", "svhs[1]", "svhs[2]", "svhs[3]" };
    const char* who = "pqx_multi_gemv_bf16";
    const PqxBf16Mode m = pqx_bf16_mode(mode, who);
    const size_t L = trellises.size();
    pqx_bf16_check_lists(L, suhs.size(), svhs.size(), widths.size(), fp32_flags.size(), mcg, mul1, who);
    const at::Device dev = device_of(x_bf16, who, "x_bf16");
    pqx_bf16_check_gemm_device(dev.index(), who);
    const at::cuda::CUDAGuard device_guard(dev);
    std::vector<PqxBf16Span> read = rescale_reads(x_bf16, suh_abs, suh_max, m, scale_buf.has_value(), dev, who);
    const int64_t M = x_bf16.size(0), K = x_bf16.size(1);
    std::vector<PqxBf16Span> written{ tensor_span(out_bf16, who, "out_bf16", dev, at::kBFloat16, { M, -1 }, 2) };
    int64_t shapes[kPqxBf16MaxLeaves][3], n_pad[kPqxBf16MaxLeaves];
    for (size_t i = 0; i < L; ++i)
    {
        read.push_back(tensor_span(trellises[i], who, kTrellis[i], dev, at::kShort, { -1, -1, -1 }, 16));
        for (int d = 0; d < 3; ++d)
            shapes[i][d] = trellises[i].size(d);
    }
    const int64_t max_slices = gemm_max_slices(dev.index(), who);
    const int64_t max_n_pad = pqx_bf16_check_leaves(M, K, shapes, widths.data(), L, out_bf16.size(1), mul1, max_slices,
                                                    n_pad, who);
    bool any_fp32 = m == PqxBf16Mode::kAuto;
    for (size_t i = 0; i < L; ++i)
    {
        pqx_bf16_check_rotations(i, suhs[i].has_value(), svhs[i].has_value(), who);
        read.push_back(tensor_span(*suhs[i], who, kSuh[i], dev, at::kHalf, { K }, 16));
        read.push_back(tensor_span(*svhs[i], who, kSvh[i], dev, at::kHalf, { n_pad[i] }, 16));
        any_fp32 = any_fp32 || fp32_flags[i];
    }
    if (bias)
        read.push_back(tensor_span(*bias, who, "bias", dev, at::kBFloat16, { out_bf16.size(1) }, 2));

    // Scratch: the caller's buffers, else one allocation each. With every buffer given, the call allocates nothing
    // itself (exl3_gemm: see the top of this file).
    const auto opts = x_bf16.options();
    const at::Tensor x16 = x_fp16_buf ? *x_fp16_buf : at::empty({ M, K }, opts.dtype(at::kHalf));
    written.push_back(tensor_span(x16, who, "x_fp16_buf", dev, at::kHalf, { M, K }, 16));
    c10::optional<at::Tensor> scale;
    if (m == PqxBf16Mode::kAuto)
    {
        scale = scale_buf ? *scale_buf : at::empty({ M, 2 }, opts.dtype(at::kFloat));
        written.push_back(tensor_span(*scale, who, "scale_buf", dev, at::kFloat, { M, 2 }, 4));
    }
    const at::Tensor a_had = a_had_buf ? *a_had_buf : at::empty({ M, K }, opts.dtype(at::kHalf));
    written.push_back(tensor_span(a_had, who, "a_had_buf", dev, at::kHalf, { M, K }, 16));
    const at::Tensor c = c_buf ? *c_buf : at::empty({ M, max_n_pad }, opts.dtype(any_fp32 ? at::kFloat : at::kHalf));
    const bool c_float = c.defined() && c.scalar_type() == at::kFloat;
    TORCH_CHECK(c.defined() && (c_float || c.scalar_type() == at::kHalf), who, ": c_buf must be float32 or float16");
    written.push_back(tensor_span(c, who, "c_buf", dev, c.scalar_type(), std::vector<int64_t>(c.dim(), -1), 16));
    pqx_bf16_check_c_buf(c_float, c.numel() * c.element_size(), any_fp32, M, max_n_pad, who);
    pqx_bf16_check_disjoint(written.data(), written.size(), read.data(), read.size(), who);
    if (M == 0)
        return;

    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const auto launch = [&]
    {
        launch_rescale(m, x_bf16, suh_abs, suh_max, x16, scale, stream, who);
        const at::Tensor c_bytes = c.reshape({ -1 }).view(at::kByte);
        int64_t col = 0;
        for (size_t i = 0; i < L; ++i)
        {
            const bool leaf_fp32 = fp32_flags[i] || m == PqxBf16Mode::kAuto;
            at::Tensor c_i = c_bytes.narrow(0, 0, M * n_pad[i] * (leaf_fp32 ? 4 : 2))
                                 .view(leaf_fp32 ? at::kFloat : at::kHalf).view({ M, n_pad[i] });
            exl3_gemm(x16, trellises[i], c_i, suhs[i], a_had, svhs[i], -1, mcg, mul1, 0);
            const uint16_t* leaf_bias = bias ? ptr<uint16_t>(*bias) + col : nullptr;
            launch_unscale(c_i, ptr<float>(scale), leaf_bias, out_bf16, col, widths[i], stream, who);
            col += widths[i];
        }
    };
#if defined(USE_ROCM)
    // One parameter block per device: the calls of a device run one at a time, in the order of pqx_bf16_ordered
    static std::mutex mutexes[kPqxBf16MaxGemmDevices];
    static PqxBf16DeviceOrder<cudaStream_t, cudaEvent_t> orders[kPqxBf16MaxGemmDevices];
    const std::lock_guard<std::mutex> lock(mutexes[dev.index()]);
    RocmOrderOps ops{ static_cast<int>(dev.index()), who };
    pqx_bf16_ordered(orders[dev.index()], stream, ops, dev.index(), who, launch);
#else
    launch();
#endif
}

c10::optional<at::Tensor> pqx_bf16_rescale_had128(
    const at::Tensor& x_bf16,
    const std::vector<at::Tensor>& suhs,
    const at::Tensor& out_a_had,
    const at::Tensor& out_sa_part,
    const c10::optional<at::Tensor>& suh_abs,
    const c10::optional<at::Tensor>& suh_max,
    const std::string& mode,
    const c10::optional<at::Tensor>& out_scale)
{
    static const char* const kSuh[] = { "suhs[0]", "suhs[1]", "suhs[2]", "suhs[3]" };
    const char* who = "pqx_bf16_rescale_had128";
    const PqxBf16Mode m = pqx_bf16_mode(mode, who);
    const size_t S = suhs.size();
    TORCH_CHECK(S >= 1 && S <= static_cast<size_t>(kPqxEpiMaxSuh), who, ": give 1 to ", kPqxEpiMaxSuh, " suhs (got ", S, ")");
    const at::Device dev = device_of(x_bf16, who, "x_bf16");
    const at::cuda::CUDAGuard device_guard(dev);
    std::vector<PqxBf16Span> read = rescale_reads(x_bf16, suh_abs, suh_max, m, out_scale.has_value(), dev, who);
    const int64_t M = x_bf16.size(0), K = x_bf16.size(1), ns = static_cast<int64_t>(S);
    PqxRescaleHadParams p{};
    for (size_t j = 0; j < S; ++j)
    {
        read.push_back(tensor_span(suhs[j], who, kSuh[j], dev, at::kHalf, { K }, 8));
        p.suh[j] = ptr<uint16_t>(suhs[j]);
    }
    std::vector<PqxBf16Span> written{ tensor_span(out_a_had, who, "out_a_had", dev, at::kFloat, { ns, M, K }, 16),
                                      tensor_span(out_sa_part, who, "out_sa_part", dev, at::kFloat, { ns, M, K / 128 }, 4) };
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    c10::optional<at::Tensor> scale;
    if (m == PqxBf16Mode::kAuto)
    {
        if (out_scale)
            scale = *out_scale;
        else
        {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            const cudaError_t e = cudaStreamIsCapturing(stream, &st);
            TORCH_CHECK(e == cudaSuccess, who, ": cudaStreamIsCapturing failed: ", cudaGetErrorString(e));
            TORCH_CHECK(st == cudaStreamCaptureStatusNone, who, ": mode \"auto\" needs a preallocated out_scale of shape (",
                        M, ", 2) float32 under graph capture; the call allocates nothing while capturing");
            scale = at::empty({ M, 2 }, x_bf16.options().dtype(at::kFloat));
        }
        written.push_back(tensor_span(*scale, who, "out_scale", dev, at::kFloat, { M, 2 }, 4));
    }
    pqx_bf16_check_disjoint(written.data(), written.size(), read.data(), read.size(), who);
    if (M == 0)
        return scale;
    epi_check_waves(dev.index(), who);
    p.x = ptr<uint16_t>(x_bf16);
    p.suh_abs = m == PqxBf16Mode::kAuto ? ptr<float>(suh_abs) : nullptr;
    p.suh_max = m == PqxBf16Mode::kAuto ? ptr<float>(suh_max) : nullptr;
    p.scale = scale ? ptr<float>(*scale) : nullptr;
    p.a_had = ptr<float>(out_a_had);
    p.sa_part = ptr<float>(out_sa_part);
    p.M = M;
    p.K = K;
    p.num_suh = static_cast<int>(S);
    p.mode = static_cast<int>(m);
    const char* why = pqx_rescale_had128_launch(p, stream);
    TORCH_CHECK(why == nullptr, who, ": ", why ? why : "");
    return scale;
}

void pqx_stacked_gemv_bf16(
    const at::Tensor& a_had,
    const at::Tensor& sa_part,
    const std::vector<at::Tensor>& trellises,
    const std::vector<at::Tensor>& svhs,
    const std::vector<int64_t>& widths,
    const std::vector<int64_t>& col_offsets,
    const std::vector<int64_t>& a_had_idx,
    at::Tensor& out_bf16,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<std::vector<c10::optional<at::Tensor>>>& biases,
    const c10::optional<at::Tensor>& splitk_buf,
    int64_t ksplit)
{
    static const char* const kTrellis[] = { "trellises[0]", "trellises[1]", "trellises[2]", "trellises[3]" };
    static const char* const kSvh[] = { "svhs[0]", "svhs[1]", "svhs[2]", "svhs[3]" };
    static const char* const kBias[] = { "biases[0]", "biases[1]", "biases[2]", "biases[3]" };
    const char* who = "pqx_stacked_gemv_bf16";
    const int64_t int_max = std::numeric_limits<int>::max();
    const size_t L = trellises.size();
    TORCH_CHECK(L >= 1 && L <= static_cast<size_t>(kPqxEpiMaxLeaves), who, ": give 1 to ", kPqxEpiMaxLeaves,
                " trellises (got ", L, ")");
    TORCH_CHECK(svhs.size() == L && widths.size() == L && col_offsets.size() == L && a_had_idx.size() == L &&
                (!biases || biases->size() == L), who, ": svhs, widths, col_offsets, a_had_idx and biases need one entry ",
                "per trellis (", L, ")");
    const at::Device dev = device_of(a_had, who, "a_had");
    const at::cuda::CUDAGuard device_guard(dev);
    std::vector<PqxBf16Span> read{ tensor_span(a_had, who, "a_had", dev, at::kFloat, { -1, -1, -1 }, 16) };
    const int64_t ns = a_had.size(0), M = a_had.size(1), K = a_had.size(2);
    TORCH_CHECK(K > 0 && K % 128 == 0 && K <= kPqxEpiMaxK, who, ": a_had must be (num_suh, M, K) with K a positive multiple ",
                "of 128 and at most ", kPqxEpiMaxK, " (got K ", K, ")");
    read.push_back(tensor_span(sa_part, who, "sa_part", dev, at::kFloat, { ns, M, K / 128 }, 4));
    std::vector<PqxBf16Span> written{ tensor_span(out_bf16, who, "out_bf16", dev, at::kBFloat16, { M, -1 }, 2) };
    if (scale)
        read.push_back(tensor_span(*scale, who, "scale", dev, at::kFloat, { M, 2 }, 4));
    PqxStackedGemvDesc d{};
    int64_t weight_bytes = 0;
    for (size_t i = 0; i < L; ++i)
    {
        read.push_back(tensor_span(trellises[i], who, kTrellis[i], dev, at::kShort, { K / 16, -1, -1 }, 16));
        const int64_t tn = trellises[i].size(1), tile = trellises[i].size(2);
        TORCH_CHECK(tn > 0 && tn <= int_max / 16 && tile % 8 == 0 && tile / 8 >= kPqxEpiMinK2 && tile / 8 <= kPqxEpiMaxK2, who,
                    ": ", kTrellis[i], " must be (K / 16, n_pad / 16, 8 * k2) with k2 in [", kPqxEpiMinK2, ", ", kPqxEpiMaxK2,
                    "] (a mul1 tile of 1.5 to 6 bits) and n_pad fitting int (got ", trellises[i].sizes(), ")");
        TORCH_CHECK(widths[i] >= 0 && widths[i] <= int_max && col_offsets[i] >= 0 && col_offsets[i] <= int_max &&
                    a_had_idx[i] >= 0 && a_had_idx[i] <= int_max, who, ": widths, col_offsets and a_had_idx must be ",
                    "non-negative and fit int (leaf ", i, ")");
        read.push_back(tensor_span(svhs[i], who, kSvh[i], dev, at::kHalf, { tn * 16 }, 8));
        const c10::optional<at::Tensor> bias = biases ? (*biases)[i] : c10::nullopt;
        if (bias)
            read.push_back(tensor_span(*bias, who, kBias[i], dev, at::kBFloat16, { widths[i] }, 2));
        d.leaf[i] = { reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                      reinterpret_cast<const uint16_t*>(svhs[i].data_ptr()), ptr<uint16_t>(bias), static_cast<int>(tn * 16),
                      static_cast<int>(widths[i]), static_cast<int>(col_offsets[i]), static_cast<int>(tile / 8),
                      static_cast<int>(a_had_idx[i]), 0 };
        weight_bytes += K / 16 * tn * 16 * (tile / 8);
    }
    TORCH_CHECK(out_bf16.size(1) <= int_max, who, ": out_bf16.size(1) must fit int (got ", out_bf16.size(1), ")");
    pqx_bf16_check_disjoint(written.data(), written.size(), read.data(), read.size(), who);
    if (M == 0)
        return;
    d.num_leaves = static_cast<int>(L);
    d.M = static_cast<int>(pqx_imin(M, int_max));
    d.K = static_cast<int>(K);
    d.out_cols = static_cast<int>(out_bf16.size(1));
    d.num_suh = static_cast<int>(pqx_imin(ns, int_max));
    d.a_had = ptr<float>(a_had);
    d.sa_part = ptr<float>(sa_part);
    d.scale = ptr<float>(scale);
    d.out = ptr<uint16_t>(out_bf16);
    d.ksplit = 1;
    if (const char* why = pqx_epilogue_check_desc(d))   // the leaves, before the split is chosen or any buffer is made
        TORCH_CHECK(false, who, ": ", why);
    const char* why = nullptr;
    const int ks = pqx_epi_choose_ksplit(d.total_groups, K, M, weight_bytes, ksplit == 0 ? epi_num_sms(dev.index(), who) : 1,
                                         ksplit, &why);
    TORCH_CHECK(ks >= 1, who, ": ", why ? why : "");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    at::Tensor work;
    if (ks > 1)
    {
        const int64_t need = ks * M * static_cast<int64_t>(d.total_groups) * 512;
        if (splitk_buf)
        {
            work = *splitk_buf;
            written.push_back(tensor_span(work, who, "splitk_buf", dev, at::kFloat, std::vector<int64_t>(work.dim(), -1), 16));
            TORCH_CHECK(work.numel() * 4 >= need, who, ": splitk_buf holds ", work.numel() * 4, " bytes; ", need,
                        " are needed for ksplit ", ks, " (pqx_stacked_gemv_bf16_workspace_bytes)");
            pqx_bf16_check_disjoint(written.data(), written.size(), read.data(), read.size(), who);
        }
        else
        {
            cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
            const cudaError_t e = cudaStreamIsCapturing(stream, &st);
            TORCH_CHECK(e == cudaSuccess, who, ": cudaStreamIsCapturing failed: ", cudaGetErrorString(e));
            TORCH_CHECK(st == cudaStreamCaptureStatusNone, who, ": ksplit ", ks, " needs splitk_buf of ", need, " bytes under ",
                        "graph capture (pqx_stacked_gemv_bf16_workspace_bytes); the call allocates nothing while capturing");
            work = at::empty({ need / 4 }, a_had.options());
        }
        d.splitk = ptr<float>(work);
    }
    d.ksplit = ks;
    epi_check_waves(dev.index(), who);
    why = pqx_stacked_gemv_bf16_launch(d, stream);
    TORCH_CHECK(why == nullptr, who, ": ", why ? why : "");
}

int64_t pqx_stacked_gemv_bf16_workspace_bytes(
    int64_t M,
    int64_t K,
    const std::vector<int64_t>& n_pads,
    const std::vector<int64_t>& k2s,
    int64_t device,
    int64_t ksplit,
    int64_t num_sms)
{
    const char* who = "pqx_stacked_gemv_bf16_workspace_bytes";
    TORCH_CHECK(n_pads.size() == k2s.size(), who, ": n_pads and k2s need one entry per leaf (got ", n_pads.size(), " and ",
                k2s.size(), ")");
    const int64_t sms = num_sms > 0 ? num_sms : ksplit == 0 ? epi_num_sms(device, who) : 1;
    int64_t resolved = 0;
    const char* why = nullptr;
    const int64_t bytes = pqx_epi_workspace_bytes(M, K, n_pads.data(), k2s.data(), static_cast<int64_t>(n_pads.size()), sms,
                                                  ksplit, &resolved, &why);
    TORCH_CHECK(bytes >= 0, who, ": ", why ? why : "");
    return bytes;
}
