// SPDX-License-Identifier: MIT
// ExtRatesPlan: validation, scratch and launch policy of the extended-rate kernels.
// The kernels are adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp); see
// ext_rates_dev.cuh for the list of upstream files.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include "ext_rates_plan.h"
#include "ext_rates_dev.cuh"

using namespace ext_rates;

// hipify rewrites the std max and min calls of a .cu file to HIP's int-only global max and min, which
// truncate 64-bit operands (issue #6). Host code uses these, or an explicit comparison for a wider type.
static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int imin(int a, int b) { return a < b ? a : b; }

#define XR_CUDA(call)                                                                          \
    do {                                                                                       \
        cudaError_t e_ = (call);                                                               \
        TORCH_CHECK(e_ == cudaSuccess, "ExtRatesPlan: ", #call, ": ", cudaGetErrorString(e_)); \
    } while (0)

using XrKernel = void (*)(XrParams);

bool ext_rates_is_serving_k2(int64_t k2) { return k2 == 9 || k2 == 11 || k2 == 13; }
int ext_rates_is_hip() { return PQX_HIP; }
int ext_rates_stage_bufs() { return PQX_STAGE_BUFS; }
static bool is_recon_k2(int64_t k2) { return k2 >= 3 && k2 <= 13 && (k2 & 1); }

static XrKernel gemv_fn(int ka, bool one_row)
{
    switch (ka)
    {
        case 4: return one_row ? xr_gemv_kernel<4, 1> : xr_gemv_kernel<4, 4>;
        case 5: return one_row ? xr_gemv_kernel<5, 1> : xr_gemv_kernel<5, 4>;
        case 6: return one_row ? xr_gemv_kernel<6, 1> : xr_gemv_kernel<6, 4>;
    }
    TORCH_CHECK(false, "ExtRatesPlan: no dp4a kernel for K = ", ka, ".5");
    return nullptr;
}

static XrKernel mma_fn(int ka)
{
#if !XR_HIP
    switch (ka)
    {
        case 4: return xr_mma_kernel<4>;
        case 5: return xr_mma_kernel<5>;
        case 6: return xr_mma_kernel<6>;
    }
#endif
    TORCH_CHECK(false, "ExtRatesPlan: no tensor-core kernel for K = ", ka, ".5");
    return nullptr;
}

static XrKernel recon_fn(int ka)
{
    switch (ka)
    {
        case 1: return xr_recon_kernel<1>;
        case 2: return xr_recon_kernel<2>;
        case 3: return xr_recon_kernel<3>;
        case 4: return xr_recon_kernel<4>;
        case 5: return xr_recon_kernel<5>;
        case 6: return xr_recon_kernel<6>;
    }
    TORCH_CHECK(false, "ExtRatesPlan: no reconstruct kernel for K = ", ka, ".5");
    return nullptr;
}

// Static LDS of xr_gemv_kernel<KA, rows>: the per-warp slice stage plus the cross-warp reduction
static int64_t gemv_smem_bytes(int k2, int rows)
{
    return (int64_t) XR_WARPS * XR_STAGE_BUFS * 4 * 4 * k2 * 4 + (int64_t) XR_WARPS * rows * 64 * 4;
}

static uintptr_t addr(const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); }

// Raw-pointer contract of one plane: device, exact dtype, rank, contiguity, no lazy negation, alignment
static void check_plane(const at::Tensor& t, int device, at::ScalarType dtype, int64_t dim, size_t align, const char* name)
{
    TORCH_CHECK(t.is_cuda() && t.device().index() == device, "ExtRatesPlan: ", name, " must be on cuda:", device);
    TORCH_CHECK(t.scalar_type() == dtype, "ExtRatesPlan: ", name, " has dtype ", t.scalar_type(), ", need ", dtype);
    TORCH_CHECK(t.dim() == dim && t.is_contiguous(), "ExtRatesPlan: ", name, " must be contiguous with ", dim, " dims");
    TORCH_CHECK(!t.is_neg() && !t.is_conj(), "ExtRatesPlan: ", name, " has a lazy negation or conjugation bit");
    TORCH_CHECK(t.numel() > 0 && addr(t) % align == 0, "ExtRatesPlan: ", name, " is empty or not ", align, " B aligned");
}

static void check_disjoint(const at::Tensor& out, const at::Tensor& other, const char* name)
{
    if (!other.defined()) return;
    const uintptr_t a0 = addr(out), a1 = a0 + out.nbytes(), b0 = addr(other), b1 = b0 + other.nbytes();
    TORCH_CHECK(a1 <= b0 || b1 <= a0, "ExtRatesPlan: out overlaps ", name);
}

static cudaStream_t stream_of(int device) { return at::cuda::getCurrentCUDAStream(device).stream(); }

ExtRatesPlan::ExtRatesPlan(const c10::optional<at::Tensor>& trellis, const c10::optional<at::Tensor>& suh,
                           const c10::optional<at::Tensor>& svh, int64_t k2, int64_t in_features,
                           int64_t out_features, bool has_out_had, int64_t max_rows, double out_scale,
                           double out_scale2)
{
    TORCH_CHECK(trellis.has_value() && trellis->defined(), "ExtRatesPlan: trellis is required");
    TORCH_CHECK(suh.has_value() && suh->defined(), "ExtRatesPlan: suh is required (a null suh is refused)");
    TORCH_CHECK(trellis->is_cuda(), "ExtRatesPlan: trellis must be a CUDA tensor");
    device_ = (int) trellis->device().index();
    const at::cuda::OptionalCUDAGuard guard(trellis->device());

    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    XR_CUDA(cudaStreamIsCapturing(stream_of(device_), &st));
    TORCH_CHECK(st == cudaStreamCaptureStatusNone, "ExtRatesPlan: prepare is refused during CUDA graph capture");

    TORCH_CHECK(is_recon_k2(k2), "ExtRatesPlan: unsupported k2 = ", k2,
                " (K = k2 / 2: serve 4.5, 5.5, 6.5; reconstruct also 1.5, 2.5, 3.5)");
    TORCH_CHECK(in_features >= 1 && out_features >= 1 && in_features <= 32768 && out_features <= 32768,
                "ExtRatesPlan: in_features and out_features must be in 1..32768");
    TORCH_CHECK(max_rows >= 1 && max_rows <= XR_MAX_ROWS, "ExtRatesPlan: max_rows must be in 1..", XR_MAX_ROWS);
    const float f32_min = std::numeric_limits<float>::min();
    const float os1 = (float) out_scale, os2 = (float) out_scale2;
    TORCH_CHECK(std::isfinite(out_scale) && std::isfinite(out_scale2) &&
                std::isfinite(os1) && std::isfinite(os2) &&
                std::fabs(os1) >= f32_min && std::fabs(os2) >= f32_min,
                "ExtRatesPlan: out_scale and out_scale2 must be finite and normal (non-subnormal) in fp32");
    k2_ = (int) k2;
    in_f_ = (int) in_features; out_f_ = (int) out_features;
    in_pad_ = (in_f_ + 127) / 128 * 128; out_pad_ = (out_f_ + 127) / 128 * 128;
    max_rows_ = (int) max_rows;
    has_out_had_ = has_out_had;
    out_scale_ = (float) out_scale; out_scale2_ = (float) out_scale2;

    check_plane(*trellis, device_, at::kShort, 3, 16, "trellis");
    TORCH_CHECK(trellis->size(0) == in_pad_ / 16 && trellis->size(1) == out_pad_ / 16 &&
                trellis->size(2) == 8 * k2,
                "ExtRatesPlan: trellis shape ", trellis->sizes(), " is not [", in_pad_ / 16, ", ",
                out_pad_ / 16, ", ", 8 * k2, "] (non-128 padding or a rate other than k2 / 2)");
    check_plane(*suh, device_, at::kHalf, 1, 2, "suh");
    TORCH_CHECK(suh->numel() == in_pad_, "ExtRatesPlan: suh must have ", in_pad_, " elements");
    has_svh_ = svh.has_value() && svh->defined();
    TORCH_CHECK(has_svh_ || !has_out_had, "ExtRatesPlan: svh is required when has_out_had is true");
    if (has_svh_)
    {
        check_plane(*svh, device_, at::kHalf, 1, 2, "svh");
        TORCH_CHECK(svh->numel() == out_pad_, "ExtRatesPlan: svh must have ", out_pad_, " elements");
        svh_ = *svh;
        svh_ptr_ = addr(svh_);
    }
    trellis_ = *trellis;
    trellis_ptr_ = addr(trellis_);
    suh_ = *suh;
    suh_ptr_ = addr(suh_);

    cudaDeviceProp prop;
    XR_CUDA(cudaGetDeviceProperties(&prop, device_));
    sm_count_ = imax(1, prop.multiProcessorCount);
#if XR_HIP
    TORCH_CHECK(prop.warpSize == 32, "ExtRatesPlan: the kernels need 32-lane waves (RDNA wave32); device ", device_,
                " has warpSize ", prop.warpSize);
    TORCH_CHECK((size_t) gemv_smem_bytes(k2_, 4) <= prop.sharedMemPerBlock, "ExtRatesPlan: gemv needs ",
                gemv_smem_bytes(k2_, 4), " B of LDS per block, device ", device_, " has ", prop.sharedMemPerBlock);
#endif

    const auto f32 = at::TensorOptions().dtype(at::kFloat).device(trellis_.device());
    xh_ = at::zeros({ XR_MAX_ROWS, in_pad_ }, f32);
    if (!XR_HIP) xh16_ = at::zeros({ XR_MAX_ROWS, in_pad_ }, f32.dtype(at::kHalf));     // MMA operand only
    sa_part_ = at::zeros({ XR_MAX_ROWS, in_pad_ / 128 }, f32);
    row_scale_ = at::ones({ XR_MAX_ROWS }, f32);
    acc_ = at::zeros({ XR_KSPLIT_MAX, XR_MAX_ROWS, out_pad_ }, f32);
    TORCH_CHECK(addr(xh_) % 16 == 0 && (!xh16_.defined() || addr(xh16_) % 16 == 0) && addr(acc_) % 16 == 0,
                "ExtRatesPlan: scratch is not 16 B aligned");
}

void ExtRatesPlan::check_prepared() const
{
    auto verify = [&] (const at::Tensor& t, uintptr_t want_ptr, at::ScalarType dt, int64_t dim, size_t align,
                       const char* name)
    {
        TORCH_CHECK(t.defined(), "ExtRatesPlan: prepared ", name, " is undefined");
        check_plane(t, device_, dt, dim, align, name);
        TORCH_CHECK(addr(t) == want_ptr, "ExtRatesPlan: prepared ", name, " storage pointer changed after prepare");
        TORCH_CHECK(t.has_storage() && t.storage_offset() >= 0,
                    "ExtRatesPlan: prepared ", name, " has invalid storage after prepare");
        const size_t off_bytes = static_cast<size_t>(t.storage_offset()) * t.element_size();
        const size_t need_bytes = t.nbytes();
        const size_t cap_bytes = t.storage().nbytes();
        TORCH_CHECK(cap_bytes >= need_bytes && cap_bytes - need_bytes >= off_bytes,
                    "ExtRatesPlan: prepared ", name, " storage was shrunk after prepare");
    };
    verify(trellis_, trellis_ptr_, at::kShort, 3, 16, "trellis");
    TORCH_CHECK(trellis_.size(0) == in_pad_ / 16 && trellis_.size(1) == out_pad_ / 16 && trellis_.size(2) == 8 * k2_,
                "ExtRatesPlan: prepared trellis shape changed after prepare");
    verify(suh_, suh_ptr_, at::kHalf, 1, 2, "suh");
    TORCH_CHECK(suh_.numel() == in_pad_, "ExtRatesPlan: prepared suh length changed after prepare");
    if (has_svh_)
    {
        verify(svh_, svh_ptr_, at::kHalf, 1, 2, "svh");
        TORCH_CHECK(svh_.numel() == out_pad_, "ExtRatesPlan: prepared svh length changed after prepare");
    }
}

void ExtRatesPlan::poison_scratch()
{
    const float nan = std::numeric_limits<float>::quiet_NaN();
    xh_.fill_(nan); sa_part_.fill_(nan);
    if (xh16_.defined()) xh16_.fill_(nan);
    row_scale_.fill_(nan); acc_.fill_(nan);
}

std::map<std::string, int64_t> ExtRatesPlan::info() const
{
    return { { "k2", k2_ }, { "in_pad", in_pad_ }, { "out_pad", out_pad_ }, { "tile_words", 4 * k2_ },
             { "max_rows", max_rows_ }, { "sm_count", sm_count_ }, { "has_svh", has_svh_ },
             { "has_out_had", has_out_had_ }, { "ksplit_max", XR_KSPLIT_MAX },
             { "gemv_smem_bytes_rows1", gemv_smem_bytes(k2_, 1) }, { "gemv_smem_bytes_rows4", gemv_smem_bytes(k2_, 4) },
             { "stage_bufs", XR_STAGE_BUFS }, { "is_hip", XR_HIP }, { "has_mma", XR_HIP ? 0 : 1 },
             { "mma_smem_bytes", XR_HIP ? 0 : XR_WARPS * 2 * 4 * k2_ * 4 },
             { "recon_smem_bytes", XR_WARPS * 64 * 4 + XR_WARPS * 512 + 1024 } };
}

// ---- launch path: argument checks and launches only (no allocation, no copy, no host wait)

// k splits so that about two blocks per SM are active; a split keeps at least min_slices k slices
static int pick_ksplit(int tiles_k, int blocks_per_split, int min_slices, int sm_count)
{
    int s = (2 * sm_count + blocks_per_split - 1) / blocks_per_split;
    s = imin(s, imin(XR_KSPLIT_MAX, tiles_k / min_slices));
    return imax(s, 1);
}

void ExtRatesPlan::serve(const at::Tensor& x, const at::Tensor& out, bool tensor_core) const
{
    TORCH_CHECK(ext_rates_is_serving_k2(k2_), "ExtRatesPlan: serving needs k2 in {9, 11, 13} (k2 = ", k2_,
                "); K <= 3.5 belongs to stock exllamav3");
    check_prepared();
    check_plane(x, device_, at::kHalf, 2, 2, "x");
    TORCH_CHECK(x.size(1) == in_f_ && x.size(0) >= 1 && x.size(0) <= max_rows_,
                "ExtRatesPlan: x must be [1..", max_rows_, ", ", in_f_, "]");
    const at::ScalarType ot = out.scalar_type();
    TORCH_CHECK(ot == at::kHalf || ot == at::kBFloat16 || ot == at::kFloat,
                "ExtRatesPlan: out dtype ", ot, " is not fp16, bf16 or fp32");
    check_plane(out, device_, ot, 2, ot == at::kFloat ? 4 : 2, "out");
    TORCH_CHECK(out.size(0) == x.size(0) && out.size(1) == out_f_, "ExtRatesPlan: out must be [", x.size(0), ", ", out_f_, "]");
    check_disjoint(out, x, "x"); check_disjoint(out, trellis_, "trellis");
    check_disjoint(out, suh_, "suh"); check_disjoint(out, svh_, "svh");

    const at::cuda::OptionalCUDAGuard guard(trellis_.device());
    const cudaStream_t stream = stream_of(device_);
    const int ka = k2_ / 2;
    XrParams p = {};
    p.trellis = (const uint32_t*) trellis_.data_ptr();
    p.suh = (const half*) suh_.data_ptr();
    p.svh = has_svh_ ? (const half*) svh_.data_ptr() : nullptr;
    p.x = (const half*) x.data_ptr();
    p.out = out.data_ptr();
    p.xh = xh_.data_ptr<float>();
    p.xh16 = xh16_.defined() ? (half*) xh16_.data_ptr() : nullptr;
    p.sa_part = sa_part_.data_ptr<float>();
    p.row_scale = row_scale_.data_ptr<float>();
    p.acc = acc_.data_ptr<float>();
    p.m = (int) x.size(0); p.in_f = in_f_; p.out_f = out_f_; p.in_pad = in_pad_; p.out_pad = out_pad_;
    p.tiles_k = in_pad_ / 16; p.tiles_n = out_pad_ / 16;
    p.out_fmt = ot == at::kFloat ? XR_FMT_F32 : ot == at::kBFloat16 ? XR_FMT_BF16 : XR_FMT_F16;
    p.has_out_had = has_out_had_ ? 1 : 0;
    p.use_f16_sa = tensor_core ? 1 : 0;
    p.out_scale = out_scale_; p.out_scale2 = out_scale2_;

    xr_rot_kernel<<<dim3(p.m), XR_THREADS, 0, stream>>>(p);
    if (tensor_core)
    {
        p.kc = K_BIAS;
        p.ksplit = pick_ksplit(p.tiles_k, p.tiles_n / XR_WARPS, 4, sm_count_);
        XrKernel fn = mma_fn(ka);
        fn<<<dim3(p.tiles_n / XR_WARPS, p.ksplit), XR_THREADS, 0, stream>>>(p);
    }
    else
    {
        const bool one_row = p.m == 1;
        const int row_groups = one_row ? 1 : (p.m + 3) / 4;
        p.kc = K_RESID;
        p.ksplit = pick_ksplit(p.tiles_k, p.tiles_n / 4 * row_groups, XR_WARPS, sm_count_);
        XrKernel fn = gemv_fn(ka, one_row);
        fn<<<dim3(p.tiles_n / 4, p.ksplit, row_groups), XR_THREADS, 0, stream>>>(p);
    }
    xr_post_kernel<<<dim3(out_pad_ / 128, p.m), 32, 0, stream>>>(p);
    XR_CUDA(cudaPeekAtLastError());
}

void ExtRatesPlan::gemv(const at::Tensor& x, const at::Tensor& out) const { serve(x, out, false); }
void ExtRatesPlan::mma(const at::Tensor& x, const at::Tensor& out) const
{
    TORCH_CHECK(!XR_HIP, "ExtRatesPlan: mma is not implemented on HIP; use gemv (B <= max_rows) or reconstruct + hipBLAS for prefill");
    serve(x, out, true);
}

void ExtRatesPlan::reconstruct(const at::Tensor& out, int64_t fmt, const c10::optional<at::Tensor>& lut,
                               bool transposed) const
{
    TORCH_CHECK(fmt == XR_FMT_F16 || fmt == XR_FMT_BF16 || fmt == XR_FMT_U8_LUT,
                "ExtRatesPlan: reconstruct fmt must be 0 (fp16), 1 (bf16) or 2 (byte table)");
    const at::ScalarType ot = out.scalar_type();
    if (fmt == XR_FMT_F16) TORCH_CHECK(ot == at::kHalf, "ExtRatesPlan: fmt 0 needs an fp16 out, got ", ot);
    if (fmt == XR_FMT_BF16) TORCH_CHECK(ot == at::kBFloat16, "ExtRatesPlan: fmt 1 needs a bf16 out, got ", ot);
    if (fmt == XR_FMT_U8_LUT)
        TORCH_CHECK(ot == at::kChar || ot == at::kByte || ot == at::kFloat8_e4m3fn,
                    "ExtRatesPlan: fmt 2 needs an int8, uint8 or float8_e4m3fn out, got ", ot);
    check_plane(out, device_, ot, 2, 16, "out");
    const int64_t rows = transposed ? out_pad_ : in_pad_, cols = transposed ? in_pad_ : out_pad_;
    TORCH_CHECK(out.size(0) == rows && out.size(1) == cols, "ExtRatesPlan: out must be [", rows, ", ", cols, "]");
    check_prepared();
    check_disjoint(out, trellis_, "trellis");
    check_disjoint(out, suh_, "suh");
    if (has_svh_) check_disjoint(out, svh_, "svh");

    XrParams p = {};
    if (fmt == XR_FMT_U8_LUT)
    {
        TORCH_CHECK(lut.has_value() && lut->defined(), "ExtRatesPlan: fmt 2 needs lut [1024] uint8");
        check_plane(*lut, device_, at::kByte, 1, 4, "lut");
        TORCH_CHECK(lut->numel() == 1024, "ExtRatesPlan: lut must have 1024 elements");
        check_disjoint(out, *lut, "lut");
        p.lut = lut->data_ptr<uint8_t>();
    }
    const at::cuda::OptionalCUDAGuard guard(trellis_.device());
    p.trellis = (const uint32_t*) trellis_.data_ptr();
    p.out = out.data_ptr();
    p.in_pad = in_pad_; p.out_pad = out_pad_;
    p.tiles_k = in_pad_ / 16; p.tiles_n = out_pad_ / 16;
    p.out_fmt = (int) fmt;
    p.transposed = transposed ? 1 : 0;
    const int blocks = p.tiles_k * (p.tiles_n / XR_WARPS);
    XrKernel fn = recon_fn(k2_ / 2);
    fn<<<blocks, XR_THREADS, 0, stream_of(device_)>>>(p);
    XR_CUDA(cudaPeekAtLastError());
}
