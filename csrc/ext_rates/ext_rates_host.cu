// SPDX-License-Identifier: MIT
// ExtRatesPlan: validation, scratch and launch policy of the extended-rate kernels.
// The kernels are adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025 Turboderp); see
// ext_rates_dev.cuh for the list of upstream files.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <utility>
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

// ---- serving scratch (tools/test_csrc_guards.py compiles this block on the host with a stub buffer)
// One zeroed byte buffer per (device, stream), shared by the serving plans that use the stream and grown to the
// largest layout among them. In one serve call xr_rot_kernel writes the xh, xh16, sa_part and row_scale rows 0..m-1,
// and gemv or mma writes every acc element that xr_post_kernel reads. The rows >= m that gemv (up to a multiple of 4)
// and mma (all 16) read feed only acc rows that xr_post_kernel does not read, so plans that serve in stream order can
// share the buffer. A CUDA graph keeps the pointers of capture time: growing the buffer frees the old one, and a
// replay of a graph captured before the growth is a use after free. Recapture after a larger plan grows it.
struct ScratchLayout { size_t off[5] = {}, bytes[5] = {}, total = 0; };   // xh, xh16, sa_part, row_scale, acc

static ScratchLayout scratch_layout(int in_pad, int out_pad, bool is_hip)
{
    const size_t rows = XR_MAX_ROWS, in = (size_t) in_pad, out = (size_t) out_pad;
    const size_t bytes[5] = { rows * in * sizeof(float), is_hip ? 0 : rows * in * sizeof(uint16_t),
                              rows * (in / 128) * sizeof(float), rows * sizeof(float),
                              XR_KSPLIT_MAX * rows * out * sizeof(float) };
    ScratchLayout l;
    for (int i = 0; i < 5; ++i)
    {
        l.off[i] = l.total;
        l.bytes[i] = bytes[i];
        l.total += (bytes[i] + 255) / 256 * 256;   // 256 B aligned parts; the float4 loads need 16 B
    }
    return l;
}

// gemv and mma refuse k2 outside {9, 11, 13} and max_rows 0: such a plan is reconstruct-only and has no scratch
static bool needs_serving_scratch(int64_t k2, int64_t max_rows) { return max_rows > 0 && ext_rates_is_serving_k2(k2); }

template <class Buf>
class XrScratch
{
    struct Slot { std::mutex mu; Buf buf; size_t bytes = 0; };
    using Key = std::pair<int, uintptr_t>;
    // Immortal, and weak references only: no tensor is destroyed at process exit
    static std::mutex& pool_mu() { static auto* m = new std::mutex; return *m; }
    static std::map<Key, std::weak_ptr<Slot>>& pool() { static auto* p = new std::map<Key, std::weak_ptr<Slot>>; return *p; }

    // The live slot of key; a new one when create, else null. The deleter frees the buffer before it takes pool_mu,
    // and no slot dies while pool_mu is held: made is built before the lock (a failed allocation runs the deleter)
    // and, when not used, dies after it.
    static std::shared_ptr<Slot> shared(Key key, bool create)
    {
        std::shared_ptr<Slot> made, s;
        if (create)
            made.reset(new Slot, [key] (Slot* dead) {
                delete dead;
                std::lock_guard<std::mutex> lk2(pool_mu());
                const auto at = pool().find(key);
                if (at != pool().end() && at->second.expired()) pool().erase(at);
            });
        std::lock_guard<std::mutex> lk(pool_mu());
        const auto it = pool().find(key);
        if (it != pool().end()) s = it->second.lock();
        if (s || !made) return s;
        pool()[key] = made;
        return made;
    }

    std::shared_ptr<Slot> held(Key key)
    {
        std::lock_guard<std::mutex> lk(mu_);
        const auto it = held_.find(key);
        return it == held_.end() ? nullptr : it->second;
    }

    std::mutex mu_;
    std::map<Key, std::shared_ptr<Slot>> held_;   // the slots this plan keeps alive, per (device, stream)

public:
    // use(buf) with at least need bytes for (device, stream), under the slot lock, so the launches of two host
    // threads on one stream do not interleave. Outside capture it creates or grows the slot, allocating outside the
    // slot lock so a dispatch hook or allocator observer cannot re-enter s->mu (a failed alloc leaves the slot
    // unchanged; a replaced or unneeded buffer is freed after the lock). Under capture no device buffer is allocated
    // and a missing or smaller slot is refused without retaining it in held_.
    template <class Cap, class Alloc, class Use>
    void with(int device, uintptr_t stream, size_t need, Cap is_capturing, Alloc alloc, Use use)
    {
        const Key key{ device, stream };
        std::shared_ptr<Slot> s = held(key);
        const bool need_hold = !s;
        if (!s)
        {
            s = shared(key, !is_capturing());
            TORCH_CHECK(s, "ExtRatesPlan: this stream has no serving scratch under CUDA graph capture (need ", need,
                        " B); construct the plan, or run gemv or mma, on the capture stream before capture");
        }
        Buf spare;   // declared before lk so any replaced or unneeded buffer dies after s->mu unlocks
        {
            std::unique_lock<std::mutex> lk(s->mu);
            if (s->bytes < need)
            {
                TORCH_CHECK(!is_capturing(), "ExtRatesPlan: the serving scratch of this stream has ", s->bytes,
                            " B, need ", need, " B; it cannot grow under CUDA graph capture (construct the plan before capture)");
                lk.unlock();
                spare = alloc(need);
                lk.lock();
                if (s->bytes < need)
                {
                    TORCH_CHECK(!is_capturing(), "ExtRatesPlan: stream entered CUDA graph capture while growing "
                                "serving scratch (have ", s->bytes, " B, need ", need, " B)");
                    std::swap(s->buf, spare);
                    s->bytes = need;
                }
            }
            use(s->buf);
        }
        if (need_hold)
        {
            std::lock_guard<std::mutex> lk(mu_);
            held_.emplace(key, s);
        }
    }

    // (bytes, buffer) of the slot this plan holds for (device, stream); (0, empty) when it holds none
    std::pair<size_t, Buf> peek(int device, uintptr_t stream)
    {
        const std::shared_ptr<Slot> s = held({ device, stream });
        if (!s) return {};
        std::lock_guard<std::mutex> lk(s->mu);
        return { s->bytes, s->buf };
    }

    static size_t live_slots() { std::lock_guard<std::mutex> lk(pool_mu()); return pool().size(); }
};
// ---- end of serving scratch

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

static bool capturing(cudaStream_t stream)
{
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    XR_CUDA(cudaStreamIsCapturing(stream, &st));
    return st != cudaStreamCaptureStatusNone;
}

// ---- per-thread stream guard (tools/test_csrc_guards.py tests this predicate on the host)
#if defined(CUDA_API_PER_THREAD_DEFAULT_STREAM) || defined(HIP_API_PER_THREAD_DEFAULT_STREAM)
#error "ExtRatesPlan: per-thread default stream compilation aliases handle 0 across threads and breaks scratch isolation"
#endif

// hipify does not map cudaStreamPerThread. The per-thread default stream sentinel (0x2) has the same handle in every
// host thread even though each thread runs on its own stream, so keying shared scratch by it would alias concurrent work.
static bool is_per_thread_stream(cudaStream_t stream)
{
#if XR_HIP
    return stream == hipStreamPerThread;
#else
    return stream == cudaStreamPerThread;
#endif
}
// ---- end of per-thread stream guard

// use(buf, layout, stream) on the serving scratch of the current stream of device
template <class Use>
static void with_scratch(XrScratch<at::Tensor>& scratch, int device, int in_pad, int out_pad, Use use)
{
    const cudaStream_t stream = stream_of(device);
    TORCH_CHECK(!is_per_thread_stream(stream),
                "ExtRatesPlan: the per-thread default stream cannot use shared serving scratch; "
                "use the legacy default stream or an explicit stream");
    const ScratchLayout l = scratch_layout(in_pad, out_pad, XR_HIP);
    scratch.with(device, reinterpret_cast<uintptr_t>(stream), l.total,
                 [stream] () { return capturing(stream); },
                 [device] (size_t n) {
                     at::Tensor b = at::zeros({ (int64_t) n }, at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device));
                     TORCH_CHECK(addr(b) % 16 == 0, "ExtRatesPlan: scratch is not 16 B aligned");
                     return b;
                 },
                 [&] (const at::Tensor& buf) { use(buf, l, stream); });
}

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

    TORCH_CHECK(!capturing(stream_of(device_)), "ExtRatesPlan: prepare is refused during CUDA graph capture");

    TORCH_CHECK(is_recon_k2(k2), "ExtRatesPlan: unsupported k2 = ", k2,
                " (K = k2 / 2: serve 4.5, 5.5, 6.5; reconstruct also 1.5, 2.5, 3.5)");
    TORCH_CHECK(in_features >= 1 && out_features >= 1 && in_features <= 32768 && out_features <= 32768,
                "ExtRatesPlan: in_features and out_features must be in 1..32768");
    TORCH_CHECK(max_rows >= 0 && max_rows <= XR_MAX_ROWS, "ExtRatesPlan: max_rows must be in 0..", XR_MAX_ROWS);
    const bool serving = needs_serving_scratch(k2, max_rows);
    const float f32_min = std::numeric_limits<float>::min();
    const float os1 = (float) out_scale, os2 = (float) out_scale2;
    TORCH_CHECK(std::isfinite(out_scale) && std::isfinite(out_scale2) &&
                std::isfinite(os1) && std::isfinite(os2) &&
                std::abs(os1) >= f32_min && std::abs(os2) >= f32_min,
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
    TORCH_CHECK(!serving || (size_t) gemv_smem_bytes(k2_, 4) <= prop.sharedMemPerBlock, "ExtRatesPlan: gemv needs ",
                gemv_smem_bytes(k2_, 4), " B of LDS per block, device ", device_, " has ", prop.sharedMemPerBlock);
#endif

    if (!serving) return;
    scratch_ = std::make_shared<XrScratch<at::Tensor>>();
    with_scratch(*scratch_, device_, in_pad_, out_pad_, [] (const at::Tensor&, const ScratchLayout&, cudaStream_t) {});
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
    if (!scratch_) return;
    check_prepared();
    const at::cuda::CUDAGuard guard(device_);
    with_scratch(*scratch_, device_, in_pad_, out_pad_, [] (const at::Tensor& buf, const ScratchLayout&, cudaStream_t stream) {
        // Stream-ordered raw memset avoids ATen inplace dispatch (safe for inference-mode tensors and dispatch hooks).
        XR_CUDA(cudaMemsetAsync(buf.data_ptr(), 0xFF, (size_t) buf.nbytes(), stream));   // NaN in every fp32 and fp16 lane
    });
}

std::map<std::string, int64_t> ExtRatesPlan::info() const
{
    const auto [have, buf] = scratch_ ? scratch_->peek(device_, reinterpret_cast<uintptr_t>(stream_of(device_)))
                                      : std::pair<size_t, at::Tensor>();
    return { { "reconstruct_only", scratch_ ? 0 : 1 }, { "has_scratch", scratch_ ? 1 : 0 },
             { "scratch_need_bytes", scratch_ ? (int64_t) scratch_layout(in_pad_, out_pad_, XR_HIP).total : 0 },
             { "scratch_bytes", (int64_t) have }, { "scratch_ptr", buf.defined() ? (int64_t) addr(buf) : 0 },
             { "scratch_live_slots", (int64_t) XrScratch<at::Tensor>::live_slots() }, { "k2", k2_ }, { "in_pad", in_pad_ }, { "out_pad", out_pad_ }, { "tile_words", 4 * k2_ },
             { "max_rows", max_rows_ }, { "sm_count", sm_count_ }, { "has_svh", has_svh_ },
             { "has_out_had", has_out_had_ }, { "ksplit_max", XR_KSPLIT_MAX },
             { "gemv_smem_bytes_rows1", gemv_smem_bytes(k2_, 1) }, { "gemv_smem_bytes_rows4", gemv_smem_bytes(k2_, 4) },
             { "stage_bufs", XR_STAGE_BUFS }, { "is_hip", XR_HIP }, { "has_mma", XR_HIP ? 0 : 1 },
             { "mma_smem_bytes", XR_HIP ? 0 : XR_WARPS * 2 * 4 * k2_ * 4 },
             { "recon_smem_bytes", XR_WARPS * 64 * 4 + XR_WARPS * 512 + 1024 } };
}

// ---- launch path: argument checks and launches only (no copy, no host wait; a device allocation only on a stream
// whose serving scratch is missing or smaller, never under capture)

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
    TORCH_CHECK(scratch_, "ExtRatesPlan: a reconstruct-only plan (max_rows = 0) cannot run gemv or mma");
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

    const at::cuda::CUDAGuard guard(device_);
    const int ka = k2_ / 2;
    XrParams p = {};
    p.trellis = (const uint32_t*) trellis_.data_ptr();
    p.suh = (const half*) suh_.data_ptr();
    p.svh = has_svh_ ? (const half*) svh_.data_ptr() : nullptr;
    p.x = (const half*) x.data_ptr();
    p.out = out.data_ptr();
    p.m = (int) x.size(0); p.in_f = in_f_; p.out_f = out_f_; p.in_pad = in_pad_; p.out_pad = out_pad_;
    p.tiles_k = in_pad_ / 16; p.tiles_n = out_pad_ / 16;
    p.out_fmt = ot == at::kFloat ? XR_FMT_F32 : ot == at::kBFloat16 ? XR_FMT_BF16 : XR_FMT_F16;
    p.has_out_had = has_out_had_ ? 1 : 0;
    p.use_f16_sa = tensor_core ? 1 : 0;
    p.out_scale = out_scale_; p.out_scale2 = out_scale2_;

    with_scratch(*scratch_, device_, in_pad_, out_pad_, [&] (const at::Tensor& buf, const ScratchLayout& l, cudaStream_t stream) {
        uint8_t* base = buf.data_ptr<uint8_t>();
        p.xh = (float*) (base + l.off[0]);
        p.xh16 = l.bytes[1] ? (half*) (base + l.off[1]) : nullptr;   // MMA operand only (none on HIP)
        p.sa_part = (float*) (base + l.off[2]);
        p.row_scale = (float*) (base + l.off[3]);
        p.acc = (float*) (base + l.off[4]);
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
    });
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
