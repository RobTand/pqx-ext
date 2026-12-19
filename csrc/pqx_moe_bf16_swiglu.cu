// SPDX-License-Identifier: MIT
// Kernels, launchers and entrypoints of the fused BF16 MoE activation and reduce of pqx_ext._C (contract, guards and
// device helpers in pqx_moe_bf16_swiglu.cuh). 256 threads per block, 32-lane warps (CUDA warps, RDNA wave32; the
// entrypoints check warpSize on ROCm). No allocation, no atomic operation, no grid barrier, no host synchronization, by-value
// parameters only: every launch is graph-capture safe.
//   pqx_moe_bf16_prep_kernel              one block per row: x16, and threads 0 .. topk - 1 map the row's slots
//   pqx_moe_swiglu_clamp_kernel           block (row, 8 chunks): one warp per 128 columns, 4 columns per lane
//   pqx_moe_weighted_reduce_bf16_kernel   block (row, 256 columns): the row's slots staged once in shared memory
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <string>
#include <tuple>

#include "pqx_moe_bf16_swiglu.cuh"

static __device__ __forceinline__ float pqx_moe_shfl_xor(float v, int m)
{
#if PQX_HIP
    return __shfl_xor(v, m, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, m);
#endif
}

__global__ void __launch_bounds__(kPqxMoeThreads) pqx_moe_bf16_prep_kernel(PqxMoePrepParams p)
{
    const int64_t row = blockIdx.x;
    const int32_t t = static_cast<int32_t>(threadIdx.x);
    if (t < p.topk)
        pqx_moe_prep_slot(p, row, t);
    const int32_t chunks = p.Hi / 8;
#pragma unroll 1
    for (int32_t c = t; c < chunks; c += kPqxMoeThreads)
        pqx_moe_prep_chunk(p, row, c);
}

// A warp leaves or stays as a whole (chunk and row are uniform in the warp), so the had128 shuffles see 32 lanes.
__global__ void __launch_bounds__(kPqxMoeThreads) pqx_moe_swiglu_clamp_kernel(PqxMoeSwigluParams p)
{
    const int64_t row = blockIdx.x;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int32_t chunk = static_cast<int32_t>(blockIdx.y) * (kPqxMoeThreads / 32) + static_cast<int32_t>(threadIdx.x >> 5);
    if (chunk >= p.I_pad / 128)
        return;
    const int32_t col = chunk * 128 + lane * 4;
    float a[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (p.down_suh == nullptr)
        pqx_moe_swiglu_core4(p, row, col, a);
    else
    {
        const int64_t local = p.sel[row];
        if (local >= 0 && local < p.local_E)
        {
            pqx_moe_swiglu_core4(p, row, col, a);
            pqx_moe_suh4(p, local, col, a);
            pqx_moe_had_local(a);
            PQX_MOE_UNROLL
            for (int i = 1; i < 32; i <<= 1)
            {
                const bool upper = (lane & i) != 0;
                PQX_MOE_UNROLL
                for (int j = 0; j < 4; ++j)
                    a[j] = pqx_moe_had_pair(a[j], pqx_moe_shfl_xor(a[j], i), upper);
            }
            PQX_MOE_UNROLL
            for (int j = 0; j < 4; ++j)
                a[j] = pqx_bf16_fmul_hw(a[j], kPqxMoeRScale);
        }
    }
    pqx_moe_store4(p, row, col, a);
}

__global__ void __launch_bounds__(kPqxMoeThreads) pqx_moe_weighted_reduce_bf16_kernel(PqxMoeReduceParams p)
{
    __shared__ int64_t s_row[kPqxMoeMaxTopk];
    __shared__ float s_w[kPqxMoeMaxTopk];
    const int64_t row = blockIdx.x;
    const int32_t t = static_cast<int32_t>(threadIdx.x);
    if (t < p.topk)
        pqx_moe_reduce_stage(p, row, t, s_row[t], s_w[t]);
    __syncthreads();
    const int32_t col = static_cast<int32_t>(blockIdx.y) * kPqxMoeThreads + t;
    if (col < p.H)
        p.out[row * p.out_stride + col] = pqx_moe_reduce_elem(p, row, col, s_row, s_w);
}

static const char* pqx_moe_launched()
{
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

const char* pqx_moe_bf16_prep_launch(const PqxMoePrepParams& p, cudaStream_t stream)
{
    if (const char* why = pqx_moe_bf16_prep_check(p))
        return why;
    if (p.bsz == 0)
        return nullptr;
    auto fn = pqx_moe_bf16_prep_kernel;
    fn<<<static_cast<unsigned>(p.bsz), kPqxMoeThreads, 0, stream>>>(p);
    return pqx_moe_launched();
}

const char* pqx_moe_swiglu_clamp_launch(const PqxMoeSwigluParams& p, cudaStream_t stream)
{
    if (const char* why = pqx_moe_swiglu_clamp_check(p))
        return why;
    if (p.rows == 0)
        return nullptr;
    const unsigned groups = static_cast<unsigned>((p.I_pad / 128 + kPqxMoeThreads / 32 - 1) / (kPqxMoeThreads / 32));
    auto fn = pqx_moe_swiglu_clamp_kernel;
    fn<<<dim3(static_cast<unsigned>(p.rows), groups), kPqxMoeThreads, 0, stream>>>(p);
    return pqx_moe_launched();
}

const char* pqx_moe_weighted_reduce_bf16_launch(const PqxMoeReduceParams& p, cudaStream_t stream)
{
    if (const char* why = pqx_moe_weighted_reduce_bf16_check(p))
        return why;
    if (p.bsz == 0)
        return nullptr;
    const unsigned groups = static_cast<unsigned>((p.H + kPqxMoeThreads - 1) / kPqxMoeThreads);
    auto fn = pqx_moe_weighted_reduce_bf16_kernel;
    fn<<<dim3(static_cast<unsigned>(p.bsz), groups), kPqxMoeThreads, 0, stream>>>(p);
    return pqx_moe_launched();
}

// ---- entrypoints
namespace {

int32_t moe_dtype(at::ScalarType s)
{
    switch (s)
    {
    case at::kFloat: return kPqxMoeF32;
    case at::kHalf: return kPqxMoeF16;
    case at::kBFloat16: return kPqxMoeBF16;
    case at::kInt: return kPqxMoeI32;
    case at::kLong: return kPqxMoeI64;
    default: return -1;
    }
}

// A dim-D operand (D = 1 or 2) on dev of one of the dtypes ok, with unit column stride, rows that do not overlap
// (packed: row stride == cols), and every element it spans inside its storage. Returns the row stride in elements (cols
// when rows <= 1). The descriptor checks of pqx_moe_bf16_swiglu.cuh then bound the extents, alignment and overlap.
int64_t moe_operand(const at::Tensor& t, const char* who, const char* name, const at::Device& dev, int64_t dim, bool packed,
                    std::initializer_list<at::ScalarType> ok)
{
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device() == dev, who, ": ", name, " must be a tensor on ", dev);
    std::string names;
    bool dtype = false;
    for (at::ScalarType s : ok)
    {
        dtype = dtype || t.scalar_type() == s;
        names += (names.empty() ? "" : " | ") + std::string(c10::toString(s));
    }
    TORCH_CHECK(dtype, who, ": ", name, " must be ", names, ", got ", t.scalar_type());
    TORCH_CHECK(t.dim() == dim, who, ": ", name, " must have ", dim, " dimensions, got ", t.sizes());
    TORCH_CHECK(!t.is_neg() && !t.is_conj() && t.has_storage() && t.storage_offset() >= 0, who, ": ", name,
                " must have storage, and not be a negated or conjugated view");
    const int64_t rows = dim == 2 ? t.size(0) : 1, cols = t.size(dim - 1);
    const int64_t rs = rows <= 1 ? cols : t.stride(0);
    TORCH_CHECK(cols <= 1 || t.stride(dim - 1) == 1, who, ": ", name, " must have unit column stride, got strides ", t.strides());
    TORCH_CHECK(rows <= 1 || (packed ? rs == cols : rs >= cols), who, ": ", name, packed ? " must be contiguous"
                : " must have a row stride of at least its width", ", got sizes ", t.sizes(), " strides ", t.strides());
    if (rows == 0 || cols == 0)
        return rs;
    TORCH_CHECK(rows <= kPqxMoeMaxRows * kPqxMoeMaxTopk && cols <= kPqxMoeMaxStride && rs <= kPqxMoeMaxStride, who, ": ", name,
                " is too large: sizes ", t.sizes(), " strides ", t.strides());
    const uint64_t elems = static_cast<uint64_t>(rows - 1) * static_cast<uint64_t>(rs) + static_cast<uint64_t>(cols);  // < 2^61
    const uint64_t off = static_cast<uint64_t>(t.storage_offset()), es = static_cast<uint64_t>(t.element_size());
    const uint64_t nbytes = static_cast<uint64_t>(t.storage().nbytes());
    TORCH_CHECK(off <= nbytes / es && elems <= nbytes / es - off, who, ": ", name, " exceeds its storage");
    return rs;
}

void moe_shape_is(const at::Tensor& t, at::IntArrayRef sizes, const char* who, const char* name)
{
    TORCH_CHECK(t.sizes() == sizes, who, ": ", name, " must have shape ", sizes, ", got ", t.sizes());
}

// The given output, or a new one when the stream is not capturing (pqx_moe_capture_check)
at::Tensor moe_output(const c10::optional<at::Tensor>& given, cudaStream_t stream, at::IntArrayRef sizes,
                      const at::TensorOptions& opts, const char* who, const char* refusal)
{
    if (given)
        return *given;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    const cudaError_t e = cudaStreamIsCapturing(stream, &st);
    TORCH_CHECK(e == cudaSuccess, who, ": cudaStreamIsCapturing failed: ", cudaGetErrorString(e));
    const char* why = pqx_moe_capture_check(false, st != cudaStreamCaptureStatusNone, refusal);
    TORCH_CHECK(why == nullptr, who, ": ", why ? why : "");
    return at::empty(sizes, opts);
}

void moe_check_waves(const at::Device& dev, const char* who)
{
#if PQX_HIP
    int warp = 0;
    const cudaError_t e = cudaDeviceGetAttribute(&warp, cudaDevAttrWarpSize, dev.index());
    TORCH_CHECK(e == cudaSuccess && warp == 32, who, ": the kernels need 32-lane waves; device ", dev, " has warpSize ", warp);
#else
    (void) dev;
    (void) who;
#endif
}

void moe_launched(const char* why, const char* who) { TORCH_CHECK(why == nullptr, who, ": ", why ? why : ""); }

int32_t moe_cols(int64_t n, const char* who, const char* name)
{
    TORCH_CHECK(n > 0 && n <= kPqxMoeMaxCols, who, ": ", name, " must be in [1, 2^20], got ", n);
    return static_cast<int32_t>(n);
}

}  // namespace

std::tuple<at::Tensor, at::Tensor, at::Tensor> pqx_moe_bf16_prep(
    const at::Tensor& x,
    const at::Tensor& topk_ids,
    const at::Tensor& topk_weights,
    const at::Tensor& g2l,
    int64_t local_E,
    int64_t Hi,
    const c10::optional<at::Tensor>& out_x16,
    const c10::optional<at::Tensor>& out_sel,
    const c10::optional<at::Tensor>& out_rw)
{
    const char* who = "pqx_moe_bf16_prep";
    TORCH_CHECK(x.defined() && x.is_cuda(), who, ": x must be a device tensor");
    const at::Device dev = x.device();
    const at::cuda::CUDAGuard device_guard(dev);
    PqxMoePrepParams p{};
    p.x_stride = moe_operand(x, who, "x", dev, 2, false, { at::kBFloat16, at::kHalf });
    p.ids_stride = moe_operand(topk_ids, who, "topk_ids", dev, 2, false, { at::kInt, at::kLong });
    p.w_stride = moe_operand(topk_weights, who, "topk_weights", dev, 2, false, { at::kFloat, at::kBFloat16, at::kHalf });
    moe_operand(g2l, who, "g2l", dev, 1, true, { at::kLong });
    const int64_t M = x.size(0), topk = topk_ids.size(1);
    p.H = moe_cols(x.size(1), who, "H (x.size(1))");
    TORCH_CHECK(Hi >= 0, who, ": Hi must be 0 (auto) or positive, got ", Hi);
    if (Hi == 0 && out_x16)
        TORCH_CHECK(out_x16->defined() && out_x16->dim() == 2, who, ": out_x16 must be a 2-D tensor");
    const int64_t hi = Hi > 0 ? Hi : out_x16 ? out_x16->size(1) : pqx_moe_pad128(p.H);
    p.Hi = moe_cols(hi, who, "Hi");
    TORCH_CHECK(topk >= 1 && topk <= kPqxMoeMaxTopk, who, ": topk_ids must be (M, topk) with topk in [1, 32], got ", topk_ids.sizes());
    p.topk = static_cast<int32_t>(topk);
    moe_shape_is(topk_ids, { M, topk }, who, "topk_ids");
    moe_shape_is(topk_weights, { M, topk }, who, "topk_weights");
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const at::Tensor x16 = moe_output(out_x16, stream, { M, hi }, x.options().dtype(at::kHalf), who,
                                      "give out_x16 (M, Hi) float16 under graph capture; the call allocates nothing while capturing");
    const at::Tensor sel = moe_output(out_sel, stream, { M, topk }, x.options().dtype(at::kLong), who,
                                      "give out_sel (M, topk) int64 under graph capture; the call allocates nothing while capturing");
    const at::Tensor rw = moe_output(out_rw, stream, { M, topk }, x.options().dtype(at::kHalf), who,
                                     "give out_rw (M, topk) float16 under graph capture; the call allocates nothing while capturing");
    moe_operand(x16, who, "out_x16", dev, 2, true, { at::kHalf });
    moe_operand(sel, who, "out_sel", dev, 2, true, { at::kLong });
    moe_operand(rw, who, "out_rw", dev, 2, true, { at::kHalf });
    moe_shape_is(x16, { M, hi }, who, "out_x16");
    moe_shape_is(sel, { M, topk }, who, "out_sel");
    moe_shape_is(rw, { M, topk }, who, "out_rw");
    p.x = x.data_ptr();
    p.x_dtype = moe_dtype(x.scalar_type());
    p.ids = topk_ids.data_ptr();
    p.ids_dtype = moe_dtype(topk_ids.scalar_type());
    p.w = topk_weights.data_ptr();
    p.w_dtype = moe_dtype(topk_weights.scalar_type());
    p.g2l = static_cast<const int64_t*>(g2l.data_ptr());
    p.global_E = g2l.size(0);
    p.local_E = local_E;
    p.x16 = static_cast<uint16_t*>(x16.data_ptr());
    p.sel = static_cast<int64_t*>(sel.data_ptr());
    p.rw = static_cast<uint16_t*>(rw.data_ptr());
    p.bsz = M;
    const char* why = pqx_moe_bf16_prep_check(p);
    TORCH_CHECK(why == nullptr, who, ": ", why ? why : "");
    if (M == 0)
        return { x16, sel, rw };
    moe_check_waves(dev, who);
    moe_launched(pqx_moe_bf16_prep_launch(p, stream), who);
    return { x16, sel, rw };
}

at::Tensor pqx_moe_swiglu_clamp(
    const at::Tensor& gate,
    const c10::optional<at::Tensor>& up,
    const std::string& layout,
    double limit,
    const c10::optional<at::Tensor>& slot_w,
    const c10::optional<at::Tensor>& sel,
    const c10::optional<at::Tensor>& down_suh,
    int64_t I_pad,
    const std::string& out_dtype,
    const c10::optional<at::Tensor>& out)
{
    const char* who = "pqx_moe_swiglu_clamp";
    TORCH_CHECK(gate.defined() && gate.is_cuda(), who, ": gate must be a device tensor");
    const at::Device dev = gate.device();
    const at::cuda::CUDAGuard device_guard(dev);
    const int32_t lay = layout == "separate" ? kPqxMoeSeparate : layout == "concat" ? kPqxMoeConcat
                      : layout == "interleave" ? kPqxMoeInterleave : -1;
    TORCH_CHECK(lay >= 0, who, ": layout must be \"separate\", \"concat\" or \"interleave\", got \"", layout, "\"");
    TORCH_CHECK(up.has_value() == (lay == kPqxMoeSeparate), who,
                lay == kPqxMoeSeparate ? ": layout \"separate\" needs up" : ": a packed layout takes no up (gate holds both halves)");
    TORCH_CHECK(std::isfinite(limit) && limit >= 0.0 && limit <= 3.4028234663852886e38 &&
                (limit == 0.0 || static_cast<float>(limit) > 0.0f), who,
                ": limit must be 0 (no clamp) or a positive float32 at most FLT_MAX, got ", limit);
    TORCH_CHECK(sel.has_value() == down_suh.has_value(), who, ": sel and down_suh go together (the fused down input)");
    TORCH_CHECK(out_dtype.empty() || out_dtype == "float16" || out_dtype == "bfloat16", who,
                ": out_dtype must be \"float16\" or \"bfloat16\", got \"", out_dtype, "\"");
    const int64_t g_stride = moe_operand(gate, who, "gate", dev, 2, false, { at::kFloat, at::kHalf, at::kBFloat16 });
    const int64_t rows = gate.size(0), width = gate.size(1);
    TORCH_CHECK(lay == kPqxMoeSeparate || width % 2 == 0, who, ": a packed gate must have an even width 2 I, got ", width);
    PqxMoeSwigluParams p{};
    p.rows = rows;
    p.I = moe_cols(lay == kPqxMoeSeparate ? width : width / 2, who, "I");
    p.in_dtype = moe_dtype(gate.scalar_type());
    TORCH_CHECK(I_pad >= 0, who, ": I_pad must be 0 (auto) or positive, got ", I_pad);
    if (out)
        TORCH_CHECK(out->defined() && out->dim() == 2, who, ": out must be a 2-D tensor");
    if (down_suh)
        TORCH_CHECK(down_suh->defined() && down_suh->dim() == 2, who, ": down_suh must be a 2-D tensor");
    const at::ScalarType od = !out_dtype.empty() ? (out_dtype == "bfloat16" ? at::kBFloat16 : at::kHalf)
                            : out ? out->scalar_type() : at::kHalf;
    const int64_t ip = I_pad > 0 ? I_pad : out ? out->size(1) : down_suh ? down_suh->size(1) : pqx_moe_pad128(p.I);
    p.I_pad = moe_cols(ip, who, "I_pad");
    const int64_t u_stride = up ? moe_operand(*up, who, "up", dev, 2, false, { gate.scalar_type() }) : g_stride;
    if (up)
        moe_shape_is(*up, { rows, p.I }, who, "up");
    if (const char* why = pqx_moe_swiglu_set_input(p, lay, gate.data_ptr(), up ? up->data_ptr() : nullptr, g_stride))
        TORCH_CHECK(false, who, ": ", why);
    p.u_stride = u_stride;
    if (slot_w)
    {
        moe_operand(*slot_w, who, "slot_w", dev, 1, true, { at::kFloat, at::kHalf, at::kBFloat16 });
        moe_shape_is(*slot_w, { rows }, who, "slot_w");
        p.slot_w = slot_w->data_ptr();
        p.w_dtype = moe_dtype(slot_w->scalar_type());
    }
    p.limit = static_cast<float>(limit);
    if (down_suh)
    {
        moe_operand(*sel, who, "sel", dev, 1, true, { at::kLong });
        moe_shape_is(*sel, { rows }, who, "sel");
        moe_operand(*down_suh, who, "down_suh", dev, 2, true, { at::kHalf });
        TORCH_CHECK(down_suh->size(0) >= 1 && down_suh->size(0) <= kPqxMoeMaxRows, who,
                    ": down_suh must have local_E in [1, 2^24 - 1], got ", down_suh->sizes());
        TORCH_CHECK(down_suh->size(1) == ip, who, ": down_suh must be (local_E, I_pad) with I_pad ", ip, ", got ", down_suh->sizes());
        p.sel = static_cast<const int64_t*>(sel->data_ptr());
        p.down_suh = static_cast<const uint16_t*>(down_suh->data_ptr());
        p.local_E = down_suh->size(0);
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const at::Tensor o = moe_output(out, stream, { rows, ip }, gate.options().dtype(od), who,
                                    "give out (rows, I_pad) under graph capture; the call allocates nothing while capturing");
    p.out_stride = moe_operand(o, who, "out", dev, 2, false, { od });
    moe_shape_is(o, { rows, ip }, who, "out");
    p.out = o.data_ptr();
    p.out_dtype = moe_dtype(od);
    const char* why = pqx_moe_swiglu_clamp_check(p);
    TORCH_CHECK(why == nullptr, who, ": ", why ? why : "");
    if (rows == 0)
        return o;
    moe_check_waves(dev, who);
    moe_launched(pqx_moe_swiglu_clamp_launch(p, stream), who);
    return o;
}

at::Tensor pqx_moe_weighted_reduce_bf16(
    const at::Tensor& expert_out,
    const at::Tensor& sel,
    const c10::optional<at::Tensor>& rw,
    const c10::optional<at::Tensor>& slot_map,
    bool pre_weighted,
    const c10::optional<at::Tensor>& scale,
    const c10::optional<at::Tensor>& shared,
    int64_t H,
    const c10::optional<at::Tensor>& out)
{
    const char* who = "pqx_moe_weighted_reduce_bf16";
    TORCH_CHECK(expert_out.defined() && expert_out.is_cuda(), who, ": expert_out must be a device tensor");
    const at::Device dev = expert_out.device();
    const at::cuda::CUDAGuard device_guard(dev);
    TORCH_CHECK(!(pre_weighted && rw), who, ": rw is not read when pre_weighted; give one of them");
    PqxMoeReduceParams p{};
    p.eo_stride = moe_operand(expert_out, who, "expert_out", dev, 2, false, { at::kFloat, at::kHalf });
    moe_operand(sel, who, "sel", dev, 2, true, { at::kLong });
    const int64_t M = sel.size(0), topk = sel.size(1);
    TORCH_CHECK(topk >= 1 && topk <= kPqxMoeMaxTopk, who, ": sel must be (M, topk) with topk in [1, 32], got ", sel.sizes());
    TORCH_CHECK(H >= 0, who, ": H must be 0 (auto) or positive, got ", H);
    if (H == 0 && out)
        TORCH_CHECK(out->defined() && out->dim() == 2, who, ": out must be a 2-D tensor");
    p.H = moe_cols(H > 0 ? H : out ? out->size(1) : expert_out.size(1), who, "H");
    TORCH_CHECK(expert_out.size(1) >= p.H, who, ": expert_out must have at least H = ", p.H, " columns, got ", expert_out.sizes());
    p.eo = expert_out.data_ptr();
    p.eo_dtype = moe_dtype(expert_out.scalar_type());
    p.eo_rows = expert_out.size(0);
    p.eo_cols = expert_out.size(1);
    p.sel = static_cast<const int64_t*>(sel.data_ptr());
    p.pre_weighted = pre_weighted ? 1 : 0;
    p.bsz = M;
    p.topk = static_cast<int32_t>(topk);
    if (rw)
    {
        moe_operand(*rw, who, "rw", dev, 2, true, { at::kHalf, at::kFloat });
        moe_shape_is(*rw, { M, topk }, who, "rw");
        p.rw = rw->data_ptr();
        p.rw_dtype = moe_dtype(rw->scalar_type());
    }
    if (slot_map)
    {
        moe_operand(*slot_map, who, "slot_map", dev, 2, true, { at::kLong });
        moe_shape_is(*slot_map, { M, topk }, who, "slot_map");
        p.slot_map = static_cast<const int64_t*>(slot_map->data_ptr());
    }
    if (scale)
    {
        moe_operand(*scale, who, "scale", dev, 2, true, { at::kFloat });
        moe_shape_is(*scale, { M, 2 }, who, "scale");
        p.scale = static_cast<const float*>(scale->data_ptr());
    }
    if (shared)
    {
        p.shared_stride = moe_operand(*shared, who, "shared", dev, 2, false, { at::kBFloat16, at::kFloat });
        moe_shape_is(*shared, { M, p.H }, who, "shared");
        p.shared = shared->data_ptr();
        p.shared_dtype = moe_dtype(shared->scalar_type());
    }
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev.index()).stream();
    const at::Tensor o = moe_output(out, stream, { M, p.H }, expert_out.options().dtype(at::kBFloat16), who,
                                    "give out (M, H) bfloat16 under graph capture; the call allocates nothing while capturing");
    p.out_stride = moe_operand(o, who, "out", dev, 2, false, { at::kBFloat16 });
    moe_shape_is(o, { M, p.H }, who, "out");
    p.out = static_cast<uint16_t*>(o.data_ptr());
    const char* why = pqx_moe_weighted_reduce_bf16_check(p);
    TORCH_CHECK(why == nullptr, who, ": ", why ? why : "");
    if (M == 0)
        return o;
    moe_check_waves(dev, who);
    moe_launched(pqx_moe_weighted_reduce_bf16_launch(p, stream), who);
    return o;
}
