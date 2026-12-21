// SPDX-License-Identifier: MIT
// Atgq1LinearPlan: validation, workspace layout and launch policy of the ATGQ serving kernels (pqx_ext._atgq).
// Every call runs on the current stream of the plan device, allocates nothing and never synchronizes.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>
#include "atgq/atgq_plan.h"
#include "atgq/atgq_mma.cuh"

#define ATGQ_CUDA(call)                                                                          \
    do {                                                                                         \
        const cudaError_t e_ = (call);                                                           \
        TORCH_CHECK(e_ == cudaSuccess, "pqx_ext._atgq: ", #call, ": ", cudaGetErrorString(e_));  \
    } while (0)

static void atgq_launched(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

using AtgqKernel = void (*)(AtgqLinearParams);

static cudaStream_t atgq_stream(int device) { return at::cuda::getCurrentCUDAStream(device).stream(); }

int atgq_is_hip() { return PQX_HIP; }

std::string atgq1_target(int64_t device)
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
        cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(&atgq_codeword)) != cudaSuccess)
    {
        (void) cudaGetLastError();
        return "";
    }
    if (prop.warpSize != 32) return "";
#if PQX_HIP
    return std::string(prop.gcnArchName).rfind("gfx1201", 0) == 0 ? "gfx1201" : "";
#else
    return prop.major == 12 && prop.minor == 1 && fa.binaryVersion == 121 ? "sm_121a" : "";
#endif
}

static int target_code(const std::string& t) { return t == "sm_121a" ? kAtgqTargetSm121a : t == "gfx1201" ? kAtgqTargetGfx1201 : kAtgqTargetNone; }

// A dense, contiguous, plain tensor of one of two dtypes on device, with the given sizes (-1: any)
static void check_tensor(const at::Tensor& t, const char* name, std::initializer_list<at::ScalarType> dtypes,
                         std::initializer_list<int64_t> sizes, int device, int64_t align)
{
    TORCH_CHECK(t.defined() && t.is_cuda() && t.device().index() == device, "Atgq1: ", name, " must be on cuda:", device);
    bool ok_dtype = false;
    for (const auto d : dtypes) ok_dtype = ok_dtype || t.scalar_type() == d;
    TORCH_CHECK(ok_dtype, "Atgq1: ", name, " has dtype ", t.scalar_type());
    TORCH_CHECK(t.dim() == static_cast<int64_t>(sizes.size()), "Atgq1: ", name, " must have ", sizes.size(), " dims");
    int i = 0;
    for (const auto s : sizes)
    {
        TORCH_CHECK(s < 0 || t.size(i) == s, "Atgq1: ", name, " dim ", i, " is ", t.size(i), ", want ", s);
        ++i;
    }
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage() && t.storage_offset() >= 0,
                "Atgq1: ", name, " must be a contiguous plain tensor");
    TORCH_CHECK(t.numel() == 0 || reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, "Atgq1: ", name,
                " must be ", align, " B aligned");
    TORCH_CHECK((t.storage_offset() + t.numel()) * t.element_size() <= static_cast<int64_t>(t.storage().nbytes()),
                "Atgq1: ", name, " exceeds its storage");
}

static PqxEpiSpan span_of(const at::Tensor& t, const char* name)
{
    return pqx_epi_span(t.defined() ? t.data_ptr() : nullptr, t.defined() ? t.numel() * t.element_size() : 0, 1, name);
}

static void check_disjoint(std::initializer_list<PqxEpiSpan> written, const std::vector<PqxEpiSpan>& read, const char* who)
{
    std::vector<PqxEpiSpan> w(written);
    const char* why = pqx_epi_check_spans(w.data(), static_cast<int>(w.size()), read.data(), static_cast<int>(read.size()));
    TORCH_CHECK(why == nullptr, who, ": ", why);
}

static void refuse_capture(int device, const char* who)
{
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    ATGQ_CUDA(cudaStreamIsCapturing(atgq_stream(device), &st));
    TORCH_CHECK(st == cudaStreamCaptureStatusNone, who, ": construct the plan outside graph capture");
}

void atgq_codeword_into(const at::Tensor& out)
{
    TORCH_CHECK(out.defined() && out.is_cuda(), "atgq_codeword_into: out must be a device tensor");
    const int device = out.device().index();
    check_tensor(out, "out", {at::kHalf}, {65536}, device, 4);
    const at::cuda::CUDAGuard guard(out.device());
    atgq_codeword<<<128, kAtgqThreads, 0, atgq_stream(device)>>>(reinterpret_cast<uint32_t*>(out.data_ptr()));
    atgq_launched("atgq_codeword_into");
}

Atgq1LinearPlan::Atgq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                                 const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2)
{
    const size_t J = trellises.size();
    TORCH_CHECK(J >= 1 && J <= kAtgqMaxLeaves && su.size() == J && sv.size() == J && k2.size() == J,
                "Atgq1LinearPlan: give 1 to 4 (trellis, su, sv, k2) leaves");
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), "Atgq1LinearPlan: trellis must be a device tensor");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, "Atgq1LinearPlan");
    target_ = target_code(atgq1_target(device_));
    TORCH_CHECK(target_ != kAtgqTargetNone, "Atgq1LinearPlan: this build has no native ATGQ code for cuda:", device_,
                " (sm_121a or gfx1201)");
    ATGQ_CUDA(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    shape_.num_leaves = static_cast<int>(J);
    shape_.K = su[0].defined() ? su[0].numel() : 0;
    for (size_t i = 0; i < J; ++i)
    {
        shape_.k2[i] = k2[i];
        shape_.n[i] = sv[i].defined() ? sv[i].numel() : 0;
    }
    const char* why = atgq_check_shape(shape_);
    TORCH_CHECK(why == nullptr, "Atgq1LinearPlan: ", why);
    const auto sdt = su[0].scalar_type();
    TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16, "Atgq1LinearPlan: su and sv must be F16 or BF16");
    scale_bf16_ = sdt == at::kBFloat16;
    for (size_t i = 0; i < J; ++i)
    {
        const int64_t K = shape_.K, N = shape_.n[i];
        check_tensor(trellises[i], "trellis", {at::kShort}, {K / 16, N / 16, 8 * k2[i]}, device_, 16);
        check_tensor(su[i], "su", {sdt}, {K}, device_, 2);
        check_tensor(sv[i], "sv", {sdt}, {N}, device_, 2);
        su_idx_[i] = static_cast<int>(i);
        for (size_t j = 0; j < i; ++j)
            if (su_idx_[j] == static_cast<int>(j) && su[j].view(at::kShort).equal(su[i].view(at::kShort)))
            {
                su_idx_[i] = su_idx_[j];
                break;
            }
    }
    int row[kAtgqMaxLeaves] = {}, distinct = 0;          // the exponent row of each first leaf of an su, in leaf order
    for (size_t i = 0; i < J; ++i)
        if (su_idx_[i] == static_cast<int>(i)) row[i] = distinct++;
    for (size_t i = 0; i < J; ++i) su_idx_[i] = row[su_idx_[i]];
    shape_.num_su = distinct;
    trellises_ = trellises;
    su_ = su;
    sv_ = sv;
}

int64_t Atgq1LinearPlan::workspace_bytes(int64_t rows, int64_t selected) const
{
    TORCH_CHECK(rows >= 0 && rows <= kAtgqI32Max, "Atgq1LinearPlan.workspace_bytes: rows must be in [0, 2^31)");
    TORCH_CHECK(selected >= -1, "Atgq1LinearPlan.workspace_bytes: selected must be -1 (full plan) or >= 0");
    if (selected >= 0)
    {
        TORCH_CHECK(shape_.num_leaves == 1, "Atgq1LinearPlan.workspace_bytes: selected columns need a single-leaf plan");
        return 0;                                   // the column route keeps every partial sum in registers
    }
    return atgq_workspace_bytes(shape_, rows, num_sms_);
}

void Atgq1LinearPlan::decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const
{
    const char* who = "Atgq1LinearPlan.decode_tiles_into";
    TORCH_CHECK(shape_.num_leaves == 1, who, ": needs a single-leaf plan");
    check_tensor(tile_ids, "tile_ids", {at::kInt}, {-1}, device_, 4);
    const int64_t G = tile_ids.size(0), K = shape_.K;
    check_tensor(out, "out", {at::kHalf}, {G, K, 16}, device_, 4);
    if (G == 0) return;
    check_disjoint({span_of(out, "out")}, {span_of(tile_ids, "tile_ids"), span_of(trellises_[0], "trellis"),
                                           span_of(su_[0], "su"), span_of(sv_[0], "sv")}, who);
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const int64_t tiles_k = K / 16, per = (kAtgqI32Max / tiles_k) * kAtgqWarps;   // ids per launch: grid.x fits int32
    for (int64_t g0 = 0; g0 < G; g0 += per)
    {
        AtgqTilesParams p;
        p.trellis = reinterpret_cast<const uint32_t*>(trellises_[0].data_ptr());
        p.ids = tile_ids.data_ptr<int32_t>() + g0;
        p.out = reinterpret_cast<uint16_t*>(out.data_ptr()) + g0 * K * 16;
        p.g = G - g0 < per ? G - g0 : per;
        p.tiles_k = static_cast<int>(tiles_k);
        p.tiles_n = static_cast<int>(shape_.n[0] / 16);
        p.k2 = static_cast<int>(shape_.k2[0]);
        const int64_t blocks = (p.g * tiles_k + kAtgqWarps - 1) / kAtgqWarps;
        atgq_decode_tiles<<<static_cast<unsigned>(blocks), kAtgqThreads, 0, atgq_stream(device_)>>>(p);
        atgq_launched(who);
    }
}

// The checked operands of a run or columns call: x [M, K], out [M, width] (x.dtype or F32), bias [n_total] (out.dtype)
struct Atgq1LinearPlan::Call
{
    AtgqLinearParams p{};
    int64_t M = 0;
    std::vector<PqxEpiSpan> read;
};

Atgq1LinearPlan::Call Atgq1LinearPlan::prepare(const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias,
                                               int64_t width, const char* who) const
{
    Call c;
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, shape_.K}, device_, 16);
    c.M = x.size(0);
    TORCH_CHECK(c.M <= kAtgqI32Max, who, ": M must fit int32");
    check_tensor(out, "out", {x.scalar_type(), at::kFloat}, {c.M, width}, device_, 4);
    const at::Tensor b = bias.has_value() ? *bias : at::Tensor();
    if (b.defined()) check_tensor(b, "bias", {out.scalar_type()}, {atgq_total_n(shape_)}, device_, 2);
    AtgqLinearParams& p = c.p;
    int group = 0;
    int64_t col = 0;
    for (int i = 0; i < shape_.num_leaves; ++i)
    {
        p.leaf[i] = AtgqLeaf{reinterpret_cast<const uint32_t*>(trellises_[i].data_ptr()),
                             reinterpret_cast<const uint16_t*>(su_[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv_[i].data_ptr()),
                             static_cast<int>(shape_.n[i]), static_cast<int>(col), static_cast<int>(shape_.k2[i]), su_idx_[i], group};
        group += static_cast<int>((shape_.n[i] + kAtgqGroupCols - 1) / kAtgqGroupCols);
        col += shape_.n[i];
        c.read.push_back(span_of(trellises_[i], "trellis"));
        c.read.push_back(span_of(su_[i], "su"));
        c.read.push_back(span_of(sv_[i], "sv"));
    }
    for (int i = shape_.num_leaves; i < kAtgqMaxLeaves; ++i) p.leaf[i] = p.leaf[0];
    c.read.push_back(span_of(x, "x"));
    c.read.push_back(span_of(b, "bias"));
    p.x = reinterpret_cast<const uint16_t*>(x.data_ptr());
    p.bias = b.defined() ? b.data_ptr() : nullptr;
    p.out = out.data_ptr();
    p.m = static_cast<int>(c.M);
    p.k = static_cast<int>(shape_.K);
    p.num_leaves = shape_.num_leaves;
    p.num_su = shape_.num_su;
    p.ksplit = 1;
    p.x_bf16 = x.scalar_type() == at::kBFloat16;
    p.scale_bf16 = scale_bf16_;
    p.out_fmt = out.scalar_type() == at::kFloat ? kAtgqOutF32 : p.x_bf16 ? kAtgqOutBF16 : kAtgqOutF16;
    p.n_total = static_cast<int>(atgq_total_n(shape_));
    p.total_groups = group;
    return c;
}

void Atgq1LinearPlan::run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work,
                               const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Atgq1LinearPlan.run_into";
    Call c = prepare(x, out, bias, atgq_total_n(shape_), who);
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kAtgqWorkAlign);
    if (c.M == 0) return;
    const AtgqWork w = atgq_work(shape_, c.M, num_sms_);
    TORCH_CHECK(work.numel() >= w.total, who, ": work has ", work.numel(), " bytes, the call needs ", w.total);
    check_disjoint({span_of(out, "out"), pqx_epi_span(work.data_ptr(), w.total, 1, "work")}, c.read, who);
    AtgqLinearParams& p = c.p;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = atgq_stream(device_);
    if (c.M <= kAtgqMGemv)
    {
        p.ksplit = w.ksplit;
        p.partials = w.ksplit > 1 ? reinterpret_cast<float*>(work.data_ptr()) : nullptr;
        const dim3 grid(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit));
        const AtgqKernel gemv = c.M == 1 ? atgq_gemv_r1 : c.M == 2 ? atgq_gemv_r2 : atgq_gemv_r4;
        gemv<<<grid, kAtgqThreads, 0, st>>>(p);
        atgq_launched(who);
        if (p.ksplit > 1)
        {
            atgq_splitk_reduce<<<static_cast<unsigned>((c.M * p.n_total + kAtgqThreads - 1) / kAtgqThreads), kAtgqThreads, 0, st>>>(p);
            atgq_launched(who);
        }
        return;
    }
    p.row_exp = reinterpret_cast<int32_t*>(work.data_ptr());
    atgq_row_exp<<<static_cast<unsigned>((c.M * p.num_su + kAtgqWarps - 1) / kAtgqWarps), kAtgqThreads, 0, st>>>(p);
    atgq_launched(who);
    const int bm = c.M <= 16 ? 16 : c.M <= 256 ? 64 : 128;
    const int64_t row_blocks = (c.M + bm - 1) / bm;
    TORCH_CHECK(row_blocks <= 65535, who, ": M is too large for one launch");
    const dim3 grid(static_cast<unsigned>(p.total_groups), static_cast<unsigned>(row_blocks));
    const AtgqKernel mma = bm == 16 ? atgq_mma_small : bm == 64 ? atgq_mma_tiled_c2 : atgq_mma_tiled_c1;
    mma<<<grid, kAtgqThreads, 0, st>>>(p);
    atgq_launched(who);
}

void Atgq1LinearPlan::columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                                   const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Atgq1LinearPlan.columns_into";
    TORCH_CHECK(shape_.num_leaves == 1, who, ": needs a single-leaf plan");
    TORCH_CHECK(ids.defined() && (ids.dim() == 1 || ids.dim() == 2), who, ": ids must be I32 [S] or [M, S]");
    const int64_t S = ids.size(-1);
    Call c = prepare(x, out, bias, S, who);
    check_tensor(ids, "ids", {at::kInt}, ids.dim() == 1 ? std::initializer_list<int64_t>{S} : std::initializer_list<int64_t>{c.M, S},
                 device_, 4);
    if (work.defined() && work.numel()) check_tensor(work, "work", {at::kByte}, {-1}, device_, kAtgqWorkAlign);
    if (c.M == 0 || S == 0) return;
    TORCH_CHECK(c.M * S <= kAtgqI32Max * static_cast<int64_t>(kAtgqWarps), who, ": M * S is too large for one launch");
    c.read.push_back(span_of(ids, "ids"));
    check_disjoint({span_of(out, "out")}, c.read, who);
    AtgqColumnsParams q{c.p.leaf[0], c.p.x, ids.data_ptr<int32_t>(), c.p.bias, c.p.out, c.p.m, c.p.k, static_cast<int>(S),
                        ids.dim() == 2, c.p.x_bf16, c.p.scale_bf16, c.p.out_fmt};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    atgq_columns<<<static_cast<unsigned>((c.M * S + kAtgqWarps - 1) / kAtgqWarps), kAtgqThreads, 0, atgq_stream(device_)>>>(q);
    atgq_launched(who);
}

std::vector<at::Tensor> Atgq1LinearPlan::resident_tensors() const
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

std::map<std::string, int64_t> Atgq1LinearPlan::info() const
{
    return {{"abi", kAtgq1AbiVersion}, {"target", target_}, {"m_gemv", kAtgqMGemv}, {"lut", 0},
            {"group_cols", kAtgqGroupCols}, {"tile_bm_small", 16}, {"tile_bm_c2", 64}, {"tile_bm_c1", 128}, {"num_leaves", shape_.num_leaves}, {"k", shape_.K},
            {"n_total", atgq_total_n(shape_)}, {"num_su", shape_.num_su}, {"num_sms", num_sms_},
            {"scale_bf16", scale_bf16_}, {"device", device_}};
}
