// SPDX-License-Identifier: MIT
// Atgq1LinearPlan: validation, workspace layout and launch policy of the ATGQ serving kernels (pqx_ext._atgq).
// Every call runs on the current stream of the plan device, allocates nothing and never synchronizes.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <string>
#include "atgq/atgq_plan.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <ATen/ops/empty.h>
#include <array>
#include <numeric>
#include <tuple>
#include "atgq/atgq_mma.cuh"
#include "atgq/atgq_moe.cuh"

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

// A dense, contiguous, plain tensor of one of the dtypes on device, with the given sizes (-1: any), base alignment and
// a storage that holds it. Public operands need 16 B alignment (WS2 ABI v1); the workspace needs 256 B.
static void check_tensor(const at::Tensor& t, const char* name, std::initializer_list<at::ScalarType> dtypes,
                         std::initializer_list<int64_t> sizes, int device, int64_t align = 16)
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

static void check_disjoint(const PqxEpiSpan* w, int nw, const PqxEpiSpan* r, int nr, const char* who)
{
    const char* why = pqx_epi_check_spans(w, nw, r, nr);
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
    check_tensor(out, "out", {at::kHalf}, {65536}, device);
    const at::cuda::CUDAGuard guard(out.device());
    atgq_codeword<<<128, kAtgqThreads, 0, atgq_stream(device)>>>(reinterpret_cast<uint32_t*>(out.data_ptr()));
    atgq_launched("atgq_codeword_into");
}

Atgq1LinearPlan::Atgq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                                 const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2)
{
    const char* who = "Atgq1LinearPlan";
    const size_t J = trellises.size();
    TORCH_CHECK(J >= 1 && J <= kAtgqMaxLeaves && su.size() == J && sv.size() == J && k2.size() == J,
                who, ": give 1 to 4 (trellis, su, sv, k2) leaves");
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellis must be a device tensor");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    target_ = target_code(atgq1_target(device_));
    TORCH_CHECK(target_ != kAtgqTargetNone, who, ": this build has no native ATGQ code for cuda:", device_, " (sm_121a or gfx1201)");
    ATGQ_CUDA(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    slots_.sms = num_sms_;
    const AtgqKernel gemvs[4] = {atgq_gemv_r1, atgq_gemv_r2, atgq_gemv_r4, atgq_gemv_r8};
    const AtgqKernel mmas[3] = {atgq_mma_small, atgq_mma_tiled_c2, atgq_mma_tiled_c1};
    for (int i = 0; i < 7; ++i)                                       // the split-K choice fills these slots
    {
        const AtgqKernel k = i < 4 ? gemvs[i] : mmas[i - 4];
        int occ = 0;
        ATGQ_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, k, kAtgqThreads, 0));
        (i < 4 ? slots_.gemv[i] : slots_.mma[i - 4]) = static_cast<int64_t>(num_sms_) * (occ > 0 ? occ : 1);
    }
    shape_.num_leaves = static_cast<int>(J);
    shape_.K = su[0].defined() ? su[0].numel() : 0;
    for (size_t i = 0; i < J; ++i)
    {
        shape_.k2[i] = k2[i];
        shape_.n[i] = sv[i].defined() ? sv[i].numel() : 0;
    }
    const char* why = atgq_check_shape(shape_);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    int rep[kAtgqMaxLeaves] = {}, row[kAtgqMaxLeaves] = {}, distinct = 0, group = 0, col = 0;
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
        leaf_[i] = AtgqLeaf{reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                            reinterpret_cast<const uint16_t*>(su[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv[i].data_ptr()),
                            static_cast<int>(N), col, static_cast<int>(k2[i]), row[rep[i]], group, sdt == at::kBFloat16};
        group += static_cast<int>(atgq_cdiv(N, kAtgqGroupCols));
        col += static_cast<int>(N);
        planes_[3 * i] = span_of(trellises[i], "trellis");
        planes_[3 * i + 1] = span_of(su[i], "su");
        planes_[3 * i + 2] = span_of(sv[i], "sv");
    }
    for (size_t i = J; i < kAtgqMaxLeaves; ++i) leaf_[i] = leaf_[0];
    shape_.num_su = distinct;
    total_groups_ = group;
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
    const char* why = nullptr;
    const int64_t b = atgq_workspace_bytes(shape_, rows, slots_, &why);
    TORCH_CHECK(why == nullptr, "Atgq1LinearPlan.workspace_bytes: ", why);
    return b;
}

void Atgq1LinearPlan::decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const
{
    const char* who = "Atgq1LinearPlan.decode_tiles_into";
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
    const int64_t tiles_k = K / 16, per = (kAtgqGrid1D * kAtgqWarps) / tiles_k;   // ids per launch: grid.x <= kAtgqGrid1D
    TORCH_CHECK(per >= 1, who, ": K / 16 tiles of one id exceed one launch");
    for (int64_t g0 = 0; g0 < G; g0 += per)
    {
        AtgqTilesParams p;
        p.trellis = leaf_[0].trellis;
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

// The checked operands of a run or columns call: x [M, K], out [M, width] (x.dtype or F32), bias [n_total] (out.dtype).
// Fixed arrays only: a serving call performs no host heap allocation.
struct Atgq1LinearPlan::Call
{
    AtgqLinearParams p{};
    int64_t M = 0;
    PqxEpiSpan read[kAtgqMaxSpans + 3] = {};
    int nr = 0;
};

void Atgq1LinearPlan::prepare(Call& c, const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias,
                              int64_t width) const
{
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, shape_.K}, device_);
    c.M = x.size(0);
    TORCH_CHECK(c.M <= kAtgqI32Max, "Atgq1LinearPlan: M must fit int32");
    check_tensor(out, "out", {x.scalar_type(), at::kFloat}, {c.M, width}, device_);
    const bool has_bias = bias.has_value() && bias->defined();
    if (has_bias) check_tensor(*bias, "bias", {out.scalar_type()}, {atgq_total_n(shape_)}, device_);
    AtgqLinearParams& p = c.p;
    for (int i = 0; i < kAtgqMaxLeaves; ++i) p.leaf[i] = leaf_[i];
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
    p.out_fmt = out.scalar_type() == at::kFloat ? kAtgqOutF32 : p.x_bf16 ? kAtgqOutBF16 : kAtgqOutF16;
    p.n_total = static_cast<int>(atgq_total_n(shape_));
    p.total_groups = total_groups_;
    p.row_base = 0;
    p.h16 = 0;
}

void Atgq1LinearPlan::run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work,
                               const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Atgq1LinearPlan.run_into";
    Call c;
    prepare(c, x, out, bias, atgq_total_n(shape_));
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kAtgqWorkAlign);
    if (c.M == 0) return;
    AtgqLayout l;
    const char* why = atgq_layout(shape_, c.M, slots_, l);             // every size checked before the first launch
    TORCH_CHECK(why == nullptr, who, ": ", why);
    TORCH_CHECK(work.numel() >= l.total, who, ": work has ", work.numel(), " bytes, the call needs ", l.total);
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};   // the whole workspace is a written span
    check_disjoint(w, 2, c.read, c.nr, who);
    AtgqLinearParams& p = c.p;
    uint8_t* wb = work.data_ptr<uint8_t>();
    p.ksplit = l.ksplit;
    p.partials = l.ksplit > 1 ? reinterpret_cast<float*>(wb + l.partials) : nullptr;
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = atgq_stream(device_);
    if (l.rows)
    {
        const dim3 grid(static_cast<unsigned>(p.total_groups), 1, static_cast<unsigned>(p.ksplit));
        const AtgqKernel gemv = l.rows == 1 ? atgq_gemv_r1 : l.rows == 2 ? atgq_gemv_r2 : l.rows == 4 ? atgq_gemv_r4 : atgq_gemv_r8;
        gemv<<<grid, kAtgqThreads, 0, st>>>(p);
        atgq_launched(who);
    }
    else
    {
        p.row_exp = reinterpret_cast<int32_t*>(wb + l.row_exp);
        p.a16 = reinterpret_cast<uint16_t*>(wb + l.a16);
        p.h16 = 1;
        const unsigned pairs = static_cast<unsigned>(atgq_grid1d(c.M * p.num_su));
        atgq_row_exp<<<pairs, kAtgqThreads, 0, st>>>(p);
        atgq_launched(who);
        const AtgqKernel mma = l.bm == 16 ? atgq_mma_small : l.bm == 64 ? atgq_mma_tiled_c2 : atgq_mma_tiled_c1;
        for (int64_t rb = 0; rb < l.row_blocks; rb += kAtgqGridY)       // grid.y parts of at most 65535 row blocks
        {
            p.row_base = static_cast<int>(rb * l.bm);
            const int64_t n = l.row_blocks - rb < kAtgqGridY ? l.row_blocks - rb : kAtgqGridY;
            mma<<<dim3(static_cast<unsigned>(p.total_groups), static_cast<unsigned>(n), static_cast<unsigned>(p.ksplit)),
                  kAtgqThreads, 0, st>>>(p);
            atgq_launched(who);
        }
        p.row_base = 0;
    }
    if (p.ksplit > 1)
    {
        const unsigned blocks = static_cast<unsigned>(atgq_grid1d(atgq_cdiv(c.M * p.n_total, kAtgqThreads)));
        atgq_splitk_reduce<<<blocks, kAtgqThreads, 0, st>>>(p);
        atgq_launched(who);
    }
}

void Atgq1LinearPlan::columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                                   const c10::optional<at::Tensor>& bias) const
{
    const char* who = "Atgq1LinearPlan.columns_into";
    TORCH_CHECK(shape_.num_leaves == 1, who, ": needs a single-leaf plan");
    TORCH_CHECK(ids.defined() && (ids.dim() == 1 || ids.dim() == 2), who, ": ids must be I32 [S] or [M, S]");
    const int64_t S = ids.size(-1);
    TORCH_CHECK(S <= kAtgqI32Max, who, ": S must fit int32");
    Call c;
    prepare(c, x, out, bias, S);
    if (ids.dim() == 1) check_tensor(ids, "ids", {at::kInt}, {S}, device_);
    else check_tensor(ids, "ids", {at::kInt}, {c.M, S}, device_);
    if (work.defined() && work.numel()) check_tensor(work, "work", {at::kByte}, {-1}, device_, kAtgqWorkAlign);
    if (c.M == 0 || S == 0) return;
    c.read[c.nr++] = span_of(ids, "ids");
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};
    check_disjoint(w, 2, c.read, c.nr, who);
    AtgqColumnsParams q{leaf_[0], c.p.x, ids.data_ptr<int32_t>(), c.p.bias, c.p.out, c.M, S, 0, c.p.k, ids.dim() == 2,
                        c.p.x_bf16, c.p.out_fmt};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const int64_t total = c.M * S, per = kAtgqGrid1D * kAtgqWarps;   // warps per launch
    for (q.w0 = 0; q.w0 < total; q.w0 += per)
    {
        const int64_t n = total - q.w0 < per ? total - q.w0 : per;
        atgq_columns<<<static_cast<unsigned>(atgq_cdiv(n, kAtgqWarps)), kAtgqThreads, 0, atgq_stream(device_)>>>(q);
        atgq_launched(who);
    }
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
    std::map<std::string, int64_t> d = {{"abi", kAtgq1AbiVersion}, {"target", target_}, {"m_gemv", kAtgqMGemv}, {"lut", 0},
        {"group_cols", kAtgqGroupCols}, {"tile_bm_small", 16}, {"tile_bm_c2", 64}, {"tile_bm_c1", 128}, {"tile_bk", kAtgqMmaBK},
        {"num_leaves", shape_.num_leaves}, {"k", shape_.K}, {"n_total", atgq_total_n(shape_)}, {"num_su", shape_.num_su},
        {"num_sms", num_sms_}, {"device", device_}, {"total_groups", total_groups_},
        {"slots_gemv_r1", slots_.gemv[0]}, {"slots_gemv_r8", slots_.gemv[3]}, {"slots_mma_c2", slots_.mma[1]}, {"slots_mma_c1", slots_.mma[2]}, {"sms", slots_.sms}};
    for (int i = 0; i < shape_.num_leaves; ++i) d["scale_bf16_" + std::to_string(i)] = leaf_[i].scale_bf16;
    for (const int64_t m : {1, 2, 4, 8, 16, 32, 64, 128, 256, 512})     // the split factor of each route at sample row counts
    {
        AtgqLayout l;
        if (atgq_layout(shape_, m, slots_, l) == nullptr) d[(m <= kAtgqMGemv ? "ksplit_m" : "mma_ksplit_m") + std::to_string(m)] = l.ksplit;
    }
    return d;
}

// ---------------------------------------------------------------- Atgq1MoePlan
// Legacy mul1 / rtq1 rates of the routed plan: k2 2..14 and 16 (1 to 8 bits, with the 1.5 .. 6.5 half rates)
static bool legacy_k2(int64_t k2) { return k2 >= 2 && k2 <= 16 && k2 != 15; }
static int64_t ceil_to(int64_t v, int64_t m) { return (v + m - 1) / m * m; }

Atgq1MoePlan::Atgq1MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                           const std::vector<int64_t>& codec, const std::vector<int64_t>& k2, const std::vector<int64_t>& rotation,
                           const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit)
{
    const char* who = "Atgq1MoePlan";
    TORCH_CHECK(activation == "silu" || activation == "gelu_tanh" || activation == "relu2_no_mul", who,
                ": activation must be silu, gelu_tanh or relu2_no_mul");
    act_ = activation == "silu" ? kAtgqActSilu : activation == "gelu_tanh" ? kAtgqActGeluTanh : kAtgqActRelu2;
    const float lf = static_cast<float>(limit);                          // the FP32 value the kernels use
    TORCH_CHECK(std::isfinite(limit) && std::isfinite(lf) && lf >= 0.0f && (act_ == kAtgqActSilu || lf == 0.0f), who,
                ": limit must be 0, or a finite positive FP32 value with silu");
    limit_ = lf;
    R_ = act_ == kAtgqActRelu2 ? 2 : 3;
    const size_t n = trellises.size();
    TORCH_CHECK(n > 0 && n % R_ == 0 && su.size() == n && sv.size() == n && codec.size() == n && k2.size() == n &&
                rotation.size() == n, who, ": give E * R (trellis, su, sv, codec, k2, rotation) entries, R = ", R_);
    E_ = static_cast<int64_t>(n) / R_;
    TORCH_CHECK(E_ <= 1024, who, ": at most 1024 local experts");
    TORCH_CHECK(topk >= 1 && topk <= 32, who, ": topk must be in [1, 32]");
    TORCH_CHECK(H > 0 && I > 0 && H <= kAtgqI32Max - 255 && I <= kAtgqI32Max - 255, who, ": H and I must be positive and fit int32 after 128 padding");
    H_ = H; I_ = I; topk_ = topk; Ia_ = ceil_to(I, 128);
    TORCH_CHECK(trellises[0].defined() && trellises[0].is_cuda(), who, ": trellises must be device tensors");
    device_ = trellises[0].device().index();
    const at::cuda::CUDAGuard guard(trellises[0].device());
    refuse_capture(device_, who);
    TORCH_CHECK(atgq1_target(device_) != "", who, ": this build has no native ATGQ code for cuda:", device_);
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
    std::vector<AtgqMoeEntry> entries(n);
    using Key = std::array<int64_t, 18>;            // the role tuples (codec, k2, rotation, scale dtype, Kp, Np), R <= 3
    std::vector<Key> keys(E_, Key{});
    for (size_t i = 0; i < n; ++i)
    {
        const int64_t role = static_cast<int64_t>(i) % R_, e = static_cast<int64_t>(i) / R_;
        const bool down = role == R_ - 1, atgq = codec[i] == 1;
        TORCH_CHECK(codec[i] == 0 || codec[i] == 1, who, ": codec must be 1 (atgq1) or 0 (legacy mul1 / rtq1)");
        staged_ = staged_ && atgq;
        TORCH_CHECK(atgq ? (atgq_valid_k2(k2[i]) && rotation[i] == 0) : (legacy_k2(k2[i]) && rotation[i] >= 0 && rotation[i] <= 3), who,
                    ": entry ", i, ": atgq1 needs k2 in 4..14, 16 and rotation 0; legacy needs k2 in 2..14, 16 and rotation 0..3");
        const int64_t K = down ? I : H, N = down ? H : I;
        const int64_t Kp = atgq ? K : ceil_to(K, 128), Np = atgq ? N : ceil_to(N, 128);
        TORCH_CHECK(!atgq || (K % 16 == 0 && N % 16 == 0), who, ": atgq1 experts need H and I to be multiples of 16");
        TORCH_CHECK(Kp / 16 <= kAtgqI32Max / (Np / 16) / (4 * k2[i]), who, ": a trellis word count must fit int32");
        const auto sdt = su[i].defined() ? su[i].scalar_type() : at::kHalf;
        TORCH_CHECK(sdt == at::kHalf || sdt == at::kBFloat16, who, ": su and sv must be F16 or BF16");
        check_tensor(trellises[i], "trellis", {at::kShort}, {Kp / 16, Np / 16, 8 * k2[i]}, device_);
        check_tensor(su[i], "su", {sdt}, {Kp}, device_);
        check_tensor(sv[i], "sv", {sdt}, {Np}, device_);
        entries[i] = AtgqMoeEntry{reinterpret_cast<const uint32_t*>(trellises[i].data_ptr()),
                                  reinterpret_cast<const uint16_t*>(su[i].data_ptr()), reinterpret_cast<const uint16_t*>(sv[i].data_ptr()),
                                  static_cast<int>(k2[i]), static_cast<int>(codec[i]), static_cast<int>(rotation[i]), static_cast<int>(Kp),
                                  static_cast<int>(Np), sdt == at::kBFloat16};
        const int64_t f[6] = {codec[i], k2[i], rotation[i], sdt == at::kBFloat16, Kp, Np};
        std::copy(f, f + 6, keys[e].begin() + 6 * role);
        for (const at::Tensor* t : {&trellises[i], &su[i], &sv[i]}) planes_.push_back(span_of(*t, "plane"));
    }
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

// The checked layout of M rows. The pipeline runs in passes of at most kAtgqMoePassRows token rows (the route, the
// projections and the reduce of each pass in turn; the mode, F32 or H16, follows M); the workspace holds one pass:
// S = pass * topk slots; off, sorted, ex [S, 2], act [S, Ia] and y [S, H] in 256 B parts.
const char* Atgq1MoePlan::layout(int64_t rows, Layout& l) const
{
    l = Layout{};
    if (rows < 0 || rows > kAtgqI32Max / topk_) return "M * topk must fit int32";
    const int64_t pass = rows < kAtgqMoePassRows ? rows : kAtgqMoePassRows;
    l.S = pass * topk_;
    l.off = 0;
    l.sorted = atgq_align((E_ + 1) * 4);
    l.ex = l.sorted + atgq_align(l.S * 4);
    l.act = l.ex + atgq_align(l.S * 8);
    l.y = l.act + atgq_align(l.S * Ia_ * 4);
    l.a16 = l.y + atgq_align(l.S * H_ * 4);                            // H16 operands: gate/up rows, then down rows
    const int64_t hp = ceil_to(H_, 128), a16 = (R_ - 1) * hp > Ia_ ? (R_ - 1) * hp : Ia_;
    l.total = rows > 0 ? l.a16 + (moe_h16(rows) ? atgq_align(l.S * a16 * 2) : 0) : 0;
    return nullptr;
}

int64_t Atgq1MoePlan::workspace_bytes(int64_t rows) const
{
    Layout l;
    const char* why = layout(rows, l);                                 // monotone in rows, constant beyond one pass
    TORCH_CHECK(why == nullptr, "Atgq1MoePlan.workspace_bytes: ", why);
    return l.total;
}

void Atgq1MoePlan::run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& out,
                            const at::Tensor& work) const
{
    const char* who = "Atgq1MoePlan.run_into";
    check_tensor(x, "x", {at::kHalf, at::kBFloat16}, {-1, H_}, device_);
    const int64_t M = x.size(0);
    check_tensor(ids, "ids", {at::kInt, at::kLong}, {M, topk_}, device_);
    check_tensor(weights, "weights", {at::kHalf, at::kBFloat16, at::kFloat}, {M, topk_}, device_);
    check_tensor(out, "out", {x.scalar_type()}, {M, H_}, device_);
    check_tensor(work, "work", {at::kByte}, {-1}, device_, kAtgqWorkAlign);
    if (M == 0) return;
    Layout l;
    const char* why = layout(M, l);                                    // every size checked before the first launch
    TORCH_CHECK(why == nullptr, who, ": ", why);
    TORCH_CHECK(work.numel() >= l.total, who, ": work has ", work.numel(), " bytes, the call needs ", l.total);
    const PqxEpiSpan w[2] = {span_of(out, "out"), span_of(work, "work")};
    const PqxEpiSpan r[3] = {span_of(x, "x"), span_of(ids, "ids"), span_of(weights, "weights")};
    check_disjoint(w, 2, r, 3, who);
    for (const PqxEpiSpan& s : w) TORCH_CHECK(!writes_plane(s), who, ": a written buffer overlaps an input");
    uint8_t* wb = work.data_ptr<uint8_t>();
    const uint8_t* t = table_.data_ptr<uint8_t>();
    AtgqMoeParams p{reinterpret_cast<const AtgqMoeEntry*>(t), reinterpret_cast<const int32_t*>(t + 48 * E_ * R_),
                    g2l_.data_ptr<int64_t>(), x.data_ptr(), ids.data_ptr(), weights.data_ptr(), out.data_ptr(),
                    reinterpret_cast<int32_t*>(wb + l.off), reinterpret_cast<int32_t*>(wb + l.sorted), reinterpret_cast<float*>(wb + l.act),
                    reinterpret_cast<float*>(wb + l.y), reinterpret_cast<int32_t*>(wb + l.ex),
                    reinterpret_cast<uint16_t*>(wb + l.a16), g2l_.numel(), 0,
                    static_cast<int>(M), static_cast<int>(H_), static_cast<int>(I_), static_cast<int>(Ia_), static_cast<int>(topk_),
                    static_cast<int>(E_), static_cast<int>(R_), x.scalar_type() == at::kBFloat16, ids.scalar_type() == at::kLong,
                    weights.scalar_type() == at::kFloat ? 2 : weights.scalar_type() == at::kBFloat16 ? 1 : 0, act_, 0,
                    static_cast<int>(ceil_to(H_, 128)), limit_, staged_};
    const at::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    const cudaStream_t st = atgq_stream(device_);
    const bool h16 = moe_h16(M);
    const int64_t cols = staged_ ? 64 : kAtgqMoeCols;                  // decode column group (the H16 MMA: 128)
    const unsigned g_gu = static_cast<unsigned>(Ia_ / cols), g_dn = static_cast<unsigned>(atgq_cdiv(H_, cols));
    const unsigned m_gu = static_cast<unsigned>(Ia_ / 128), m_dn = static_cast<unsigned>(atgq_cdiv(H_, 128));
    const char* x0 = static_cast<const char*>(x.data_ptr());
    const char* i0 = static_cast<const char*>(ids.data_ptr());
    const char* w0 = static_cast<const char*>(weights.data_ptr());
    char* o0 = static_cast<char*>(out.data_ptr());
    using MoeKernel = void (*)(AtgqMoeParams);
    for (int64_t m0 = 0; m0 < M; m0 += kAtgqMoePassRows)                // passes of at most kAtgqMoePassRows rows
    {
        const int64_t rows = M - m0 < kAtgqMoePassRows ? M - m0 : kAtgqMoePassRows, S = rows * topk_;
        const int64_t chunks = atgq_cdiv(S, h16 ? kAtgqMoeMmaRows : kAtgqMoeRows) + (S < E_ ? S : E_);   // atgq_moe_find
        p.x = x0 + m0 * H_ * x.element_size();
        p.ids = i0 + m0 * topk_ * ids.element_size();
        p.weights = w0 + m0 * topk_ * weights.element_size();
        p.out = o0 + m0 * H_ * out.element_size();
        p.m = static_cast<int>(rows);
        atgq_moe_route<<<static_cast<unsigned>(E_), kAtgqThreads, 0, st>>>(p);
        atgq_launched(who);
        for (int stage = 0; stage < 2; ++stage)
        {
            if (h16)
            {
                p.stage = stage;
                atgq_moe_rowexp<<<dim3(static_cast<unsigned>(S), stage ? 1u : static_cast<unsigned>(R_ - 1)), kAtgqThreads, 0, st>>>(p);
                atgq_launched(who);
            }
            const MoeKernel role = stage ? (h16 ? atgq_moe_down_mma : atgq_moe_down) : (h16 ? atgq_moe_gu_mma : atgq_moe_gu);
            for (p.chunk_base = 0; p.chunk_base < chunks; p.chunk_base += kAtgqGridY)   // grid.y parts (static count)
            {
                const dim3 grid(h16 ? (stage ? m_dn : m_gu) : (stage ? g_dn : g_gu),
                                static_cast<unsigned>(chunks - p.chunk_base < kAtgqGridY ? chunks - p.chunk_base : kAtgqGridY));
                role<<<grid, kAtgqThreads, 0, st>>>(p);
                atgq_launched(who);
            }
        }
        const unsigned rblocks = static_cast<unsigned>(atgq_grid1d(atgq_cdiv(rows * H_, kAtgqThreads)));
        atgq_moe_reduce<<<rblocks, kAtgqThreads, 0, st>>>(p);
        atgq_launched(who);
    }
}

bool Atgq1MoePlan::writes_plane(const PqxEpiSpan& w) const
{
    if (w.hi == w.lo) return false;
    const auto n = std::lower_bound(planes_.begin(), planes_.end(), w.hi, [] (const PqxEpiSpan& s, uintptr_t v) { return s.lo < v; }) - planes_.begin();
    return n > 0 && plane_end_max_[n - 1] > w.lo;                     // a plane starting before w ends after w starts
}

std::vector<at::Tensor> Atgq1MoePlan::resident_tensors() const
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
