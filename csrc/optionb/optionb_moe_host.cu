// OptionBMoePlan: validation, workspace and launch policy of the Option B decode kernels.
// The tile-geometry and split-k policy is ported from exllamav3 v1.7.4 (MIT, Copyright (c) 2025
// Turboderp), exllamav3_ext/quant/exl3_moe_coop.cu:104-238 and exl3_moe_coop_dp4a.cu:983-990, with
// the environment overrides removed, so a plan picks the same grid as stock exl3_moe_coop for the
// same bsz, top-k and shape. The device-property cache replaces exl3_devctx.cu.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include "optionb_moe_plan.h"
#include "optionb_moe_smem.h"

using namespace optionb_moe;

// hipify rewrites the std max and min calls of a .cu file to HIP's int-only global max and min, which
// truncate 64-bit operands (issue #6). Host code uses these, or an explicit comparison for a wider type.
static inline int imax(int a, int b) { return a > b ? a : b; }
static inline int imin(int a, int b) { return a < b ? a : b; }

#define OPTB_CUDA(call)                                                                          \
    do {                                                                                         \
        cudaError_t e_ = (call);                                                                 \
        TORCH_CHECK(e_ == cudaSuccess, "OptionBMoePlan: ", #call, ": ", cudaGetErrorString(e_)); \
    } while (0)

namespace optionb_moe {

// Split mode: out (main stream, dp4a experts) += out_aux (aux stream, MMA experts)
__global__ void optb_add_rows_kernel(float* out, int out_stride, const float* aux, int aux_stride, int rows, int cols)
{
    const int n = rows * cols;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x)
    {
        const int r = i / cols;
        const int c = i % cols;
        out[(size_t) r * out_stride + c] += aux[(size_t) r * aux_stride + c];
    }
}

}  // namespace optionb_moe

bool optionb_is_valid_k2(int64_t k2) { return k2 >= 0 && k2 <= 255 && is_valid_k2((int) k2); }
int optionb_is_hip() { return PQX_HIP; }
int optionb_stage_bufs() { return PQX_STAGE_BUFS; }

static void refuse_capture(int device)
{
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    OPTB_CUDA(cudaStreamIsCapturing(at::cuda::getCurrentCUDAStream(device).stream(), &st));
    TORCH_CHECK(st == cudaStreamCaptureStatusNone,
                "OptionBMoePlan: prepare (construction) must run outside CUDA graph capture");
}

static int act_index(const std::string& act)
{
    if (act == "silu") return MOE_COOP_ACT_SILU;
    if (act == "gelu") return MOE_COOP_ACT_GELU;
    if (act == "relu2") return MOE_COOP_ACT_RELU2;
    if (act == "swiglu_oai") return MOE_COOP_ACT_SILU_OAI;
    if (act == "swiglu_softcap") return MOE_COOP_ACT_SOFTCAP;
    TORCH_CHECK(false, "OptionBMoePlan: unknown act '", act, "' (silu, gelu, relu2, swiglu_oai, swiglu_softcap)");
    return -1;
}

OptionBMoePlan::OptionBMoePlan
(
    int64_t Hi, int64_t H, int64_t I, int64_t Ho, int64_t H_out, int64_t E, int64_t topk_max, int64_t max_bsz,
    const at::Tensor& g_trellis, const at::Tensor& g_suh, const at::Tensor& g_svh,
    const at::Tensor& u_trellis, const at::Tensor& u_suh, const at::Tensor& u_svh,
    const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
    const at::Tensor& k2_gate, const at::Tensor& k2_up, const at::Tensor& k2_down,
    const c10::optional<at::Tensor>& g_bias, const c10::optional<at::Tensor>& u_bias,
    const c10::optional<at::Tensor>& d_bias,
    const std::string& act, double act_limit, double act_limit2, bool gated
)
{
    TORCH_CHECK(u_trellis.is_cuda(), "OptionBMoePlan: pointer tables must be CUDA tensors");
    device_ = u_trellis.device().index();
    const at::cuda::CUDAGuard guard(device_);
    refuse_capture(device_);

    constexpr int64_t kMaxDim = 1 << 20;
    TORCH_CHECK(Hi > 0 && I > 0 && Ho > 0 && Hi <= kMaxDim && I <= kMaxDim && Ho <= kMaxDim &&
                Hi % 128 == 0 && I % 128 == 0 && Ho % 128 == 0,
                "OptionBMoePlan: Hi, I and Ho must be multiples of 128 in [128, ", kMaxDim, "] (Hi=", Hi, ", I=", I, ", Ho=", Ho, ")");
    TORCH_CHECK(H > 0 && H <= Hi && H % 4 == 0, "OptionBMoePlan: H must be a positive multiple of 4 and <= Hi (H=", H, ")");
    TORCH_CHECK(H_out > 0 && H_out <= Ho && H_out % 4 == 0,
                "OptionBMoePlan: H_out must be a positive multiple of 4 and <= Ho (H_out=", H_out, ")");
    TORCH_CHECK(E >= 1 && E <= 32767, "OptionBMoePlan: E must be in [1, 32767] (E=", E, ")");
    TORCH_CHECK(max_bsz >= 1 && max_bsz <= 32, "OptionBMoePlan: max_bsz must be in [1, 32]");
    TORCH_CHECK(topk_max >= 1 && topk_max <= 256 / max_bsz,
                "OptionBMoePlan: max_bsz * topk_max must be in [1, 256]");
    Hi_ = (int) Hi; H_ = (int) H; I_ = (int) I; Ho_ = (int) Ho; H_out_ = (int) H_out; E_ = (int) E;
    topk_max_ = (int) topk_max; max_bsz_ = (int) max_bsz; slots_max_ = (int) (max_bsz * topk_max);
    act_ = act_index(act);
    // The kernels read act_limit and act_limit2 as fp32 (issue #7); 0 is the default.
    const double f32_max = std::numeric_limits<float>::max();
    TORCH_CHECK(std::isfinite(act_limit) && std::abs(act_limit) <= f32_max,
                "OptionBMoePlan: act_limit must be finite in fp32 (got ", act_limit, ")");
    TORCH_CHECK(std::isfinite(act_limit2) && std::abs(act_limit2) <= f32_max,
                "OptionBMoePlan: act_limit2 must be finite in fp32 (got ", act_limit2, ")");
    act_limit_ = (float) act_limit;
    act_limit2_ = (float) act_limit2;
    TORCH_CHECK(gated || act_ == MOE_COOP_ACT_RELU2,
                "OptionBMoePlan: gateless experts require act='relu2'");
    // act_softcap_swiglu divides by both limits in fp32, and the kernels flush subnormals to 0 (issue #12)
    const float f32_min = std::numeric_limits<float>::min();
    TORCH_CHECK(act_ != MOE_COOP_ACT_SOFTCAP || (act_limit_ >= f32_min && act_limit2_ >= f32_min), "OptionBMoePlan: "
                "swiglu_softcap needs act_limit and act_limit2 >= FLT_MIN in fp32 (got ", act_limit_, ", ", act_limit2_, ")");
    gated_ = gated;

    // Pointer tables: contiguous int64 [E] on this device (matching upstream MultiLinear ABI).
    // Validated once on the host and cloned into private immutable CUDA copies so caller mutation
    // or resize of the input pointer tables cannot alter kernel addresses. Callers must keep the
    // backing weight tensors alive for the lifetime of this plan (and any captured CUDA graphs).
    auto table = [&] (const at::Tensor& t, const char* name, int64_t align, std::vector<uintptr_t>& out_addrs) -> const int64_t*
    {
        TORCH_CHECK(t.is_cuda() && t.device().index() == device_, "OptionBMoePlan: ", name, " must be on cuda:", device_);
        TORCH_CHECK(t.scalar_type() == at::kLong && t.dim() == 1 && t.numel() == E && t.is_contiguous() &&
                    !t.is_neg() && !t.is_conj(),
                    "OptionBMoePlan: ", name, " must be a contiguous non-negated int64 [E] pointer table");
        const at::Tensor h = t.to(at::kCPU).contiguous();
        const int64_t* v = h.data_ptr<int64_t>();
        out_addrs.resize(static_cast<size_t>(E));
        for (int64_t e = 0; e < E; ++e)
        {
            const uintptr_t addr = static_cast<uintptr_t>(v[e]);
            TORCH_CHECK(addr != 0 && (addr % static_cast<uintptr_t>(align)) == 0,
                        "OptionBMoePlan: ", name, "[", e, "] is null or not ", align, "-byte aligned");
            out_addrs[static_cast<size_t>(e)] = addr;
        }
        at::Tensor priv = at::empty({E}, at::TensorOptions().dtype(at::kLong).device(at::kCUDA, device_));
        OPTB_CUDA(cudaMemcpy(priv.data_ptr(), v, static_cast<size_t>(E) * sizeof(int64_t), cudaMemcpyHostToDevice));
        refs_.push_back(priv);
        return priv.data_ptr<int64_t>();
    };
    std::vector<uintptr_t> gt_a, gs_a, gv_a, ut_a, us_a, uv_a, dt_a, ds_a, dv_a, gb_a, ub_a, db_a;
    g_t_ = table(g_trellis, "g_trellis", 16, gt_a); g_s_ = table(g_suh, "g_suh", 8, gs_a); g_v_ = table(g_svh, "g_svh", 8, gv_a);
    u_t_ = table(u_trellis, "u_trellis", 16, ut_a); u_s_ = table(u_suh, "u_suh", 8, us_a); u_v_ = table(u_svh, "u_svh", 8, uv_a);
    d_t_ = table(d_trellis, "d_trellis", 16, dt_a); d_s_ = table(d_suh, "d_suh", 8, ds_a); d_v_ = table(d_svh, "d_svh", 8, dv_a);
    g_b_ = g_bias ? table(*g_bias, "g_bias", 8, gb_a) : nullptr;
    u_b_ = u_bias ? table(*u_bias, "u_bias", 8, ub_a) : nullptr;
    d_b_ = d_bias ? table(*d_bias, "d_bias", 8, db_a) : nullptr;

    // Per-expert rates, half-bit units. Gate and up share one rate per expert (one kernel table).
    auto k2_host = [&] (const at::Tensor& t, const char* name) -> std::vector<uint8_t>
    {
        TORCH_CHECK(t.scalar_type() == at::kByte && t.dim() == 1 && t.numel() == E && !t.is_neg() && !t.is_conj(),
                    "OptionBMoePlan: ", name, " must be a non-negated uint8 [E] tensor (CPU or CUDA)");
        const at::Tensor h = t.to(at::kCPU).contiguous();
        const uint8_t* v = h.data_ptr<uint8_t>();
        return std::vector<uint8_t>(v, v + E);
    };
    const std::vector<uint8_t> kg = k2_host(k2_gate, "k2_gate");
    k2_gu_ = k2_host(k2_up, "k2_up");
    k2_d_ = k2_host(k2_down, "k2_down");
    for (int e = 0; e < E_; ++e)
    {
        if (gated)
        {
            TORCH_CHECK(kg[e] == k2_gu_[e], "OptionBMoePlan: K_gate != K_up at expert ", e, " (k2_gate=", (int) kg[e],
                        ", k2_up=", (int) k2_gu_[e], "); gate and up share one rate per expert");
        }
        else
        {
            TORCH_CHECK(is_valid_k2(kg[e]), "OptionBMoePlan: invalid gate k2=", (int) kg[e], " at expert ", e,
                        " (valid: 2..8, 10, 12, 14, 16)");
        }
        TORCH_CHECK(is_valid_k2(k2_gu_[e]), "OptionBMoePlan: invalid gate/up k2=", (int) k2_gu_[e], " at expert ", e,
                    " (valid: 2..8, 10, 12, 14, 16)");
        TORCH_CHECK(is_valid_k2(k2_d_[e]), "OptionBMoePlan: invalid down k2=", (int) k2_d_[e], " at expert ", e,
                    " (valid: 2..8, 10, 12, 14, 16)");
        const bool glo = k2_gu_[e] <= K2_DP4A_MAX, dlo = k2_d_[e] <= K2_DP4A_MAX;
        gu_lo_ |= glo; gu_hi_ |= !glo; d_lo_ |= dlo; d_hi_ |= !dlo;
        max_k2_gu_ = imax(max_k2_gu_, (int) k2_gu_[e]);
        max_k2_d_ = imax(max_k2_d_, (int) k2_d_[e]);
    }
    bool sym = true;
    for (int e = 0; e < E_; ++e) sym = sym && ((k2_gu_[e] <= K2_DP4A_MAX) == (k2_d_[e] <= K2_DP4A_MAX));
    split_sym_ok_ = sym && gu_lo_ && gu_hi_;
    // Record sorted, merged backing weight byte ranges so run() can reject out overlapping live weights in O(log R).
    auto add_range = [&] (uintptr_t lo, size_t nbytes, const char* what)
    {
        TORCH_CHECK(nbytes <= std::numeric_limits<uintptr_t>::max() - lo,
                    "OptionBMoePlan: ", what, " address range wraps");
        if (nbytes > 0) weight_ranges_.push_back({ lo, lo + nbytes, what });
    };
    const size_t gu_tiles = static_cast<size_t>(Hi_ / 16) * static_cast<size_t>(I_ / 16);
    const size_t d_tiles = static_cast<size_t>(I_ / 16) * static_cast<size_t>(Ho_ / 16);
    const size_t hi_h = static_cast<size_t>(Hi_) * sizeof(uint16_t);
    const size_t i_h = static_cast<size_t>(I_) * sizeof(uint16_t);
    const size_t ho_h = static_cast<size_t>(Ho_) * sizeof(uint16_t);
    weight_ranges_.reserve(static_cast<size_t>(E_) * 12);
    for (size_t e = 0; e < static_cast<size_t>(E_); ++e)
    {
        const size_t gu_t_b = gu_tiles * 16 * static_cast<size_t>(k2_gu_[e]);
        const size_t d_t_b = d_tiles * 16 * static_cast<size_t>(k2_d_[e]);
        if (gated_)
        {
            add_range(gt_a[e], gu_t_b, "g_trellis weight");
            add_range(gs_a[e], hi_h, "g_suh weight");
            add_range(gv_a[e], i_h, "g_svh weight");
            if (g_b_) add_range(gb_a[e], i_h, "g_bias weight");
        }
        add_range(ut_a[e], gu_t_b, "u_trellis weight");
        add_range(us_a[e], hi_h, "u_suh weight");
        add_range(uv_a[e], i_h, "u_svh weight");
        if (u_b_) add_range(ub_a[e], i_h, "u_bias weight");
        add_range(dt_a[e], d_t_b, "d_trellis weight");
        add_range(ds_a[e], i_h, "d_suh weight");
        add_range(dv_a[e], ho_h, "d_svh weight");
        if (d_b_) add_range(db_a[e], ho_h, "d_bias weight");
    }
    std::sort(weight_ranges_.begin(), weight_ranges_.end(), [] (const ByteRange& a, const ByteRange& b) {
        return a.lo < b.lo || (a.lo == b.lo && a.hi < b.hi);
    });
    size_t wr_n = 0;
    for (const ByteRange& r : weight_ranges_)
    {
        if (wr_n == 0 || r.lo > weight_ranges_[wr_n - 1].hi)
            weight_ranges_[wr_n++] = r;
        else if (r.hi > weight_ranges_[wr_n - 1].hi)
            weight_ranges_[wr_n - 1].hi = r.hi;
    }
    weight_ranges_.resize(wr_n);
    const auto opt_u8 = at::TensorOptions().dtype(at::kByte).device(at::kCUDA, device_);
    d_k2_gu_ = at::empty({E}, opt_u8);
    d_k2_d_ = at::empty({E}, opt_u8);
    OPTB_CUDA(cudaMemcpy(d_k2_gu_.data_ptr(), k2_gu_.data(), E, cudaMemcpyHostToDevice));
    OPTB_CUDA(cudaMemcpy(d_k2_d_.data_ptr(), k2_d_.data(), E, cudaMemcpyHostToDevice));

    // Device properties (replaces exl3_devctx.cu)
    OPTB_CUDA(cudaDeviceGetAttribute(&num_sms_, cudaDevAttrMultiProcessorCount, device_));
    OPTB_CUDA(cudaDeviceGetAttribute(&cc_major_, cudaDevAttrComputeCapabilityMajor, device_));
    OPTB_CUDA(cudaDeviceGetAttribute(&cc_minor_, cudaDevAttrComputeCapabilityMinor, device_));
    OPTB_CUDA(cudaDeviceGetAttribute(&smem_optin_, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_));
#if PQX_HIP
    int warp_size = 0;
    OPTB_CUDA(cudaDeviceGetAttribute(&warp_size, cudaDevAttrWarpSize, device_));
    TORCH_CHECK(warp_size == 32, "OptionBMoePlan: the kernels need 32-lane waves (RDNA wave32); device ", device_,
                " has warpSize ", warp_size);
#endif

    // Dynamic shared memory: opt every kernel in once (monotonically preserving any larger opt-in
    // from an earlier plan), checking static + dynamic shared memory against device opt-in limit.
    auto check_and_optin = [&] (void* fn, int smem, bool required, bool max_carveout = false) -> bool
    {
        cudaFuncAttributes attr = {};
        OPTB_CUDA(cudaFuncGetAttributes(&attr, fn));
        const int static_smem = static_cast<int>(attr.sharedSizeBytes);
        const bool fits = (smem >= 0 && static_smem >= 0 && static_cast<int64_t>(smem) + static_cast<int64_t>(static_smem) <= smem_optin_);
        if (required)
            TORCH_CHECK(fits, "OptionBMoePlan: kernel needs ", smem, " dyn + ", static_smem,
                        " static B of shared memory, device allows ", smem_optin_);
        if (!fits) return false;
        const int want = imax(smem, attr.maxDynamicSharedSizeBytes);
        if (want > attr.maxDynamicSharedSizeBytes)
            OPTB_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, want));
        if (max_carveout)
            OPTB_CUDA(cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout,
                                           cudaSharedmemCarveoutMaxShared));
        return true;
    };
    // MMA gate/up must fit in its a_global form. The local-A form (bsz == 1) is optional: launch()
    // uses the a_global form with the rotation pre-kernel when local A does not fit (same output).
    mma_a_local_fits_ = true;
    for (bool wide : { false, true })
    {
        check_and_optin(get_mma_a(wide), mma_a_smem(Hi_, true), true);
        mma_a_local_fits_ = check_and_optin(get_mma_a(wide), mma_a_smem(Hi_, false), false) && mma_a_local_fits_;
        check_and_optin(get_mma_b(wide), mma_b_smem(), true);
    }
    // dp4a: one flag per (bsz == 1, stage), sized by the largest rate of that stage. Only a
    // bsz == 1 stage that holds a K > 4 expert asks for the MaxShared carveout. split_concurrent sends
    // only the K <= 4 experts to dp4a (FILTER_LE8), so it has its own flags, sized by the largest K <= 4 rate.
    for (bool bsz1 : { false, true })
    {
        bool* fits = dp4a_fits_[bsz1];
        bool* lo = dp4a_lo_fits_[bsz1];
        fits[0] = fits[1] = lo[0] = lo[1] = true;
        for (bool wide : { false, true })
        {
            lo[0] = check_and_optin(get_dp4a_a(wide, bsz1), dp4a_a_smem(Hi_, bsz1, imin(max_k2_gu_, K2_DP4A_MAX)), false) && lo[0];
            lo[1] = check_and_optin(get_dp4a_b(wide, bsz1), dp4a_b_smem(I_, bsz1, imin(max_k2_d_, K2_DP4A_MAX)), false) && lo[1];
            fits[0] = check_and_optin(get_dp4a_a(wide, bsz1), dp4a_a_smem(Hi_, bsz1, max_k2_gu_), false, bsz1 && gu_hi_) && fits[0];
            fits[1] = check_and_optin(get_dp4a_b(wide, bsz1), dp4a_b_smem(I_, bsz1, max_k2_d_), false, bsz1 && d_hi_) && fits[1];
        }
    }
    check_and_optin(get_rot(), 0, true);
    check_and_optin((void*) optb_add_rows_kernel, 0, true);

    // Workspace: one set per stream, so the split mode's two streams share nothing but x/sel/rw.
    // The aux set, its stream and its events exist only when split_concurrent can run.
    const auto opt_h = at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, device_);
    const auto opt_f = at::TensorOptions().dtype(at::kFloat).device(at::kCUDA, device_);
    const auto opt_i = at::TensorOptions().dtype(at::kInt).device(at::kCUDA, device_);
    const int64_t ctr_len = exl3_moe_coop_ctr_len(slots_max_, max_bsz_, I_, Ho_);
    for (Side* s : { &main_, &aux_ })
    {
        if (s == &aux_ && !split_sym_ok_) break;
        s->had_g = at::empty({slots_max_, Hi_}, opt_h);
        s->had_u = at::empty({slots_max_, Hi_}, opt_h);
        s->gu_g = at::empty({slots_max_, I_}, opt_h);
        s->gu_u = at::empty({slots_max_, I_}, opt_h);
        s->act_out = at::empty({slots_max_, I_}, opt_h);
        s->d_out = at::empty({slots_max_, Ho_}, opt_f);
        s->ctr = at::zeros({ctr_len}, opt_i);            // zeroed once; the kernels reset each other's counters
    }
    if (split_sym_ok_) out_aux_ = at::empty({max_bsz_, H_out_}, opt_f);

    try
    {
        if (split_sym_ok_)
        {
            OPTB_CUDA(cudaStreamCreateWithFlags(&aux_stream_, cudaStreamNonBlocking));
            OPTB_CUDA(cudaEventCreateWithFlags(&ev_fork_, cudaEventDisableTiming));
            OPTB_CUDA(cudaEventCreateWithFlags(&ev_join_, cudaEventDisableTiming));
        }
        OPTB_CUDA(cudaEventCreateWithFlags(&ev_done_, cudaEventDisableTiming));
        OPTB_CUDA(cudaDeviceSynchronize());
    }
    catch (...)
    {
        destroy_cuda_objects();
        throw;
    }
}

void OptionBMoePlan::destroy_cuda_objects() noexcept
{
    int prev = -1;
    const bool switched = (cudaGetDevice(&prev) == cudaSuccess && prev != device_ && cudaSetDevice(device_) == cudaSuccess);
    if (ev_done_) { cudaEventDestroy(ev_done_); ev_done_ = nullptr; }
    if (ev_fork_) { cudaEventDestroy(ev_fork_); ev_fork_ = nullptr; }
    if (ev_join_) { cudaEventDestroy(ev_join_); ev_join_ = nullptr; }
    if (aux_stream_) { cudaStreamDestroy(aux_stream_); aux_stream_ = nullptr; }
    if (switched && prev >= 0) cudaSetDevice(prev);
}

OptionBMoePlan::~OptionBMoePlan()
{
    destroy_cuda_objects();
}

bool OptionBMoePlan::small_batch(int64_t bsz, int64_t topk) const
{
    return bsz == 1 || (bsz == 2 && bsz * topk <= E_);
}

int OptionBMoePlan::pick_ksplit(int base, int kslices, int max_split) const
{
    const int want = (num_sms_ + imax(base, 1) - 1) / imax(base, 1);
    const int kcap = imax(kslices / 64, 1);
    return imax(1, imin(imin(want, kcap), max_split));
}

bool OptionBMoePlan::pick_wide(int kslices, int slots, int wide_blocks, bool force_narrow) const
{
    if (force_narrow) return false;
    if (cc_major_ < 10) return true;                    // below Blackwell
    return kslices >= 256 || (kslices >= 128 && slots >= 32) || wide_blocks >= 2 * num_sms_;
}

// Modes. "auto" and "dp4a" choose per stage: dp4a for all 11 mul1 rates at bsz == 1, and for a
// stage whose experts all have K <= 4 at bsz == 2 (with bsz * topk <= E), when the dp4a kernel of
// that stage fits (dp4a_fits_); MMA otherwise. The resolved names say which: "dp4a" (both stages),
// "dp4a_mma", "mma_dp4a", "mma". "split_concurrent" runs the K <= 4 experts through dp4a on the
// caller's stream and the K > 4 experts through MMA on an aux stream (enqueued after the dp4a
// launch), then adds the two outputs. It needs every expert on the same side of K = 4 for gate/up and
// down; with all experts on one side it resolves to the single-stream mode, with experts that cross
// the boundary between gate/up and down it is refused. It is never chosen by "auto".
std::string OptionBMoePlan::resolved_mode(int64_t bsz, int64_t topk, const std::string& mode) const
{
    const bool bsz1 = (bsz == 1);
    const bool small = small_batch(bsz, topk);
    const bool a_dp = small && dp4a_fits_[bsz1][0] && (bsz1 || max_k2_gu_ <= K2_DP4A_MAX);
    // An MMA gate/up stage that cannot stage A locally runs in the batch form (see launch())
    const bool batch = !bsz1 || (!a_dp && !mma_a_local_fits_);
    const bool b_dp = small && dp4a_fits_[!batch][1] && (!batch || max_k2_d_ <= K2_DP4A_MAX);
    const std::string per_stage = a_dp ? (b_dp ? "dp4a" : "dp4a_mma") : (b_dp ? "mma_dp4a" : "mma");
    if (mode == "auto") return per_stage;
    if (mode == "mma") return "mma";
    if (mode == "dp4a")
    {
        TORCH_CHECK(a_dp || b_dp, "OptionBMoePlan: dp4a needs a stage whose dp4a kernel fits, at bsz == 1 or at "
                    "bsz == 2, bsz * topk <= E and a stage whose experts all have K <= 4 (bsz=",
                    bsz, ", topk=", topk, ")");
        return per_stage;
    }
    if (mode == "split_concurrent")
    {
        TORCH_CHECK(small,
                    "OptionBMoePlan: split_concurrent needs bsz == 1 (or bsz == 2 with bsz * topk <= E)");
        if (!gu_lo_ && !d_lo_) return "mma";               // every expert K > 4
        TORCH_CHECK(dp4a_lo_fits_[bsz1][0] && dp4a_lo_fits_[bsz1][1],
                    "OptionBMoePlan: split_concurrent needs dp4a kernels that fit at the largest K <= 4 rate");
        if (!gu_hi_ && !d_hi_) return per_stage;           // every expert K <= 4
        TORCH_CHECK(split_sym_ok_, "OptionBMoePlan: split_concurrent needs each expert's gate/up and down rates on "
                    "the same side of K = 4");
        return "split_concurrent";
    }
    TORCH_CHECK(false, "OptionBMoePlan: unknown mode '", mode, "' (auto, mma, dp4a, split_concurrent)");
    return "";
}

void OptionBMoePlan::launch(const at::Tensor& x, const at::Tensor& sel, const at::Tensor& rw, float* out, int out_stride,
                            const Side& s, int filter, Fam fam_a, Fam fam_b, cudaStream_t stream) const
{
    OptbParams q = {};
    MoeCoopParams& p = q.p;
    p.x = (const half*) x.data_ptr();
    p.x_stride = (int) x.stride(0);
    p.sel = sel.data_ptr<int64_t>();
    p.rw = (const half*) rw.data_ptr();
    p.bsz = (int) x.size(0);
    p.topk = (int) sel.size(1);
    p.H = H_; p.Hi = Hi_; p.I = I_; p.Ho = Ho_; p.H_out = H_out_;
    p.min_expert = -1; p.max_expert = -1;
    p.g_trellis = g_t_; p.g_suh = g_s_; p.g_svh = g_v_;
    p.u_trellis = u_t_; p.u_suh = u_s_; p.u_svh = u_v_;
    p.d_trellis = d_t_; p.d_suh = d_s_; p.d_svh = d_v_;
    p.g_bias = g_b_; p.u_bias = u_b_; p.d_bias = d_b_;
    p.act = act_; p.act_limit = act_limit_; p.act_limit2 = act_limit2_; p.gated = gated_;
    p.had_g = (half*) s.had_g.data_ptr(); p.had_u = (half*) s.had_u.data_ptr();
    p.gu_g = s.gu_g.data_ptr(); p.gu_u = s.gu_u.data_ptr(); p.gu_f32 = false;
    p.act_out = (half*) s.act_out.data_ptr();
    p.d_out = s.d_out.data_ptr<float>();
    p.slots_max = slots_max_;
    p.rows_max = max_bsz_;
    p.ctr_a_len = slots_max_ * (I_ / 128);
    p.ctr_b_len = max_bsz_ * (Ho_ / 128);
    p.ctr_a = s.ctr.data_ptr<int>();
    p.ctr_b = p.ctr_a + p.ctr_a_len;
    p.runs = p.ctr_b + p.ctr_b_len;
    p.n_local = E_;
    p.out = out;
    p.out_stride = out_stride;
    p.dbg = 0;
    q.k2_gu = d_k2_gu_.data_ptr<uint8_t>();
    q.k2_d = d_k2_d_.data_ptr<uint8_t>();
    q.filter = filter;

    // Geometry and split-k as exl3_moe_coop_launch (exl3_moe_coop.cu:170-226)
    const int slots = p.bsz * p.topk;
    const int nproj = p.gated ? 2 : 1;
    p.a_global = p.bsz > 1 || (fam_a == Fam::MMA && !mma_a_local_fits_);
    const bool bsz1 = !p.a_global;
    const int max_runs = (p.a_global && E_ == 1) ? (slots + ROWS_PER_RUN - 1) / ROWS_PER_RUN : slots;
    const bool single_run = max_runs == 1;
    const bool cc_below_ada = cc_major_ < 8 || (cc_major_ == 8 && cc_minor_ < 9);
    auto dp4a_wide = [&] (int base_128) { return bsz1 && cc_below_ada && base_128 >= 2 * num_sms_; };
    // Largest rate that this launch admits: it sizes the dp4a stage
    auto k2_cap = [&] (int max_k2) { return filter == FILTER_LE8 ? imin(max_k2, K2_DP4A_MAX) : max_k2; };

    void* fn_a; void* fn_b;
    int smem_a, smem_b, tcols_a, tcols_b, threads_a, threads_b;
    if (fam_a == Fam::DP4A)
    {
        const bool wide = dp4a_wide(slots * 2 * (I_ / 128));
        fn_a = get_dp4a_a(wide, bsz1); smem_a = dp4a_a_smem(Hi_, bsz1, k2_cap(max_k2_gu_));
        tcols_a = wide ? DP4A_COLS_WIDE : DP4A_COLS_NARROW; threads_a = DP4A_THREADS;
    }
    else
    {
        const bool wide = pick_wide(Hi_ / 16, max_runs, max_runs * nproj * (I_ / 128), single_run && (I_ / 128) * nproj < 16);
        fn_a = get_mma_a(wide); smem_a = mma_a_smem(Hi_, p.a_global);
        tcols_a = wide ? MMA_COLS_WIDE : MMA_COLS_NARROW; threads_a = wide ? MMA_THREADS_WIDE : MMA_THREADS_NARROW;
    }
    if (fam_b == Fam::DP4A)
    {
        const bool wide = dp4a_wide(slots * (Ho_ / 128));
        fn_b = get_dp4a_b(wide, bsz1); smem_b = dp4a_b_smem(I_, bsz1, k2_cap(max_k2_d_));
        tcols_b = wide ? DP4A_COLS_WIDE : DP4A_COLS_NARROW; threads_b = DP4A_THREADS;
    }
    else
    {
        const bool wide = pick_wide(I_ / 16, max_runs, max_runs * (Ho_ / 128), single_run && (Ho_ / 128) < 32);
        fn_b = get_mma_b(wide); smem_b = mma_b_smem();
        tcols_b = wide ? MMA_COLS_WIDE : MMA_COLS_NARROW; threads_b = wide ? MMA_THREADS_WIDE : MMA_THREADS_NARROW;
    }
    const int base_a = max_runs * nproj * (I_ / tcols_a);
    const int base_b = max_runs * (Ho_ / tcols_b);
    const int max_split = imax(1, slots_max_ / slots);
    p.ksplit_a = pick_ksplit(base_a, Hi_ / 16, max_split);
    p.ksplit_b = pick_ksplit(base_b, I_ / 16, max_split);

    void* args[] = { (void*) &q };
    if (p.a_global)
    {
        const int items = slots * (Hi_ / 128) * nproj;
        OPTB_CUDA(cudaLaunchKernel(get_rot(), dim3((items + ROT_THREADS / 32 - 1) / (ROT_THREADS / 32)), dim3(ROT_THREADS),
                                   args, 0, stream));
    }
    OPTB_CUDA(cudaLaunchKernel(fn_a, dim3(base_a * p.ksplit_a), dim3(threads_a), args, smem_a, stream));
    OPTB_CUDA(cudaLaunchKernel(fn_b, dim3(base_b * p.ksplit_b), dim3(threads_b), args, smem_b, stream));
}

void OptionBMoePlan::run(const at::Tensor& x, const at::Tensor& sel, const at::Tensor& rw, at::Tensor& out,
                         const std::string& mode) const
{
    // Metadata checks only: no synchronization, allocation or copy, so run() can be captured
    auto on_dev = [&] (const at::Tensor& t) { return t.is_cuda() && t.device().index() == device_; };
    TORCH_CHECK(on_dev(x) && on_dev(sel) && on_dev(rw) && on_dev(out), "OptionBMoePlan.run: tensors must be on cuda:", device_);
    const at::cuda::CUDAGuard guard(device_);
    TORCH_CHECK(!x.is_neg() && !sel.is_neg() && !rw.is_neg() && !out.is_neg() &&
                !x.is_conj() && !sel.is_conj() && !rw.is_conj() && !out.is_conj(),
                "OptionBMoePlan.run: negated or conjugated views are not supported");
    const int64_t bsz = x.size(0);
    TORCH_CHECK(bsz >= 1 && bsz <= max_bsz_, "OptionBMoePlan.run: bsz must be in [1, ", max_bsz_, "] (bsz=", bsz, ")");
    const int64_t max_stride = std::numeric_limits<int>::max() / bsz;
    TORCH_CHECK(x.scalar_type() == at::kHalf && x.dim() == 2 && x.stride(1) == 1 && x.size(1) == H_ &&
                x.stride(0) >= 0 && x.stride(0) <= max_stride && x.stride(0) % 4 == 0 && (uintptr_t) x.data_ptr() % 8 == 0,
                "OptionBMoePlan.run: x must be (bsz, ", H_, ") fp16, unit col stride, non-negative 8-byte aligned row stride");
    TORCH_CHECK(sel.scalar_type() == at::kLong && sel.dim() == 2 && sel.size(0) == bsz && sel.is_contiguous(),
                "OptionBMoePlan.run: sel must be a contiguous (bsz, topk) int64 tensor");
    const int64_t topk = sel.size(1);
    TORCH_CHECK(topk >= 1 && topk <= topk_max_, "OptionBMoePlan.run: topk must be in [1, ", topk_max_, "]");
    TORCH_CHECK(rw.scalar_type() == at::kHalf && rw.sizes() == sel.sizes() && rw.is_contiguous(),
                "OptionBMoePlan.run: rw must be a contiguous (bsz, topk) fp16 tensor");
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.dim() == 2 && out.size(0) >= bsz && out.size(1) == H_out_ &&
                out.stride(1) == 1 && (bsz == 1 ? (out.stride(0) >= 0 && out.stride(0) <= max_stride)
                                                : (out.stride(0) >= H_out_ && out.stride(0) <= max_stride)) &&
                out.stride(0) % 4 == 0 && (uintptr_t) out.data_ptr() % 16 == 0,
                "OptionBMoePlan.run: out must be (>= bsz, ", H_out_, ") fp32 with disjoint 16-byte aligned rows");
    // Reject byte-range overlap between written output and inputs / internal workspace / rate tables / weights.
    const uintptr_t out_lo = reinterpret_cast<uintptr_t>(out.data_ptr());
    const size_t out_span = (bsz > 1 ? static_cast<size_t>(bsz - 1) * static_cast<size_t>(out.stride(0)) : 0) +
                            static_cast<size_t>(H_out_);
    TORCH_CHECK(out_span <= std::numeric_limits<size_t>::max() / sizeof(float),
                "OptionBMoePlan.run: out byte span overflow");
    const size_t out_bytes = out_span * sizeof(float);
    TORCH_CHECK(out_bytes <= std::numeric_limits<uintptr_t>::max() - out_lo,
                "OptionBMoePlan.run: out address range wraps");
    const uintptr_t out_hi = out_lo + out_bytes;
    auto no_overlap_raw = [&] (const void* ptr, size_t nbytes, const char* what)
    {
        if (nbytes == 0 || ptr == nullptr) return;
        const uintptr_t lo = reinterpret_cast<uintptr_t>(ptr);
        TORCH_CHECK(nbytes <= std::numeric_limits<uintptr_t>::max() - lo,
                    "OptionBMoePlan.run: ", what, " address range wraps");
        const uintptr_t hi = lo + nbytes;
        TORCH_CHECK(hi <= out_lo || out_hi <= lo, "OptionBMoePlan.run: out overlaps ", what);
    };
    const size_t x_span = (bsz > 1 ? static_cast<size_t>(bsz - 1) * static_cast<size_t>(x.stride(0)) : 0) +
                          static_cast<size_t>(H_);
    no_overlap_raw(x.data_ptr(), x_span * sizeof(at::Half), "x");
    no_overlap_raw(sel.data_ptr(), sel.nbytes(), "sel");
    no_overlap_raw(rw.data_ptr(), rw.nbytes(), "rw");
    if (out_aux_.defined()) no_overlap_raw(out_aux_.data_ptr(), out_aux_.nbytes(), "internal out_aux");
    no_overlap_raw(d_k2_gu_.data_ptr(), d_k2_gu_.nbytes(), "internal k2_gu");
    no_overlap_raw(d_k2_d_.data_ptr(), d_k2_d_.nbytes(), "internal k2_d");
    for (const at::Tensor& r : refs_)
        no_overlap_raw(r.data_ptr(), r.nbytes(), "internal pointer table");
    auto wr_it = std::lower_bound(weight_ranges_.begin(), weight_ranges_.end(), out_hi,
                                  [] (const ByteRange& r, uintptr_t hi) { return r.lo < hi; });
    if (wr_it != weight_ranges_.begin())
    {
        const ByteRange& prev = *(wr_it - 1);
        TORCH_CHECK(prev.hi <= out_lo, "OptionBMoePlan.run: out overlaps ", prev.what);
    }
    for (const Side* s : { &main_, &aux_ })
    {
        if (!s->ctr.defined()) continue;
        no_overlap_raw(s->had_g.data_ptr(), s->had_g.nbytes(), "internal scratch");
        no_overlap_raw(s->had_u.data_ptr(), s->had_u.nbytes(), "internal scratch");
        no_overlap_raw(s->gu_g.data_ptr(), s->gu_g.nbytes(), "internal scratch");
        no_overlap_raw(s->gu_u.data_ptr(), s->gu_u.nbytes(), "internal scratch");
        no_overlap_raw(s->act_out.data_ptr(), s->act_out.nbytes(), "internal scratch");
        no_overlap_raw(s->d_out.data_ptr(), s->d_out.nbytes(), "internal scratch");
        no_overlap_raw(s->ctr.data_ptr(), s->ctr.nbytes(), "internal counters");
    }
    const std::string m = resolved_mode(bsz, topk, mode);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(device_).stream();
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    OPTB_CUDA(cudaStreamIsCapturing(stream, &cap_st));
    const bool capturing = (cap_st != cudaStreamCaptureStatusNone);
    // Serialize uncaptured calls across distinct streams on the GPU via ev_done_ (zero host sync).
    // Two simultaneously replaying CUDA graphs must NOT share one OptionBMoePlan instance.
    if (!capturing && has_last_stream_ && last_stream_ != stream)
        OPTB_CUDA(cudaStreamWaitEvent(stream, ev_done_, 0));
    float* o = out.data_ptr<float>();
    const int os = (int) out.stride(0);
    if (m == "split_concurrent")
    {
        OPTB_CUDA(cudaEventRecord(ev_fork_, stream));
        OPTB_CUDA(cudaStreamWaitEvent(aux_stream_, ev_fork_, 0));
        // K <= 4 dp4a first: enqueueing the K > 4 MMA branch first was slower on 5 of 6 B=1 GB10 arms.
        launch(x, sel, rw, o, os, main_, FILTER_LE8, Fam::DP4A, Fam::DP4A, stream);
        launch(x, sel, rw, out_aux_.data_ptr<float>(), H_out_, aux_, FILTER_GT8, Fam::MMA, Fam::MMA, aux_stream_);
        OPTB_CUDA(cudaEventRecord(ev_join_, aux_stream_));
        OPTB_CUDA(cudaStreamWaitEvent(stream, ev_join_, 0));
        const int n = (int) bsz * H_out_;
        optb_add_rows_kernel<<<imin((n + 255) / 256, 4 * num_sms_), 256, 0, stream>>>(
            o, os, out_aux_.data_ptr<float>(), H_out_, (int) bsz, H_out_);
        OPTB_CUDA(cudaPeekAtLastError());
    }
    else
    {
        const Fam fa = (m == "dp4a" || m == "dp4a_mma") ? Fam::DP4A : Fam::MMA;
        const Fam fb = (m == "dp4a" || m == "mma_dp4a") ? Fam::DP4A : Fam::MMA;
        launch(x, sel, rw, o, os, main_, FILTER_ALL, fa, fb, stream);
    }
    if (!capturing)
    {
        OPTB_CUDA(cudaEventRecord(ev_done_, stream));
        last_stream_ = stream;
        has_last_stream_ = true;
    }
}

void OptionBMoePlan::poison_scratch()
{
    const at::cuda::CUDAGuard guard(device_);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    for (Side* s : { &main_, &aux_ })
        for (at::Tensor* t : { &s->had_g, &s->had_u, &s->gu_g, &s->gu_u, &s->act_out, &s->d_out })
            if (t->defined()) t->fill_(nan);
    if (out_aux_.defined()) out_aux_.fill_(nan);
}

void OptionBMoePlan::reset_counters()
{
    const at::cuda::CUDAGuard guard(device_);
    main_.ctr.zero_();
    if (aux_.ctr.defined()) aux_.ctr.zero_();
}

std::map<std::string, int64_t> OptionBMoePlan::info() const
{
    return {
        {"Hi", Hi_}, {"H", H_}, {"I", I_}, {"Ho", Ho_}, {"H_out", H_out_}, {"E", E_}, {"topk_max", topk_max_},
        {"max_bsz", max_bsz_}, {"slots_max", slots_max_}, {"max_k2_gu", max_k2_gu_}, {"max_k2_down", max_k2_d_},
        {"gu_has_k_le4", gu_lo_}, {"gu_has_k_gt4", gu_hi_}, {"down_has_k_le4", d_lo_}, {"down_has_k_gt4", d_hi_},
        {"split_sym_ok", split_sym_ok_}, {"dp4a_fits_b1", dp4a_fits_[1][0] && dp4a_fits_[1][1]},
        {"dp4a_fits_b2", dp4a_fits_[0][0] && dp4a_fits_[0][1]},
        {"dp4a_fits", dp4a_fits_[0][0] && dp4a_fits_[0][1] && dp4a_fits_[1][0] && dp4a_fits_[1][1]},
        {"dp4a_fits_a_bsz1", dp4a_fits_[1][0]}, {"dp4a_fits_b_bsz1", dp4a_fits_[1][1]},
        {"dp4a_lo_fits_b1", dp4a_lo_fits_[1][0] && dp4a_lo_fits_[1][1]},
        {"mma_a_local_fits", mma_a_local_fits_}, {"stage_bufs", OPTB_STAGE_BUFS}, {"num_sms", num_sms_},
        {"cc", cc_major_ * 10 + cc_minor_}, {"smem_optin", smem_optin_},
        {"smem_mma_a", mma_a_smem(Hi_, !mma_a_local_fits_)}, {"smem_dp4a_a_bsz1", dp4a_a_smem(Hi_, true, max_k2_gu_)},
        {"smem_dp4a_b_bsz1", dp4a_b_smem(I_, true, max_k2_d_)},
    };
}
