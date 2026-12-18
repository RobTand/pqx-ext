#pragma once

// OptionBMoePlan: validated, preallocated state of one mixed-rate MoE layer for the Option B decode
// kernels. The constructor is the prepare step and refuses to run under CUDA graph capture; run()
// only fills parameters and enqueues launches, so it is capture-safe.

#include <ATen/ATen.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <map>
#include <string>
#include <vector>

class OptionBMoePlan
{
public:
    OptionBMoePlan
    (
        int64_t Hi, int64_t H, int64_t I, int64_t Ho, int64_t H_out, int64_t E, int64_t topk_max, int64_t max_bsz,
        const at::Tensor& g_trellis, const at::Tensor& g_suh, const at::Tensor& g_svh,
        const at::Tensor& u_trellis, const at::Tensor& u_suh, const at::Tensor& u_svh,
        const at::Tensor& d_trellis, const at::Tensor& d_suh, const at::Tensor& d_svh,
        const at::Tensor& k2_gate, const at::Tensor& k2_up, const at::Tensor& k2_down,
        const c10::optional<at::Tensor>& g_bias, const c10::optional<at::Tensor>& u_bias,
        const c10::optional<at::Tensor>& d_bias,
        const std::string& act, double act_limit, double act_limit2, bool gated
    );
    ~OptionBMoePlan();
    OptionBMoePlan(const OptionBMoePlan&) = delete;
    OptionBMoePlan& operator=(const OptionBMoePlan&) = delete;

    // x (bsz, H) fp16, sel (bsz, topk) int64, rw (bsz, topk) fp16, out (>= bsz, H_out) fp32
    void run(const at::Tensor& x, const at::Tensor& sel, const at::Tensor& rw, at::Tensor& out,
             const std::string& mode) const;
    std::string resolved_mode(int64_t bsz, int64_t topk, const std::string& mode) const;
    void poison_scratch();
    void reset_counters();
    std::map<std::string, int64_t> info() const;

private:
    enum class Fam { MMA, DP4A };
    struct Side                         // scratch of one stream: the kernels' counters and partials
    {
        at::Tensor had_g, had_u, gu_g, gu_u, act_out, d_out, ctr;
    };
    struct ByteRange                    // half-open [lo, hi) backing weight range for overlap checks
    {
        uintptr_t lo, hi;
        const char* what;
    };

    void launch(const at::Tensor& x, const at::Tensor& sel, const at::Tensor& rw, float* out, int out_stride,
                const Side& side, int filter, Fam fam_a, Fam fam_b, cudaStream_t stream) const;
    bool small_batch(int64_t bsz, int64_t topk) const;
    int pick_ksplit(int base, int kslices, int max_split) const;
    bool pick_wide(int kslices, int slots, int wide_blocks, bool force_narrow) const;

    int Hi_, H_, I_, Ho_, H_out_, E_, topk_max_, max_bsz_, slots_max_;
    int act_;
    float act_limit_, act_limit2_;
    bool gated_;
    int device_, num_sms_, cc_major_, cc_minor_, smem_optin_;
    std::vector<uint8_t> k2_gu_, k2_d_;
    int max_k2_gu_ = 0, max_k2_d_ = 0;
    bool gu_lo_ = false, gu_hi_ = false, d_lo_ = false, d_hi_ = false, split_sym_ok_ = false;
    bool dp4a_fits_[2][2] = {};         // dp4a kernels opted in: [bsz == 1][stage: 0 gate/up, 1 down]
    bool dp4a_lo_fits_[2][2] = {};      // the same, sized by the largest K <= 4 rate (split_concurrent)
    bool mma_a_local_fits_ = false;     // MMA gate/up can stage A in shared memory (bsz == 1 form)
    at::Tensor d_k2_gu_, d_k2_d_;
    std::vector<at::Tensor> refs_;      // private cloned CUDA pointer tables and bias tables
    std::vector<ByteRange> weight_ranges_;  // sorted, merged backing weight byte ranges
    const int64_t *g_t_ = nullptr, *g_s_ = nullptr, *g_v_ = nullptr;
    const int64_t *u_t_ = nullptr, *u_s_ = nullptr, *u_v_ = nullptr;
    const int64_t *d_t_ = nullptr, *d_s_ = nullptr, *d_v_ = nullptr;
    const int64_t *g_b_ = nullptr, *u_b_ = nullptr, *d_b_ = nullptr;
    Side main_, aux_;                   // aux_, out_aux_, aux_stream_, ev_fork_, ev_join_: only when split_sym_ok_
    at::Tensor out_aux_;
    cudaStream_t aux_stream_ = nullptr;
    cudaEvent_t ev_fork_ = nullptr, ev_join_ = nullptr, ev_done_ = nullptr;
    mutable cudaStream_t last_stream_ = nullptr;
    mutable bool has_last_stream_ = false;
    void destroy_cuda_objects() noexcept;
};

bool optionb_is_valid_k2(int64_t k2);
int optionb_is_hip();        // PQX_HIP of the build
int optionb_stage_bufs();    // PQX_STAGE_BUFS of the build
