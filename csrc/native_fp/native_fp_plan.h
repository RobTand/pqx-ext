#pragma once

// SPDX-License-Identifier: MIT
// Host declarations for pqx_ext._native_fp (CUDA sm_80..sm_121a and ROCm gfx1151/gfx1201).

#include <ATen/Tensor.h>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

struct NativeFpCaps {
    int abi_version = 1;
    std::string backend;       // "cuda" or "rocm"
    std::string arch;          // e.g. "sm_121a", "sm_89", "sm_86", "sm_80", "gfx1201", "gfx1151"
    std::string device_name;
    int warp_size = 32;
    int sm_count = 0;
    int is_uma = 0;
    int64_t max_smem_per_sm = 0;
    int64_t max_smem_per_block = 0;
    int has_hw_fp4 = 0;
    int has_hw_mxfp4 = 0;
    int has_hw_fp8 = 0;
    int has_hw_fp16_tc = 0;
};

int nfp_is_hip();
NativeFpCaps nfp_device_capabilities(int64_t device);
void nfp_prepare_blas_device(int64_t device);

int64_t nfp_linear_workspace_bytes_host(int64_t m, int64_t n, int64_t k, int64_t fmt,
                                        int64_t out_elem_bytes = 2, int64_t backend = 0);

void nfp_dequant_into(
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    int64_t fmt,
    at::Tensor& out);

void nfp_gemv_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt,
    at::Tensor& out,
    at::Tensor& work);

void nfp_dequant_blas_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt,
    at::Tensor& out,
    at::Tensor& work);

// Returns true if native hardware FP8 Tensor Core GEMM executed; false if caller should fall back to dequant_blas.
bool nfp_hw_fp8_gemm_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt,
    at::Tensor& out,
    at::Tensor& work);

// Returns true if native hardware FP4 Tensor Core GEMM (Blackwell) executed; false if caller should fall back.
bool nfp_hw_fp4_gemm_into(
    const at::Tensor& x,
    const at::Tensor& weight,
    const at::Tensor& weight_scale,
    const std::optional<at::Tensor>& weight_global_scale,
    const std::optional<at::Tensor>& input_global_scale,
    const std::optional<at::Tensor>& bias,
    int64_t fmt,
    at::Tensor& out,
    at::Tensor& work);

// Stateful MoE device plan holding a single exact-sized NativeFpExpertEntry[2*E] device table + optional g2l.
class NativeFpMoeDevicePlan {
public:
    NativeFpMoeDevicePlan(
        const std::vector<at::Tensor>& gate_up_weights,
        const std::vector<std::optional<at::Tensor>>& gate_up_scales,
        const std::vector<std::optional<at::Tensor>>& gate_up_global_scales,
        const std::vector<at::Tensor>& down_weights,
        const std::vector<std::optional<at::Tensor>>& down_scales,
        const std::vector<std::optional<at::Tensor>>& down_global_scales,
        const std::vector<int64_t>& expert_formats,
        const std::optional<at::Tensor>& g2l,
        int64_t h,
        int64_t i_dim,
        int64_t act_kind,
        double limit);

    int64_t workspace_bytes(int64_t rows, int64_t topk, int64_t elem_bytes) const;

    // mode: 0 = auto, 1 = decode_gemv, 2 = prefill_grouped
    void run_into(
        const at::Tensor& x,
        const at::Tensor& topk_ids,
        const at::Tensor& topk_weights,
        at::Tensor& out,
        at::Tensor& work,
        int64_t mode,
        bool accumulate) const;

    std::vector<at::Tensor> resident_tensors() const;
    std::unordered_map<std::string, int64_t> info() const;

private:
    int device_ = 0;
    int64_t e_local_ = 0;
    int64_t e_global_ = 0;
    int64_t h_ = 0;
    int64_t i_dim_ = 0;
    int64_t act_kind_ = 0;
    float limit_ = 0.0f;

    // Keep Python tensor references alive for the lifetime of the plan (zero-copy pointers in device table).
    std::vector<at::Tensor> gu_w_;
    std::vector<std::optional<at::Tensor>> gu_s_;
    std::vector<std::optional<at::Tensor>> gu_gs_;
    std::vector<at::Tensor> dn_w_;
    std::vector<std::optional<at::Tensor>> dn_s_;
    std::vector<std::optional<at::Tensor>> dn_gs_;
    std::vector<int64_t> fmts_;

    at::Tensor table_;               // uint8 [2 * E_local * 64] exact resident table
    std::optional<at::Tensor> g2l_;  // optional int32 [E_global]
};
