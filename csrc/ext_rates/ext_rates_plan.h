#pragma once

// SPDX-License-Identifier: MIT
// ExtRatesPlan: validated, preallocated state of one extended trellis leaf (mul1, K = k2 / 2).
// Host contract only; the kernels are adapted from exllamav3 v1.7.4 (MIT, Copyright (c) 2025
// Turboderp), see ext_rates_dev.cuh. The constructor is the prepare step: it validates every
// tensor, reserves the serving scratch of the current stream and refuses to run under CUDA graph
// capture. The serving plans of one (device, stream) share one scratch buffer, sized to the largest
// of them and freed with the last of them. gemv and mma allocate only on a stream whose scratch is
// missing or smaller, and refuse that under capture; reconstruct allocates nothing.

#include <ATen/ATen.h>
#include <cstdint>
#include <map>
#include <memory>
#include <string>

template <class Buf> class XrScratch;   // ext_rates_host.cu

class ExtRatesPlan
{
public:
    // has_out_had true:  y = ((x * suh) H) W_inner H * svh, svh is required.
    // has_out_had false: y = ((x * suh) H) W_inner [* svh], svh may be null (unit output scale).
    // suh is always required. Serving needs k2 in {9, 11, 13}; reconstruct also takes {3, 5, 7}.
    // max_rows 0, or k2 in {3, 5, 7}, makes a reconstruct-only plan: no scratch, gemv and mma refuse.
    ExtRatesPlan(const c10::optional<at::Tensor>& trellis, const c10::optional<at::Tensor>& suh,
                 const c10::optional<at::Tensor>& svh, int64_t k2, int64_t in_features, int64_t out_features,
                 bool has_out_had, int64_t max_rows, double out_scale, double out_scale2);
    ExtRatesPlan(const ExtRatesPlan&) = delete;
    ExtRatesPlan& operator=(const ExtRatesPlan&) = delete;

    // x [m, in_features] fp16, out [m, out_features] fp16, bf16 or fp32. 1 <= m <= max_rows.
    void gemv(const at::Tensor& x, const at::Tensor& out) const;
    void mma(const at::Tensor& x, const at::Tensor& out) const;
    // out [in_pad, out_pad] (or [out_pad, in_pad] when transposed). fmt 0: fp16, 1: bf16,
    // 2: one byte per weight from lut [1024] uint8 (int8, uint8 or float8_e4m3fn target).
    void reconstruct(const at::Tensor& out, int64_t fmt, const c10::optional<at::Tensor>& lut, bool transposed) const;
    void poison_scratch();   // 0xFF (NaN) into the scratch of the current stream; no-op when reconstruct-only
    std::map<std::string, int64_t> info() const;

private:
    void check_prepared() const;
    void serve(const at::Tensor& x, const at::Tensor& out, bool tensor_core) const;

    at::Tensor trellis_, suh_, svh_;
    std::shared_ptr<XrScratch<at::Tensor>> scratch_;   // null when reconstruct-only
    uintptr_t trellis_ptr_ = 0, suh_ptr_ = 0, svh_ptr_ = 0;
    bool has_svh_ = false, has_out_had_ = true;
    int device_ = 0, k2_ = 0, sm_count_ = 1;
    int in_f_ = 0, out_f_ = 0, in_pad_ = 0, out_pad_ = 0, max_rows_ = 0;
    float out_scale_ = 1.0f, out_scale2_ = 1.0f;
};

bool ext_rates_is_serving_k2(int64_t k2);
int ext_rates_is_hip();      // PQX_HIP of the build
int ext_rates_stage_bufs();  // PQX_STAGE_BUFS of the build
