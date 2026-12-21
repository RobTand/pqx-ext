#pragma once

// SPDX-License-Identifier: MIT
// The ATGQ serving plans of pqx_ext._atgq (ABI v1): host classes, bound in csrc/atgq/atgq_bind.cpp.

#include <map>
#include <string>
#include <vector>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include "atgq/atgq_guards.h"

std::string atgq1_target(int64_t device);
void atgq_codeword_into(const at::Tensor& out);    // test hook: out F16 [65536] = C(s) of the device ALU-h2 path
int atgq_is_hip();

class Atgq1LinearPlan
{
public:
    Atgq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                    const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2);
    int64_t workspace_bytes(int64_t rows, int64_t selected) const;
    void run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work, const c10::optional<at::Tensor>& bias) const;
    void columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                      const c10::optional<at::Tensor>& bias) const;
    void decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const;
    std::vector<at::Tensor> resident_tensors() const;
    std::map<std::string, int64_t> info() const;

private:
    struct Call;                                    // the checked operands of one call (atgq_host.cu)
    Call prepare(const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias, int64_t width,
                 const char* who) const;
    std::vector<at::Tensor> trellises_, su_, sv_;
    AtgqShape shape_;
    int su_idx_[kAtgqMaxLeaves] = {};
    int device_ = 0, num_sms_ = 0, target_ = kAtgqTargetNone, scale_bf16_ = 0;
};
