#pragma once

// SPDX-License-Identifier: MIT
// The ATGQ serving plans of pqx_ext._atgq (ABI v1): host classes, bound in csrc/atgq/atgq_bind.cpp.

#include <map>
#include <string>
#include <vector>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include "atgq/atgq_guards.h"
#include "atgq/atgq_leaf.h"

std::string atgq1_target(int64_t device);
void atgq_codeword_into(const at::Tensor& out);    // test hook: out F16 [65536] = C(s) of the device ALU-h2 path
int atgq_is_hip();

constexpr int kAtgqMaxSpans = 3 * kAtgqMaxLeaves;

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
    void prepare(Call& c, const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias, int64_t width) const;
    std::vector<at::Tensor> trellises_, su_, sv_;
    AtgqShape shape_;
    AtgqLeaf leaf_[kAtgqMaxLeaves] = {};            // the bound leaves, built once
    PqxEpiSpan planes_[kAtgqMaxSpans] = {};         // their byte spans, checked once
    int device_ = 0, num_sms_ = 0, target_ = kAtgqTargetNone, total_groups_ = 0;
    AtgqSlots slots_;                               // concurrent blocks of each GEMV and MMA kernel (measured occupancy)
};

class Atgq1MoePlan
{
public:
    Atgq1MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                 const std::vector<int64_t>& codec, const std::vector<int64_t>& k2, const std::vector<int64_t>& rotation,
                 const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit);
    int64_t workspace_bytes(int64_t rows) const;
    void run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& out,
                  const at::Tensor& work) const;
    std::vector<at::Tensor> resident_tensors() const;

private:
    static constexpr int64_t kAtgqMoePassRows = 512;   // token rows of one pass of the routed pipeline (workspace bound)
    // Mode of M rows: F32 (decode kernels, 4 slots per chunk) up to 8 rows and while the slots are sparse (M topk <= 4 E,
    // at most about one 4-slot chunk per expert); H16 (32-slot MMA chunks) beyond
    bool moe_h16(int64_t rows) const { return rows > kAtgqMGemv && rows * topk_ > 4 * E_; }
    struct Layout { int64_t S = 0, off = 0, sorted = 0, ex = 0, act = 0, y = 0, a16 = 0, total = 0; };
    const char* layout(int64_t rows, Layout& l) const;
    std::vector<at::Tensor> trellises_, su_, sv_;
    at::Tensor g2l_, table_;                         // table_: exactly 48 E R + 4 E bytes: the entries, then the order
    std::vector<PqxEpiSpan> planes_;                 // every nonempty plane span, checked once, sorted by start
    std::vector<uintptr_t> plane_end_max_;           // [i]: the largest end of planes_[0 .. i]
    bool writes_plane(const PqxEpiSpan& w) const;    // w overlaps a plane (O(log planes): run_into's check)
    int64_t H_ = 0, I_ = 0, Ia_ = 0, topk_ = 0, E_ = 0, R_ = 0;
    int device_ = 0, act_ = 0;
    bool staged_ = true;                             // every role ATGQ: the decode kernels run the staged decode
    float limit_ = 0.0f;
};
