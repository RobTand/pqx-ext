#pragma once

// SPDX-License-Identifier: MIT
// The UTQ serving plans of pqx_ext._utq (ABI v1): host classes, bound in csrc/utq/utq_bind.cpp.

#include <map>
#include <string>
#include <vector>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include "utq/utq_guards.h"
#include "utq/utq_leaf.h"

std::string utq1_target(int64_t device);
void utq_codeword_into(const at::Tensor& out);    // test hook: out F16 [65536] = C(s) of the device ALU-h2 path
int utq_is_hip();

constexpr int kUtqMaxSpans = 3 * kUtqMaxLeaves;

class Utq1LinearPlan
{
public:
    Utq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                    const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2);
    int64_t workspace_bytes(int64_t rows, int64_t selected) const;
    void run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work, const c10::optional<at::Tensor>& bias) const;
    void columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                      const c10::optional<at::Tensor>& bias) const;
    void decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const;
    std::vector<at::Tensor> resident_tensors() const;
    std::map<std::string, int64_t> info() const;

private:
    struct Call;                                    // the checked operands of one call (utq_host.cu)
    void prepare(Call& c, const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias, int64_t width) const;
    std::vector<at::Tensor> trellises_, su_, sv_;
    UtqShape shape_;
    UtqLeaf leaf_[kUtqMaxLeaves] = {};            // the bound leaves, built once (group_begin: 64-column groups)
    UtqLeaf tile_leaf_[kUtqMaxLeaves] = {};       // the same with group_begin in 128-column tiles
    PqxEpiSpan planes_[kUtqMaxSpans] = {};         // their byte spans, checked once
    int device_ = 0, num_sms_ = 0, target_ = kUtqTargetNone, total_groups_ = 0, k2_max_ = 0;
    UtqSlots slots_;                               // SMs and concurrent blocks of the GEMV and small-MMA kernels (occupancy)
};

class Utq1MoePlan
{
public:
    Utq1MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                 const std::vector<int64_t>& codec, const std::vector<int64_t>& k2, const std::vector<int64_t>& rotation,
                 const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit);
    int64_t workspace_bytes(int64_t rows) const;
    void run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& out,
                  const at::Tensor& work) const;
    std::vector<at::Tensor> resident_tensors() const;

private:
    static constexpr int64_t kUtqMoePassRows = 512;      // minimum pass size for workspace_bytes(rows)
    static constexpr int64_t kUtqMoeMaxPassRows = 2048;  // maximum dynamic pass size when larger workspace is supplied
    // Mode of M rows: F32 (decode kernels, 4 slots per chunk) up to 8 rows and while the slots are sparse (M topk <= 4 E,
    // at most about one 4-slot chunk per expert); H16 (32-slot MMA chunks) beyond
    bool moe_h16(int64_t rows) const { return rows > kUtqMGemv && rows * topk_ > 4 * E_; }
    struct Layout { int64_t pass = 0, S = 0, off = 0, sorted = 0, ex = 0, act = 0, y = 0, a16 = 0, total = 0; };
    const char* layout_for_pass(int64_t rows, int64_t max_pass, bool no_a16, Layout& l) const;
    const char* layout(int64_t rows, Layout& l) const { return layout_for_pass(rows, kUtqMoePassRows, false, l); }
    std::vector<at::Tensor> trellises_, su_, sv_;
    at::Tensor g2l_, table_;                         // table_: exactly 48 E R + 4 E bytes: the entries, then the order
    std::vector<PqxEpiSpan> planes_;                 // every nonempty plane span, checked once, sorted by start
    std::vector<uintptr_t> plane_end_max_;           // [i]: the largest end of planes_[0 .. i]
    bool writes_plane(const PqxEpiSpan& w) const;    // w overlaps a plane (O(log planes): run_into's check)
    int64_t H_ = 0, I_ = 0, Ia_ = 0, topk_ = 0, E_ = 0, R_ = 0;
    int device_ = 0, act_ = 0, shared_su_mode_ = 0;  // 0: distinct, 1: shared gate/up per expert, 2: shared across layer
    bool staged_ = true;                             // every role UTQ: the decode kernels run the staged decode
    bool can_no_a16_ = false;                        // staged, unrotated inputs, 128-aligned H and I: eligible for live FP16 A
    float limit_ = 0.0f;
};
