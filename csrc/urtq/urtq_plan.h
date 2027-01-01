#pragma once

// SPDX-License-Identifier: MIT
// The URTQ serving plans of pqx_ext._urtq (ABIs 1 and 2): host classes, bound in csrc/urtq/urtq_bind.cpp.

#include <map>
#include <string>
#include <vector>
#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include "urtq/mxfp4_lattice.h"
#include "urtq/urtq_guards.h"

std::string urtq1_target(int64_t device);
void urtq_codeword_into(const at::Tensor& out);    // test hook: out F16 [65536] = C(s) of the device ALU-h2 path
int urtq_is_hip();

at::Tensor mxfp4_plane(const at::Tensor& scales, const at::Tensor& weights);

// The device tensors of a plan. The kernels hold their addresses, so each one has a private view: a caller who rebinds its own tensor, or
// one of tensors(), moves nothing here.
class PqxPlanes
{
public:
    void add(const at::Tensor& t, const char* name);
    void seal(const char* who);                      // refuses a null or wrapped span
    // Before the launches of a call: refuses a storage that was resized in place, and a written buffer w[i] over a tensor (in O(log n))
    void check(const PqxEpiSpan* w, int nw, const char* who) const;
    std::vector<at::Tensor> tensors() const;         // new views in the order of add
private:
    struct Memory { const c10::StorageImpl* storage; const void* data; size_t bytes; };
    std::vector<at::Tensor> tensors_;
    std::vector<Memory> memory_;                     // the distinct storages that can be resized: those of the caller
    std::vector<PqxEpiSpan> spans_;                  // the nonempty spans, sorted by start
    std::vector<uintptr_t> end_max_;                 // [i]: the largest end of spans_[0 .. i]
};

class Mxfp4LatticePlan
{
public:
    Mxfp4LatticePlan(const at::Tensor& trellis, const at::Tensor& plane);
    void decode_into(const at::Tensor& out) const { apply(nullptr, out); }
    void run_into(const at::Tensor& x, const at::Tensor& out) const { apply(&x, out); }
    std::vector<at::Tensor> resident_tensors() const { return kept_.tensors(); }
private:
    void apply(const at::Tensor* x, const at::Tensor& out) const;
    PqxPlanes kept_;                                 // the trellis and the plane
    MxDecode p_;
    int device_;
};

// The routed SwiGLU experts w2(w silu(w1 x) (w3 x)) of a layer in MXL1. Writes the term of each slot and leaves other slots as they are.
class Mxfp4MoePlan
{
public:
    Mxfp4MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& planes, const at::Tensor& g2l, int64_t H, int64_t I,
                 int64_t topk, double limit, bool round_expert_bf16);
    int64_t workspace_bytes(int64_t rows) const;
    void run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& terms, const at::Tensor& work) const;
    std::vector<at::Tensor> resident_tensors() const { return kept_.tensors(); }
private:
    at::Tensor g2l_, table_;                         // table_: MxMoeEntry [E][3], the w1, w3 and w2 of each local expert
    PqxPlanes kept_;                                 // the trellises, the planes, g2l_ and table_
    int64_t H_, I_, topk_, E_;
    int device_;
    float limit_;
    bool round_;
};

constexpr int kUrtqMaxSpans = 3 * kUrtqMaxLeaves;

class Urtq1LinearPlan
{
public:
    Urtq1LinearPlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                    const std::vector<at::Tensor>& sv, const std::vector<int64_t>& k2, const std::vector<std::string>& act = {}, bool grouped = false);
    // The prefill activation format that each leaf executes in a call of `rows` rows: the requested one, or bf16 (A16) when this
    // device has no kernel for it or the call has at most kUrtqMBlas rows. rows = -1: a long call
    std::vector<std::string> activation_formats(int64_t rows = -1) const;
    int64_t workspace_bytes(int64_t rows, int64_t selected) const;
    void run_into(const at::Tensor& x, const at::Tensor& out, const at::Tensor& work, const c10::optional<at::Tensor>& bias) const;
    void columns_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& out, const at::Tensor& work,
                      const c10::optional<at::Tensor>& bias) const;
    void decode_tiles_into(const at::Tensor& tile_ids, const at::Tensor& out) const;
    std::vector<at::Tensor> resident_tensors() const;
    std::map<std::string, int64_t> info() const;

private:
    friend class Urtq1LinearPlanV2;
    Urtq1LinearPlan(bool v2, const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su,
                    const std::vector<at::Tensor>& sv, const std::vector<int64_t>& rates, const std::vector<std::string>& act, bool grouped);
    struct Call;                                    // the checked operands of one call (urtq_host.cu)
    // The leaves that one pass serves: all leaves of a low-bit format, or adjacent leaves with their own A16 plan `a16`. A BLAS sum
    // can depend on the width of the operand, so an A16 pass computes every whole shared-su span that holds an A16 leaf. The A16
    // passes come first, and the low-bit passes then overwrite their columns
    struct Run { std::vector<int> leaves; int mode; std::vector<Urtq1LinearPlan> a16; };
    Urtq1LinearPlan(const Urtq1LinearPlan& whole, int first, int count);
    void set_modes(const std::vector<std::string>& act);
    UrtqLinearRun workspace_run(const Run& r) const;
    void run_low(const Run& r, const Call& c, uint8_t* wb, const UrtqActLayout& l) const;
    void run_a16(Call& c, uint8_t* wb, const UrtqLayout& l) const;
    std::vector<Run> runs_;                         // empty: every leaf is A16
    int act_[kUrtqMaxLeaves] = {};                   // UrtqActMode
    int32_t leaf_exp_[kUrtqMaxLeaves] = {};           // el of the FP8 and NVFP4 leaves
    int64_t stride_ = 0;                            // columns of an output row
    bool v2_ = false;
    bool grouped_ = false;                          // x is [M, num_leaves K] and leaf i reads columns [i K, (i + 1) K)
    int64_t split_tile_cols_ = 0;                   // whole-plan 128-col tile count for split-K parity on A16 sub-plans
    void prepare(Call& c, const at::Tensor& x, const at::Tensor& out, const c10::optional<at::Tensor>& bias, int64_t width) const;
    std::vector<at::Tensor> trellises_, su_, sv_;
    UrtqShape shape_;
    UrtqLeaf leaf_[kUrtqMaxLeaves] = {};            // the bound leaves, built once (group_begin: 64-column groups)
    UrtqLeaf tile_leaf_[kUrtqMaxLeaves] = {};       // the same with group_begin in 128-column tiles
    PqxEpiSpan planes_[kUrtqMaxSpans] = {};         // their byte spans, checked once
    int device_ = 0, num_sms_ = 0, target_ = kUrtqTargetNone, total_groups_ = 0, k4_max_ = 0;
    UrtqSlots slots_;                               // SMs and concurrent blocks of the GEMV and small-MMA kernels (occupancy)
};

class Urtq1MoePlan
{
public:
    Urtq1MoePlan(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                 const std::vector<int64_t>& codec, const std::vector<int64_t>& k2, const std::vector<int64_t>& rotation,
                 const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit,
                 bool reference = false, bool round_expert_bf16 = true);
    int64_t workspace_bytes(int64_t rows) const;
    void run_into(const at::Tensor& x, const at::Tensor& ids, const at::Tensor& weights, const at::Tensor& out,
                  const at::Tensor& work) const;
    std::vector<at::Tensor> resident_tensors() const { return kept_.tensors(); }

private:
    friend class Urtq1MoePlanV2;
    Urtq1MoePlan(bool v2, const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                 const std::vector<int64_t>& codec, const std::vector<int64_t>& rates, const std::vector<int64_t>& rotation,
                 const at::Tensor& g2l, int64_t H, int64_t I, int64_t topk, const std::string& activation, double limit,
                 bool reference, bool round_expert_bf16);
    UrtqMoeShape moe_shape() const { return {H_, I_, topk_, E_, g2l_.numel(), R_, shared_su_mode_, reference_ != 0}; }
    at::Tensor g2l_, table_;                         // table_: exactly 48 E R + 4 E bytes: the entries, then the order
    PqxPlanes kept_;                                 // the trellis, su and sv of each entry, then g2l_ and table_
    int64_t H_ = 0, I_ = 0, Ia_ = 0, topk_ = 0, E_ = 0, R_ = 0;
    int device_ = 0, act_ = 0, shared_su_mode_ = 0, k4_max_ = 0;  // 0: distinct, 1: shared gate/up per expert, 2: shared across layer
    bool v2_ = false;
    bool staged_ = true;                             // every role URTQ: the decode kernels run the staged decode
    float limit_ = 0.0f;
    int reference_ = kUrtqMoeWeighted;               // UrtqMoeReference
};

class Urtq1LinearPlanV2 final : public Urtq1LinearPlan
{
public:
    Urtq1LinearPlanV2(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                      const std::vector<std::string>& act, bool grouped, const std::vector<int64_t>& k4)
        : Urtq1LinearPlan(true, trellises, su, sv, k4, act, grouped) {}
};

class Urtq1MoePlanV2 final : public Urtq1MoePlan
{
public:
    Urtq1MoePlanV2(const std::vector<at::Tensor>& trellises, const std::vector<at::Tensor>& su, const std::vector<at::Tensor>& sv,
                   const std::vector<int64_t>& codec, const std::vector<int64_t>& rotation, const at::Tensor& g2l, int64_t H, int64_t I,
                   int64_t topk, const std::string& activation, double limit, bool reference, bool round_expert_bf16, const std::vector<int64_t>& k4)
        : Urtq1MoePlan(true, trellises, su, sv, codec, k4, rotation, g2l, H, I, topk, activation, limit, reference, round_expert_bf16) {}
};
