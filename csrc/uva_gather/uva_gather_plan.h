#pragma once
// SPDX-License-Identifier: MIT

#include <ATen/Tensor.h>
#include <memory>
#include <optional>
#include <string>

#include "uva_gather/uva_gather_guards.h"

bool uva_is_hip();

struct UvaDeviceCaps {
    std::string name;
    int integrated, unified_addressing, can_map_host_memory, multi_processor_count;
    uint64_t total_global_mem;
    bool is_uma;
    bool eligible() const {
        return !is_uma && uva_device_is_discrete_eligible(
            integrated, unified_addressing, can_map_host_memory, uva_is_hip());
    }
};

UvaDeviceCaps uva_device_capabilities(int device);

class UvaRowTablePlan {
public:
    static std::unique_ptr<UvaRowTablePlan> bind(UvaTableCodec codec, const at::Tensor& weight,
        const at::Tensor& scale, int device_index, int64_t row_offset, bool run_canary);
    ~UvaRowTablePlan();
    void gather_into(const at::Tensor& row_ids, at::Tensor out, int oob_policy,
                     const std::optional<at::Tensor>& oob_count) const;
    void close(bool sync_device);

    int codec() const { return codec_; }
    int device_index() const { return device_; }
    int64_t row_offset() const { return offset_; }
    int64_t num_rows() const { return rows_; }
    int64_t dim() const { return dim_; }
    bool is_closed() const { return closed_; }
    uint64_t weight_nbytes() const { return weight_bytes_; }
    uint64_t scale_nbytes() const { return scale_bytes_; }

private:
    struct Owners;
    UvaRowTablePlan() = default;
    void canary() const;
    std::unique_ptr<Owners> owners_;
    UvaTableCodec codec_;
    at::ScalarType dtype_;
    int device_;
    int64_t offset_, rows_, dim_;
    uint64_t weight_bytes_, scale_bytes_ = 0;
    bool closed_ = false;
};
