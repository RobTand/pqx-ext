#pragma once

// SPDX-License-Identifier: MIT
// The ATGQ encoder of pqx_ext._atgq_encode (imported only through pqx_ext.encode; vLLM never loads it).

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>

void atgq_trellis_search(const at::Tensor& x, const at::Tensor& gain, int64_t k2, const at::Tensor& codes_out,
                         const at::Tensor& values_out, const at::Tensor& work, const c10::optional<at::Tensor>& prev,
                         int64_t cut, bool affine, const c10::optional<at::Tensor>& status);
int64_t atgq_trellis_search_workspace_bytes(int64_t tiles, int64_t k2);
void atgq_pack(const at::Tensor& windows, int64_t k2, const at::Tensor& out, const c10::optional<at::Tensor>& status);
at::Tensor atgq_codeword_table(int64_t device);
int atgq_encode_is_hip();
