#pragma once

// SPDX-License-Identifier: MIT
// The URTQ encoder of pqx_ext._urtq_encode (imported only through pqx_ext.encode; vLLM never loads it).

#include <ATen/Tensor.h>
#include <c10/util/Optional.h>
#include <tuple>

int64_t mxfp4_workspace_bytes(int64_t tiles, int64_t q);
std::tuple<at::Tensor, at::Tensor> mxfp4_search(const at::Tensor& x, const at::Tensor& gain, const at::Tensor& exponents,
    const at::Tensor& plane, int64_t q, const at::Tensor& work, const c10::optional<at::Tensor>& status);

void urtq_trellis_search(const at::Tensor& x, const at::Tensor& gain, int64_t k2, const at::Tensor& codes_out,
                         const at::Tensor& values_out, const at::Tensor& work, const c10::optional<at::Tensor>& prev,
                         int64_t cut, bool affine, const c10::optional<at::Tensor>& status);
int64_t urtq_trellis_search_workspace_bytes(int64_t tiles, int64_t k2);
void urtq_pack(const at::Tensor& windows, int64_t k2, const at::Tensor& out, const c10::optional<at::Tensor>& status);
at::Tensor urtq_codeword_table(int64_t device);
int urtq_encode_is_hip();
void urtq_trellis_search_k4(const at::Tensor& x, const at::Tensor& gain, const at::Tensor& codes_out,
                            const at::Tensor& values_out, const at::Tensor& work, int64_t k4, const c10::optional<at::Tensor>& prev,
                            int64_t cut, bool affine, const c10::optional<at::Tensor>& status);
void urtq_pack_k4(const at::Tensor& windows, const at::Tensor& out, int64_t k4, const c10::optional<at::Tensor>& status);
int64_t urtq_trellis_search_workspace_bytes_k4(int64_t tiles, int64_t k4);
