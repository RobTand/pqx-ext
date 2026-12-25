#pragma once

// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PrismaQuant Contributors
//
// Public declarations for pqx_ext._ring: clean-room n-gram hashing, coalesced POSIX pread gather
// (synchronous and asynchronous), and GPU ring-embedding dequantization with optional Walsh-Hadamard
// rotation and per-head auxiliary scaling/bias.

#include <cstdint>
#include <memory>
#include <string>

// Pure C++17 host cores (also compiled directly with -DPQX_RING_HOST_TEST without PyTorch headers).
int64_t pqx_ring_hash_core(
    const int64_t* ids,
    int64_t B,
    int64_t T,
    int64_t seq_len,
    const int64_t* multipliers,
    int64_t L,
    const int64_t* offsets,
    const int64_t* sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    int64_t* uids_out,
    int64_t* inverse_out,
    int32_t* heads_out);

bool pqx_ring_gather_sync_core(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    const int64_t* uids,
    int64_t n_uids,
    int64_t uid_base,
    uint8_t* dst,
    std::string* err_out);

// inline_runs: when the rows form at most this many contiguous runs, the calling thread reads them before the return
// and no pool thread wakes. A caller asks for it when no other work hides the read. A failure still appears in wait.
int64_t pqx_ring_gather_start_core(
    int fd,
    int64_t base_offset,
    int64_t row_bytes,
    const int64_t* uids,
    int64_t n_uids,
    int64_t uid_base,
    int64_t num_rows,
    uint8_t* dst,
    std::shared_ptr<void> keepalive,
    std::string* err_out,
    bool* index_err_out,
    int64_t inline_runs = 0);

bool pqx_ring_gather_wait_core(
    int64_t handle,
    std::string* err_out,
    std::shared_ptr<void>* keepalive_out = nullptr);

#if !defined(PQX_RING_HOST_TEST)

#include <ATen/ATen.h>
#include <c10/util/Optional.h>

int ring_is_hip();

int64_t ngram_hash_cpu(
    const at::Tensor& ids,
    int64_t seq_len,
    const at::Tensor& multipliers,
    const at::Tensor& offsets,
    const at::Tensor& sizes,
    int64_t heads_per_ngram,
    int64_t eos_token,
    at::Tensor uids,
    at::Tensor inverse,
    at::Tensor heads);

void ngram_gather_cpu(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    at::Tensor out);

int64_t ngram_gather_start_cpu(
    int64_t fd,
    int64_t base_offset,
    int64_t row_bytes,
    const at::Tensor& uids,
    int64_t uid_base,
    int64_t num_rows,
    at::Tensor out,
    int64_t inline_runs = 0);

void ngram_gather_wait_cpu(int64_t handle);

void ngram_dequant(
    const at::Tensor& packed,
    int64_t K,
    const c10::optional<at::Tensor>& heads,
    const c10::optional<at::Tensor>& aux,
    at::Tensor out,
    bool rotate);

#endif
