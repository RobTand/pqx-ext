// SPDX-License-Identifier: MIT
// Host side of pqx_ext._atgq_encode: checks and launches of the canonical trellis search, the packer and the book.
// Every call runs on the current stream of its device and allocates no workspace. With a status tensor a call never
// synchronizes: the kernels OR violation bits into it and the caller reads it once per batch. Without one the call
// uses a 4 B device word, waits for it and raises on a nonzero value (ABI Amendment B).

#include <cstdio>
#include <limits>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include "atgq_encode/atgq_encode_plan.h"
#include "atgq_encode/atgq_viterbi.cuh"
#include "atgq/atgq_guards.h"

int atgq_encode_is_hip() { return PQX_HIP; }

constexpr int64_t kAtgqEncGrid = int64_t(1) << 20;       // blocks per launch (HIP: grid x threads below 2^32)

static cudaStream_t enc_stream(const at::Tensor& t) { return at::cuda::getCurrentCUDAStream(t.device().index()).stream(); }

static void enc_launched(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

// A contiguous plain tensor of dtype and sizes on dev, aligned, inside its storage
static void enc_check(const at::Tensor& t, const char* who, const char* name, at::ScalarType dt,
                      std::initializer_list<int64_t> sizes, c10::Device dev, int64_t align)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == dt && t.dim() == static_cast<int64_t>(sizes.size()),
                who, ": ", name, " must be a ", sizes.size(), "-dim ", dt, " tensor on ", dev);
    int i = 0;
    for (const int64_t s : sizes)
    {
        TORCH_CHECK(s < 0 || t.size(i) == s, who, ": ", name, " dim ", i, " is ", t.size(i), ", want ", s);
        ++i;
    }
    TORCH_CHECK(t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage() && t.storage_offset() >= 0,
                who, ": ", name, " must be a contiguous plain tensor");
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % align == 0, who, ": ", name, " must be ", align, " B aligned");
    TORCH_CHECK((t.storage_offset() + t.numel()) * t.element_size() <= static_cast<int64_t>(t.storage().nbytes()),
                who, ": ", name, " exceeds its storage");
}

static PqxEpiSpan enc_span(const at::Tensor* t, int64_t bytes, uintptr_t align, const char* name)
{
    return pqx_epi_span(t ? t->data_ptr() : nullptr, t ? bytes : 0, align, name);
}

static int64_t bytes_of(const at::Tensor& t) { return t.numel() * t.element_size(); }

// The status word of a call: the caller's (checked) or a zeroed 4 B device word the call reads back
static at::Tensor enc_status(const c10::optional<at::Tensor>& status, const char* who, c10::Device dev)
{
    if (!status.has_value()) return at::zeros({1}, at::TensorOptions().dtype(at::kInt).device(dev));
    enc_check(*status, who, "status", at::kInt, {1}, dev, 4);
    return *status;
}

static void enc_verdict(const c10::optional<at::Tensor>& status, const at::Tensor& word, const char* who)
{
    if (status.has_value()) return;
    const int bits = word.item<int>();
    char hex[16];
    std::snprintf(hex, sizeof hex, "0x%x", static_cast<unsigned>(bits));
    TORCH_CHECK(bits == 0, who, ": encoder integrity status ", hex, " (0x1 nonfinite x or gain, 0x2 FP16 cost overflow or unreachable boundary, 0x4 invalid prev or ring, "
                "0x8 pack overlap)");
}

int64_t atgq_trellis_search_workspace_bytes(int64_t tiles, int64_t k2)
{
    TORCH_CHECK(atgq_valid_k2(k2), "atgq_trellis_search_workspace_bytes: k2 must be in 4..14 or 16");
    TORCH_CHECK(tiles >= 0 && tiles <= (int64_t(1) << 31) - 1, "atgq_trellis_search_workspace_bytes: tiles must be in [0, 2^31)");
    return tiles * 256 * kAtgqVitHistStep;
}

void atgq_trellis_search(const at::Tensor& x, const at::Tensor& gain, int64_t k2, const at::Tensor& codes_out,
                         const at::Tensor& values_out, const at::Tensor& work, const c10::optional<at::Tensor>& prev,
                         int64_t cut, bool affine, const c10::optional<at::Tensor>& status)
{
    const char* who = "atgq_trellis_search";
    TORCH_CHECK(atgq_valid_k2(k2), who, ": k2 must be in 4..14 or 16 (2 to 8 bits; 7.5 is not a rate)");
    TORCH_CHECK(cut == 0 || cut == 32 || cut == 64 || cut == 128 || cut == 256, who, ": cut must be 0, 32, 64, 128 or 256");
    TORCH_CHECK(x.defined() && x.is_cuda() && x.dim() == 2, who, ": x must be a device F32 [T, 256] tensor");
    const c10::Device dev = x.device();
    const int64_t T = x.size(0);
    const int64_t active = atgq_trellis_search_workspace_bytes(T, k2);
    enc_check(x, who, "x", at::kFloat, {T, 256}, dev, 16);
    enc_check(gain, who, "gain", at::kHalf, {T, 256}, dev, 16);
    enc_check(codes_out, who, "codes_out", at::kShort, {T, 256}, dev, 16);
    enc_check(values_out, who, "values_out", at::kFloat, {T, 256}, dev, 16);
    enc_check(work, who, "work", at::kByte, {-1}, dev, 256);
    TORCH_CHECK(work.numel() >= active, who, ": work holds ", work.numel(), " B, the search needs ", active);
    TORCH_CHECK((cut > 0) == prev.has_value(), who, ": prev is required with cut > 0 and refused without");
    if (prev.has_value()) enc_check(*prev, who, "prev", at::kShort, {T, 256}, dev, 16);
    if (status.has_value()) enc_check(*status, who, "status", at::kInt, {1}, dev, 4);
    // Writes: codes, values, the active workspace and status; reads: x, gain, prev. No write meets another buffer.
    const PqxEpiSpan w[4] = {enc_span(&codes_out, bytes_of(codes_out), 16, "codes_out"),
                             enc_span(&values_out, bytes_of(values_out), 16, "values_out"),
                             enc_span(&work, active, 256, "work"),
                             enc_span(status.has_value() ? &*status : nullptr, 4, 4, "status")};
    const PqxEpiSpan r[3] = {enc_span(&x, bytes_of(x), 16, "x"), enc_span(&gain, bytes_of(gain), 16, "gain"),
                             enc_span(prev.has_value() ? &*prev : nullptr, prev.has_value() ? bytes_of(*prev) : 0, 16, "prev")};
    const char* why = pqx_epi_check_spans(w, 4, r, 3);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    if (T == 0) return;
    const at::cuda::CUDAGuard guard(dev);
    const at::Tensor word = enc_status(status, who, dev);
    AtgqVitParams p{x.data_ptr<float>(), reinterpret_cast<const uint16_t*>(gain.data_ptr()),
                    prev.has_value() ? prev->data_ptr<int16_t>() : nullptr, codes_out.data_ptr<int16_t>(),
                    values_out.data_ptr<float>(), work.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(word.data_ptr()),
                    0, static_cast<int>(cut), affine ? 1 : 0};
    const cudaStream_t st = enc_stream(x);
    using VitKernel = void (*)(AtgqVitParams);
    const VitKernel kernels[17] = {nullptr, nullptr, nullptr, nullptr, atgq_viterbi_k4, atgq_viterbi_k5, atgq_viterbi_k6,
                                   atgq_viterbi_k7, atgq_viterbi_k8, atgq_viterbi_k9, atgq_viterbi_k10, atgq_viterbi_k11,
                                   atgq_viterbi_k12, atgq_viterbi_k13, atgq_viterbi_k14, nullptr, atgq_viterbi_k16};
    const VitKernel vit = kernels[k2];
    for (p.tile0 = 0; p.tile0 < T; p.tile0 += kAtgqEncGrid)
    {
        const int64_t n = T - p.tile0 < kAtgqEncGrid ? T - p.tile0 : kAtgqEncGrid;
        vit<<<dim3(static_cast<unsigned>(n)), kAtgqVitThreads, 0, st>>>(p);
        enc_launched(who);
    }
    enc_verdict(status, word, who);
}

void atgq_pack(const at::Tensor& windows, int64_t k2, const at::Tensor& out, const c10::optional<at::Tensor>& status)
{
    const char* who = "atgq_pack";
    TORCH_CHECK(atgq_valid_k2(k2), who, ": k2 must be in 4..14 or 16");
    TORCH_CHECK(windows.defined() && windows.is_cuda() && windows.dim() == 2, who, ": windows must be a device I16 [T, 256] tensor");
    const c10::Device dev = windows.device();
    const int64_t T = windows.size(0);
    enc_check(windows, who, "windows", at::kShort, {T, 256}, dev, 16);
    enc_check(out, who, "out", at::kShort, {T, 8 * k2}, dev, 16);
    if (status.has_value()) enc_check(*status, who, "status", at::kInt, {1}, dev, 4);
    const PqxEpiSpan w[2] = {enc_span(&out, bytes_of(out), 16, "out"),
                             enc_span(status.has_value() ? &*status : nullptr, 4, 4, "status")};
    const PqxEpiSpan r[1] = {enc_span(&windows, bytes_of(windows), 16, "windows")};
    const char* why = pqx_epi_check_spans(w, 2, r, 1);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    if (T == 0) return;
    const at::cuda::CUDAGuard guard(dev);
    const at::Tensor word = enc_status(status, who, dev);
    const int64_t words = T * 4 * k2, step = kAtgqEncGrid * 256;
    for (int64_t w0 = 0; w0 < words; w0 += step)
    {
        const int64_t n = words - w0 < step ? words - w0 : step;
        atgq_pack_words<<<static_cast<unsigned>((n + 255) / 256), 256, 0, enc_stream(windows)>>>(
            reinterpret_cast<const uint16_t*>(windows.data_ptr()), reinterpret_cast<uint32_t*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(word.data_ptr()), w0, words, static_cast<int>(k2));
        enc_launched(who);
    }
    enc_verdict(status, word, who);
}

at::Tensor atgq_codeword_table(int64_t device)
{
    int count = 0;
    const bool ok = cudaGetDeviceCount(&count) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    TORCH_CHECK(ok && device >= 0 && device < count && device <= std::numeric_limits<c10::DeviceIndex>::max(),
                "atgq_codeword_table: device ", device, " is not one of the ", count, " visible devices");
    const at::Tensor out = at::empty({1021}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
    const at::cuda::CUDAGuard guard(out.device());
    atgq_codeword_book<<<4, 256, 0, enc_stream(out)>>>(reinterpret_cast<uint16_t*>(out.data_ptr()));
    enc_launched("atgq_codeword_table");
    return out;
}
