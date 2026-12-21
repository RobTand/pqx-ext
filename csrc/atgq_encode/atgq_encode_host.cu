// SPDX-License-Identifier: MIT
// Host side of pqx_ext._atgq_encode: checks and launches of the canonical trellis search, the packer and the book.
// Every call runs on the current stream of its device, allocates no workspace and never synchronizes.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/ops/empty.h>
#include "atgq_encode/atgq_encode_plan.h"
#include "atgq_encode/atgq_viterbi.cuh"
#include "atgq/atgq_guards.h"

int atgq_encode_is_hip() { return PQX_HIP; }

static cudaStream_t enc_stream(const at::Tensor& t) { return at::cuda::getCurrentCUDAStream(t.device().index()).stream(); }

static void enc_launched(const char* who)
{
    const cudaError_t e = cudaPeekAtLastError();
    TORCH_CHECK(e == cudaSuccess, who, ": launch failed: ", cudaGetErrorString(e));
}

static void enc_check(const at::Tensor& t, const char* name, at::ScalarType dt, int64_t rows, int64_t cols, c10::Device dev)
{
    TORCH_CHECK(t.defined() && t.device() == dev && t.scalar_type() == dt && t.dim() == 2 && t.size(0) == rows &&
                t.size(1) == cols && t.is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage(),
                "atgq encoder: ", name, " must be a contiguous ", dt, " [", rows, ", ", cols, "] tensor on ", dev);
    TORCH_CHECK(reinterpret_cast<uintptr_t>(t.data_ptr()) % 16 == 0, "atgq encoder: ", name, " must be 16 B aligned");
}

static bool disjoint(const at::Tensor& a, const at::Tensor& b)
{
    const auto lo = [] (const at::Tensor& t) { return reinterpret_cast<uintptr_t>(t.data_ptr()); };
    const auto hi = [&] (const at::Tensor& t) { return lo(t) + static_cast<uintptr_t>(t.numel() * t.element_size()); };
    return hi(a) <= lo(b) || hi(b) <= lo(a);
}

int64_t atgq_trellis_search_workspace_bytes(int64_t tiles, int64_t k2)
{
    TORCH_CHECK(atgq_valid_k2(k2), "atgq_trellis_search_workspace_bytes: k2 must be in 4..14 or 16");
    TORCH_CHECK(tiles >= 0 && tiles <= (int64_t(1) << 31) - 1, "atgq_trellis_search_workspace_bytes: tiles must be in [0, 2^31)");
    return tiles * 256 * kAtgqVitHistStep;
}

void atgq_trellis_search(const at::Tensor& x, const at::Tensor& gain, int64_t k2, const at::Tensor& codes_out,
                         const at::Tensor& values_out, const at::Tensor& work, const c10::optional<at::Tensor>& prev,
                         int64_t cut, bool affine)
{
    const char* who = "atgq_trellis_search";
    TORCH_CHECK(atgq_valid_k2(k2), who, ": k2 must be in 4..14 or 16 (2 to 8 bits; 7.5 is not a rate)");
    TORCH_CHECK(cut == 0 || cut == 32 || cut == 64 || cut == 128 || cut == 256, who, ": cut must be 0, 32, 64, 128 or 256");
    TORCH_CHECK(x.defined() && x.is_cuda() && x.dim() == 2, who, ": x must be a device F32 [T, 256] tensor");
    const c10::Device dev = x.device();
    const int64_t T = x.size(0);
    enc_check(x, "x", at::kFloat, T, 256, dev);
    enc_check(gain, "gain", at::kHalf, T, 256, dev);
    enc_check(codes_out, "codes_out", at::kShort, T, 256, dev);
    enc_check(values_out, "values_out", at::kFloat, T, 256, dev);
    TORCH_CHECK(work.defined() && work.device() == dev && work.scalar_type() == at::kByte && work.dim() == 1 && work.is_contiguous(),
                who, ": work must be a contiguous U8 vector on ", dev);
    TORCH_CHECK(work.numel() >= atgq_trellis_search_workspace_bytes(T, k2), who, ": work is smaller than the workspace");
    TORCH_CHECK((cut > 0) == prev.has_value(), who, ": prev is required with cut > 0 and refused without");
    if (prev.has_value()) enc_check(*prev, "prev", at::kShort, T, 256, dev);
    for (const at::Tensor* w : {&codes_out, &values_out})
    {
        TORCH_CHECK(disjoint(*w, x) && disjoint(*w, gain) && (T == 0 || disjoint(*w, work)), who, ": outputs overlap an input");
        TORCH_CHECK(!prev.has_value() || disjoint(*w, *prev), who, ": outputs overlap prev");
    }
    TORCH_CHECK(disjoint(codes_out, values_out), who, ": codes_out and values_out overlap");
    if (T == 0) return;
    TORCH_CHECK(T <= std::numeric_limits<int32_t>::max(), who, ": too many tiles for one launch");
    const at::cuda::CUDAGuard guard(dev);
    AtgqVitParams p{x.data_ptr<float>(), reinterpret_cast<const uint16_t*>(gain.data_ptr()),
                    prev.has_value() ? prev->data_ptr<int16_t>() : nullptr, codes_out.data_ptr<int16_t>(),
                    values_out.data_ptr<float>(), work.data_ptr<uint8_t>(), static_cast<int>(cut), affine ? 1 : 0};
    const dim3 grid(static_cast<unsigned>(T));
    const cudaStream_t st = enc_stream(x);
    using VitKernel = void (*)(AtgqVitParams);
    const VitKernel kernels[17] = {nullptr, nullptr, nullptr, nullptr, atgq_viterbi_k4, atgq_viterbi_k5, atgq_viterbi_k6,
                                   atgq_viterbi_k7, atgq_viterbi_k8, atgq_viterbi_k9, atgq_viterbi_k10, atgq_viterbi_k11,
                                   atgq_viterbi_k12, atgq_viterbi_k13, atgq_viterbi_k14, nullptr, atgq_viterbi_k16};
    const VitKernel vit = kernels[k2];
    vit<<<grid, kAtgqVitThreads, 0, st>>>(p);
    enc_launched(who);
}

void atgq_pack(const at::Tensor& windows, int64_t k2, const at::Tensor& out)
{
    const char* who = "atgq_pack";
    TORCH_CHECK(atgq_valid_k2(k2), who, ": k2 must be in 4..14 or 16");
    TORCH_CHECK(windows.defined() && windows.is_cuda() && windows.dim() == 2, who, ": windows must be a device I16 [T, 256] tensor");
    const int64_t T = windows.size(0);
    enc_check(windows, "windows", at::kShort, T, 256, windows.device());
    enc_check(out, "out", at::kShort, T, 8 * k2, windows.device());
    TORCH_CHECK(disjoint(windows, out) || T == 0, who, ": out overlaps windows");
    if (T == 0) return;
    const at::cuda::CUDAGuard guard(windows.device());
    const int64_t words = T * 4 * k2;
    TORCH_CHECK((words + 255) / 256 <= std::numeric_limits<int32_t>::max(), who, ": too many tiles for one launch");
    atgq_pack_words<<<static_cast<unsigned>((words + 255) / 256), 256, 0, enc_stream(windows)>>>(
        reinterpret_cast<const uint16_t*>(windows.data_ptr()), reinterpret_cast<uint32_t*>(out.data_ptr()), words, static_cast<int>(k2));
    enc_launched(who);
}

at::Tensor atgq_codeword_table(int64_t device)
{
    TORCH_CHECK(device >= 0 && device < 4096, "atgq_codeword_table: bad device index");
    const at::Tensor out = at::empty({1021}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
    const at::cuda::CUDAGuard guard(out.device());
    atgq_codeword_book<<<4, 256, 0, enc_stream(out)>>>(reinterpret_cast<uint16_t*>(out.data_ptr()));
    enc_launched("atgq_codeword_table");
    return out;
}
