// SPDX-License-Identifier: MIT
// Host side of pqx_ext._urtq_encode (M3 optimized): checks and launches of the canonical persistent-grid trellis
// search, the packer and the book. Every call runs on the current stream of its device and allocates no workspace.
// With a status tensor a call never synchronizes: the kernels OR violation bits into it and the caller reads it once
// per batch. Without one the call uses a 4 B device word, waits for it and raises on a nonzero value (ABI Amendment B).

#include <atomic>
#include <cstdio>
#include <limits>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <ATen/ops/empty.h>
#include <ATen/ops/zeros.h>
#include "urtq_encode/urtq_encode_plan.h"
#include "urtq_encode/urtq_viterbi.cuh"
#include "urtq_encode/mxfp4_search.cuh"
#include "urtq/urtq_target.h"

int urtq_encode_is_hip() { return PQX_HIP; }

constexpr int64_t kUrtqEncGrid = int64_t(1) << 20;       // blocks per launch for urtq_pack_words (HIP: grid*threads < 2^32)
constexpr int64_t kUrtqEncPersistMax = 256;              // max resident persistent blocks (<= 257 MiB workspace cap)

static cudaStream_t enc_stream(const at::Tensor& t) { return at::cuda::getCurrentCUDAStream(t.device().index()).stream(); }

// Refuses a device that this build has no native encoder code for, before the first launch (CUDA wheels hold sm_120 and sm_121a)
static void enc_require_target(c10::Device dev, const char* who)
{
    static std::atomic<bool> native[64];
    const int i = dev.index();
    if (i < 64 && native[i].load(std::memory_order_acquire)) return;
    TORCH_CHECK(!urtq_native_target(i, reinterpret_cast<const void*>(&urtq_pack_words)).empty(), who, ": this build has no native URTQ "
                "encoder code for cuda:", i, " (compiled CUDA targets: ", kUrtqCompiledCubins, "); the serving module pqx_ext._urtq is separate");
    if (i < 64) native[i].store(true, std::memory_order_release);
}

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

// Configure dynamic SMEM (once per device & kernel) and return the cached persistent block cap <= kUrtqEncPersistMax.
// q is the k4 of a URTQ1 kernel, or 33 + k4 of an MXL1 kernel.
static int64_t enc_persist_grid_cap(int dev_idx, int64_t q, const void* fn, size_t dyn_smem, const char* who, int threads = kUrtqVitThreads)
{
    static std::atomic<int> cache[64][33 + 16];
    if (dev_idx >= 0 && dev_idx < 64)
    {
        const int cached = cache[dev_idx][q].load(std::memory_order_acquire);
        if (cached > 0) return cached;
    }
#if !PQX_HIP
    if (dyn_smem > 0)
    {
        const cudaError_t e = cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                   static_cast<int>(dyn_smem));
        TORCH_CHECK(e == cudaSuccess, who, ": cudaFuncSetAttribute(MaxDynamicSharedMemorySize=", dyn_smem,
                    ") failed: ", cudaGetErrorString(e));
    }
#endif
    int sm_count = 0;
    const cudaError_t e_sm = cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev_idx);
    TORCH_CHECK(e_sm == cudaSuccess && sm_count > 0, who, ": multiProcessorCount query failed on device ", dev_idx);
    int active_per_mp = 1;
    const cudaError_t e_occ = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_per_mp, fn, threads, dyn_smem);
    if (e_occ != cudaSuccess || active_per_mp < 1)
    {
        if (e_occ != cudaSuccess) (void) cudaGetLastError();
        TORCH_CHECK(urtq_old_k4(q), who, ": need a ", threads, "-thread block with ", dyn_smem, " B dynamic shared memory");
        active_per_mp = 1;
    }
    int64_t cap = static_cast<int64_t>(sm_count) * static_cast<int64_t>(active_per_mp);
    if (cap < 1) cap = 1;
    if (cap > kUrtqEncPersistMax) cap = kUrtqEncPersistMax;
    if (dev_idx >= 0 && dev_idx < 64) cache[dev_idx][q].store(static_cast<int>(cap), std::memory_order_release);
    return cap;
}

int64_t mxfp4_workspace_bytes(int64_t tiles, int64_t q)
{
    TORCH_CHECK(mx4::rate(q) && tiles > 0 && tiles <= INT32_MAX, "invalid MXL1 rate or tile count");
    return (tiles < 64 ? tiles : 64) * 256 * (65536 >> (q/4));
}

std::tuple<at::Tensor, at::Tensor> mxfp4_search(const at::Tensor& x, const at::Tensor& gain, const at::Tensor& exponents,
    const at::Tensor& plane, int64_t q, const at::Tensor& work, const c10::optional<at::Tensor>& status)
{
    const char* who = "mxfp4_search";
    TORCH_CHECK(x.is_cuda() && x.dim() == 2, "MXL1 expects device F32 [T,256]");
    const auto dev = x.device();
    const int64_t tiles = x.size(0), bytes = mxfp4_workspace_bytes(tiles, q);
    enc_check(plane, who, "plane", at::kShort, {-1}, dev, 4);
    TORCH_CHECK(plane.numel() >= mx4::header_words, "truncated MXL1 header");
    enc_check(x, who, "x", at::kFloat, {tiles, 256}, dev, 16);
    enc_check(gain, who, "gain", at::kFloat, {tiles, 256}, dev, 16);
    enc_check(exponents, who, "exponents", at::kByte, {tiles, 16}, dev, 16);
    enc_check(work, who, "work", at::kByte, {-1}, dev, 256);
    TORCH_CHECK(work.numel() >= bytes, "MXL1 needs ", bytes, " workspace bytes");
    const at::cuda::CUDAGuard guard(dev);
    void (*search)(MxSearch) = nullptr;
    MX_K4_SWITCH(q, search = mx_search<K4>)
    TORCH_CHECK(urtq_native_target(dev.index(), reinterpret_cast<const void*>(search)) == "sm_121a", "MXL1 requires native sm_121a");
    const auto word = enc_status(status, who, dev);
    const PqxEpiSpan w[] = {enc_span(&work, bytes, 256, "work"), enc_span(&word, 4, 4, "status")};
    const PqxEpiSpan r[] = {enc_span(&x, bytes_of(x), 16, "x"), enc_span(&gain, bytes_of(gain), 16, "gain"),
                            enc_span(&exponents, bytes_of(exponents), 16, "exponents"),
                            enc_span(&plane, bytes_of(plane), 4, "plane")};
    const auto* why = pqx_epi_check_spans(w, 2, r, 4);
    TORCH_CHECK(!why, who, ": ", why);
    const auto packed = at::empty({tiles, 4*q}, x.options().dtype(at::kShort));
    const auto values = at::empty({tiles, 256}, x.options());
    const size_t smem = (mx_even(q) + mx_odd(q)) * sizeof(float);
    const auto cap = enc_persist_grid_cap(dev.index(), 33 + q, reinterpret_cast<const void*>(search), smem, who, kMxOwners);
    MxSearch p{x.data_ptr<float>(), gain.data_ptr<float>(), exponents.data_ptr<uint8_t>(),
               static_cast<uint32_t*>(packed.data_ptr()), values.data_ptr<float>(), static_cast<uint32_t*>(work.data_ptr()),
               static_cast<uint32_t*>(word.data_ptr()), static_cast<const uint16_t*>(plane.data_ptr()), plane.numel(), int(tiles)};
    // A block keeps the winners of one pass, 1 MiB, or of two if it has more tiles. Each tile brings 2 MiB or more.
    const auto blocks = tiles < 64 ? tiles : 64, grid = blocks < cap ? blocks : cap;
    static_assert(256 * kMxPage * sizeof(uint32_t) == 1 << 20);
    search<<<grid, kMxOwners, smem, enc_stream(x)>>>(p);
    enc_launched(who);
    enc_verdict(status, word, who);
    return {packed, values};
}

int64_t urtq_trellis_search_workspace_bytes_k4(int64_t tiles, int64_t k4)
{
    TORCH_CHECK(urtq_valid_k4(k4), "urtq_trellis_search_workspace_bytes_k4: invalid k4");
    TORCH_CHECK(tiles >= 0 && tiles <= (int64_t(1) << 31) - 1, "urtq_trellis_search_workspace_bytes: tiles must be in [0, 2^31)");
    const int64_t blocks = tiles < kUrtqEncPersistMax ? tiles : kUrtqEncPersistMax;
    return blocks * (urtq_old_k4(k4) ? urtq_vit_block_bytes(k4 / 2) : urtq_quarter_bytes(k4));
}

static int64_t enc_k4(int64_t k2)
{
    TORCH_CHECK(urtq_valid_k2(k2), "k2 must be in 2..14 or 16");
    return 2 * k2;
}

int64_t urtq_trellis_search_workspace_bytes(int64_t tiles, int64_t k2)
{
    return urtq_trellis_search_workspace_bytes_k4(tiles, enc_k4(k2));
}

void urtq_trellis_search(const at::Tensor& x, const at::Tensor& gain, int64_t k2, const at::Tensor& codes_out,
                         const at::Tensor& values_out, const at::Tensor& work, const c10::optional<at::Tensor>& prev,
                         int64_t cut, bool affine, const c10::optional<at::Tensor>& status)
{
    urtq_trellis_search_k4(x, gain, codes_out, values_out, work, enc_k4(k2), prev, cut, affine, status);
}

void urtq_trellis_search_k4(const at::Tensor& x, const at::Tensor& gain, const at::Tensor& codes_out,
                            const at::Tensor& values_out, const at::Tensor& work, int64_t k4, const c10::optional<at::Tensor>& prev,
                            int64_t cut, bool affine, const c10::optional<at::Tensor>& status)
{
    const bool old = urtq_old_k4(k4);
    const char* who = old ? "urtq_trellis_search" : "urtq_trellis_search_k4";
    TORCH_CHECK(urtq_valid_k4(k4), who, ": invalid k4");
    TORCH_CHECK(old || cut == 0, who, ": new rates require cut=0");
    TORCH_CHECK(cut == 0 || cut == 32 || cut == 64 || cut == 128 || cut == 256, who, ": cut must be 0, 32, 64, 128 or 256");
    TORCH_CHECK(x.defined() && x.is_cuda() && x.dim() == 2, who, ": x must be a device F32 [T, 256] tensor");
    const c10::Device dev = x.device();
    const int64_t T = x.size(0);
    const int64_t active = urtq_trellis_search_workspace_bytes_k4(T, k4);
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
    enc_require_target(dev, who);
    if (T == 0) return;
    const at::cuda::CUDAGuard guard(dev);
    const at::Tensor word = enc_status(status, who, dev);
    using VitKernel = void (*)(UrtqVitParams);
    const VitKernel kernels[17] = {nullptr, nullptr, urtq_viterbi_k2, urtq_viterbi_k3, urtq_viterbi_k4, urtq_viterbi_k5, urtq_viterbi_k6,
                                   urtq_viterbi_k7, urtq_viterbi_k8, urtq_viterbi_k9, urtq_viterbi_k10, urtq_viterbi_k11,
                                   urtq_viterbi_k12, urtq_viterbi_k13, urtq_viterbi_k14, nullptr, urtq_viterbi_k16};
    const size_t dyn_smems[17] = {0, 0, urtq_vit_dyn_smem_bytes<2>(), urtq_vit_dyn_smem_bytes<3>(),
                                  urtq_vit_dyn_smem_bytes<4>(), urtq_vit_dyn_smem_bytes<5>(), urtq_vit_dyn_smem_bytes<6>(),
                                  urtq_vit_dyn_smem_bytes<7>(), urtq_vit_dyn_smem_bytes<8>(), urtq_vit_dyn_smem_bytes<9>(),
                                  urtq_vit_dyn_smem_bytes<10>(), urtq_vit_dyn_smem_bytes<11>(), urtq_vit_dyn_smem_bytes<12>(),
                                  urtq_vit_dyn_smem_bytes<13>(), urtq_vit_dyn_smem_bytes<14>(), 0,
                                  urtq_vit_dyn_smem_bytes<16>()};
    const VitKernel vit = old ? kernels[k4 / 2] : k4 == 2 ? urtq_viterbi_k4_q2 : k4 == 3 ? urtq_viterbi_k4_q3 :
                          k4 == 5 ? urtq_viterbi_k4_q5 : urtq_viterbi_k4_q7;
    const size_t dyn_smem = old ? dyn_smems[k4 / 2] : urtq_quarter_dyn_smem_bytes(k4);
    const int64_t grid_cap = enc_persist_grid_cap(dev.index(), k4, reinterpret_cast<const void*>(vit), dyn_smem, who);
    const int64_t grid = T < grid_cap ? T : grid_cap;
    UrtqVitParams p{x.data_ptr<float>(), reinterpret_cast<const uint16_t*>(gain.data_ptr()),
                    prev.has_value() ? prev->data_ptr<int16_t>() : nullptr, codes_out.data_ptr<int16_t>(),
                    values_out.data_ptr<float>(), work.data_ptr<uint8_t>(), reinterpret_cast<uint32_t*>(word.data_ptr()),
                    0, T, static_cast<int>(cut), affine ? 1 : 0};
    const cudaStream_t st = enc_stream(x);
    vit<<<dim3(static_cast<unsigned>(grid)), kUrtqVitThreads, dyn_smem, st>>>(p);
    enc_launched(who);
    enc_verdict(status, word, who);
}

void urtq_pack(const at::Tensor& windows, int64_t k2, const at::Tensor& out, const c10::optional<at::Tensor>& status)
{
    urtq_pack_k4(windows, out, enc_k4(k2), status);
}

void urtq_pack_k4(const at::Tensor& windows, const at::Tensor& out, int64_t k4, const c10::optional<at::Tensor>& status)
{
    const bool old = urtq_old_k4(k4);
    const char* who = old ? "urtq_pack" : "urtq_pack_k4";
    TORCH_CHECK(urtq_valid_k4(k4), who, ": invalid k4");
    TORCH_CHECK(windows.defined() && windows.is_cuda() && windows.dim() == 2, who, ": windows must be a device I16 [T, 256] tensor");
    const c10::Device dev = windows.device();
    const int64_t T = windows.size(0);
    enc_check(windows, who, "windows", at::kShort, {T, 256}, dev, 16);
    enc_check(out, who, "out", at::kShort, {T, 4 * k4}, dev, 16);
    if (status.has_value()) enc_check(*status, who, "status", at::kInt, {1}, dev, 4);
    const PqxEpiSpan w[2] = {enc_span(&out, bytes_of(out), 16, "out"),
                             enc_span(status.has_value() ? &*status : nullptr, 4, 4, "status")};
    const PqxEpiSpan r[1] = {enc_span(&windows, bytes_of(windows), 16, "windows")};
    const char* why = pqx_epi_check_spans(w, 2, r, 1);
    TORCH_CHECK(why == nullptr, who, ": ", why);
    enc_require_target(dev, who);
    if (T == 0) return;
    const at::cuda::CUDAGuard guard(dev);
    const at::Tensor word = enc_status(status, who, dev);
    const auto kernel = old ? urtq_pack_words : urtq_pack_quarter;
    const int64_t words = T * 2 * k4, step = kUrtqEncGrid * 256;
    for (int64_t w0 = 0; w0 < words; w0 += step)
    {
        const int64_t n = words - w0 < step ? words - w0 : step;
        kernel<<<static_cast<unsigned>((n + 255) / 256), 256, 0, enc_stream(windows)>>>(
            reinterpret_cast<const uint16_t*>(windows.data_ptr()), reinterpret_cast<uint32_t*>(out.data_ptr()),
            reinterpret_cast<uint32_t*>(word.data_ptr()), w0, words, static_cast<int>(old ? k4 / 2 : k4));
        enc_launched(who);
    }
    enc_verdict(status, word, who);
}

at::Tensor urtq_codeword_table(int64_t device)
{
    int count = 0;
    const bool ok = cudaGetDeviceCount(&count) == cudaSuccess;
    if (!ok) (void) cudaGetLastError();
    TORCH_CHECK(ok && device >= 0 && device < count && device <= std::numeric_limits<c10::DeviceIndex>::max(),
                "urtq_codeword_table: device ", device, " is not one of the ", count, " visible devices");
    enc_require_target(c10::Device(at::kCUDA, static_cast<c10::DeviceIndex>(device)), "urtq_codeword_table");
    const at::Tensor out = at::empty({1021}, at::TensorOptions().dtype(at::kHalf).device(at::kCUDA, static_cast<c10::DeviceIndex>(device)));
    const at::cuda::CUDAGuard guard(out.device());
    urtq_codeword_book<<<4, 256, 0, enc_stream(out)>>>(reinterpret_cast<uint16_t*>(out.data_ptr()));
    enc_launched("urtq_codeword_table");
    return out;
}
