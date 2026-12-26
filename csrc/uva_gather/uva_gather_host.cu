// SPDX-License-Identifier: MIT

#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/empty.h>
#include <c10/cuda/CUDAGuard.h>
#include <cstring>

#include "uva_gather/uva_gather_kernels.cuh"
#include "uva_gather/uva_gather_plan.h"

static void uva_check(cudaError_t err, const char* op)
{
    if (err != cudaSuccess) {
        // A failed pageable pointer query must not poison the next launch.
        (void)cudaGetLastError();
        TORCH_CHECK(false, "UVA ", op, " failed: ", cudaGetErrorString(err));
    }
}

bool uva_is_hip() { return PQX_HIP; }

static c10::DeviceIndex uva_device(int device)
{
    int count = 0;
    uva_check(cudaGetDeviceCount(&count), "device count");
    TORCH_CHECK(device >= 0 && device < count && device <= INT8_MAX, "Invalid UVA device index ", device);
    return static_cast<c10::DeviceIndex>(device);
}

UvaDeviceCaps uva_device_capabilities(int device)
{
    cudaDeviceProp prop{};
    uva_check(cudaGetDeviceProperties(&prop, uva_device(device)), "device properties");
    // Some drivers report integrated=0 on unified memory systems.
#if PQX_HIP
    const std::string arch(prop.gcnArchName);
    const bool uma = arch.find("gfx1150") == 0 || arch.find("gfx1151") == 0;
#else
    const bool uma = prop.major == 12 && prop.minor == 1;
#endif
    return {prop.name, prop.integrated, prop.unifiedAddressing, prop.canMapHostMemory,
            prop.multiProcessorCount, prop.totalGlobalMem, uma || prop.integrated != 0};
}

static void uva_require_eager(int device)
{
    auto stream = at::cuda::getCurrentCUDAStream(device).stream();
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    uva_check(cudaStreamIsCapturing(stream, &status), "stream capture query");
    TORCH_CHECK(status == cudaStreamCaptureStatusNone, "Cannot bind or close a UVA plan during graph capture");
}

static void* uva_mapping(void* host)
{
    void* mapped = nullptr;
#if PQX_HIP
    hipPointerAttribute_t attr{};
    uva_check(hipPointerGetAttributes(&attr, host), "pinned host pointer query");
    TORCH_CHECK(attr.type == hipMemoryTypeHost, "UVA requires pinned host memory");
    uva_check(hipHostGetDevicePointer(&mapped, host, 0), "host mapping");
#else
    cudaPointerAttributes attr{};
    uva_check(cudaPointerGetAttributes(&attr, host), "pinned host pointer query");
    TORCH_CHECK(attr.type == cudaMemoryTypeHost, "UVA requires pinned host memory");
    uva_check(cudaHostGetDevicePointer(&mapped, host, 0), "host mapping");
#endif
    TORCH_CHECK(mapped, "Null UVA mapping");
    return mapped;
}

static uint64_t uva_extent(const at::Tensor& t, const char* name)
{
    TORCH_CHECK(t.layout() == at::kStrided && !t.is_nested() && t.is_contiguous() && !t.is_neg() && !t.is_conj()
                && t.has_storage() && t.storage_offset() >= 0, name, " must be a contiguous materialized tensor");
    uint64_t offset, bytes, end;
    TORCH_CHECK(uva_checked_mul_u64(t.storage_offset(), t.element_size(), offset)
                && uva_checked_mul_u64(t.numel(), t.element_size(), bytes)
                && uva_checked_add_u64(offset, bytes, end) && end <= t.storage().nbytes() && end <= INT64_MAX,
                name, " exceeds its storage");
    TORCH_CHECK(!bytes || (t.data_ptr() && uintptr_t(t.data_ptr()) % t.element_size() == 0
                           && bytes - 1 <= UINTPTR_MAX - uintptr_t(t.data_ptr())),
                name, " has an invalid address range or alignment");
    return bytes;
}

struct UvaPlane {
    at::Tensor source, view;
    void* data = nullptr;
    const void* base = nullptr;
    void* mapped = nullptr;
    uint64_t size = 0;

    uint64_t bind(const at::Tensor& t, const char* name)
    {
        TORCH_CHECK(t.device().is_cpu(), name, " must be a CPU tensor");
        const uint64_t bytes = uva_extent(t, name);
        uint64_t expected;
        TORCH_CHECK(uva_checked_table_bytes(t.size(0), t.dim() == 1 ? 1 : t.size(1), t.element_size(), expected)
                    && expected == bytes, name, " has an invalid byte extent");
        source = t;
        view = t.detach();  // Retain the original storage even if the caller rebinds the source.
        data = t.data_ptr();
        base = t.storage().data_ptr().get();
        size = t.storage().nbytes();
        mapped = uva_mapping(data);
        const uintptr_t last = uintptr_t(uva_mapping(static_cast<uint8_t*>(data) + (bytes - 1)));
        TORCH_CHECK(last >= uintptr_t(mapped) && last - uintptr_t(mapped) == bytes - 1
                    && uintptr_t(mapped) % t.element_size() == 0, name, " has no linear UVA mapping");
        return bytes;
    }

    void check() const
    {
        TORCH_CHECK(source.has_storage() && source.device().is_cpu() && source.is_contiguous()
                    && !source.is_neg() && !source.is_conj() && source.scalar_type() == view.scalar_type()
                    && source.sizes().equals(view.sizes())
                    && source.storage().unsafeGetStorageImpl() == view.storage().unsafeGetStorageImpl()
                    && source.storage().nbytes() == size && source.storage().data_ptr().get() == base
                    && source.data_ptr() == data, "UVA table storage or view changed after binding");
    }
};

struct UvaRowTablePlan::Owners { UvaPlane weight, scale; };

std::unique_ptr<UvaRowTablePlan> UvaRowTablePlan::bind(UvaTableCodec codec, const at::Tensor& w,
    const at::Tensor& s, int device, int64_t offset, bool run_canary)
{
    const c10::cuda::CUDAGuard guard(uva_device(device));
    uva_require_eager(device);
    TORCH_CHECK(uva_device_capabilities(device).eligible(),
                "UVA needs a discrete GPU with host-memory mapping (and unified addressing on CUDA). UMA is unsupported");
    TORCH_CHECK(w.defined() && w.dim() == 2 && w.size(0) > 0 && w.size(1) > 0,
                "UVA weight must have shape [V,D] with V,D > 0");
    const int64_t v = w.size(0), d = w.size(1);
    TORCH_CHECK(offset >= 0 && offset <= INT64_MAX - (v - 1), "Invalid UVA row_offset or shard range");
    const auto type = w.scalar_type();
    if (codec == kUvaCodecRaw16) {
        TORCH_CHECK(type == at::kBFloat16 || type == at::kHalf || type == at::kShort,
                    "UVA raw16 requires bfloat16, float16 or int16");
    } else {
        TORCH_CHECK(type == at::kByte || type == at::kFloat8_e4m3fn, "UVA FP8 requires uint8 or float8_e4m3fn");
        TORCH_CHECK(s.defined(), "UVA FP8 requires scales");
        if (codec == kUvaCodecFp8E8M0) {
            TORCH_CHECK(d % 32 == 0 && s.scalar_type() == at::kByte && s.dim() == 2
                        && s.size(0) == v && s.size(1) == d / 32, "UVA E8M0 requires uint8 [V,D/32] and D % 32 == 0");
        } else {
            TORCH_CHECK(codec == kUvaCodecFp8RowScale && s.scalar_type() == at::kFloat
                        && s.dim() == 1 && s.size(0) == v, "UVA row scales must be float32 [V]");
        }
    }
    std::unique_ptr<UvaRowTablePlan> plan(new UvaRowTablePlan);
    plan->codec_ = codec;
    plan->device_ = device;
    plan->offset_ = offset;
    plan->rows_ = v;
    plan->dim_ = d;
    plan->dtype_ = codec == kUvaCodecRaw16 ? type : at::kBFloat16;
    auto owners = std::make_unique<Owners>();
    plan->weight_bytes_ = owners->weight.bind(w, "weight");
    if (codec != kUvaCodecRaw16) plan->scale_bytes_ = owners->scale.bind(s, "scale");
    plan->owners_ = std::move(owners);
    if (run_canary) plan->canary();
    return plan;
}

void UvaRowTablePlan::canary() const
{
    const auto& w = owners_->weight;
    const auto& s = owners_->scale;
    auto rows = uva_canary_row_indices(rows_, weight_bytes_ / rows_);
    if (scale_bytes_) {
        for (auto r : uva_canary_row_indices(rows_, scale_bytes_ / rows_))
            if (std::find(rows.begin(), rows.end(), r) == rows.end()) rows.push_back(r);
    }
    const int64_t n = rows.size();
    auto ids = at::empty({n}, at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    for (int64_t i = 0; i < n; ++i) ids.data_ptr<int64_t>()[i] = rows[i] + offset_;
    auto out = at::empty({n, dim_}, at::TensorOptions().device(at::kCUDA, device_).dtype(dtype_));
    gather_into(ids.to(out.device()), out, kUvaOobZeroMask, std::nullopt);
    const auto result = out.cpu();
    const auto* values = static_cast<const uint8_t*>(w.data);
    for (int64_t i = 0; i < n; ++i) {
        const int64_t row = rows[i];
        const auto* got = static_cast<const uint8_t*>(result.data_ptr()) + 2 * i * dim_;
        if (codec_ == kUvaCodecRaw16) {
            TORCH_CHECK(std::memcmp(got, values + 2 * row * dim_, 2 * dim_) == 0,
                        "UVA raw canary mismatch at row ", row);
        } else {
            for (int64_t j = 0; j < dim_; ++j) {
                const int64_t k = row * dim_ + j;
                const uint16_t expected = codec_ == kUvaCodecFp8E8M0
                    ? uva_dequant_e4m3_e8m0_bf16(values[k], static_cast<const uint8_t*>(s.data)[k >> 5])
                    : uva_dequant_e4m3_rowscale_bf16(values[k], static_cast<const float*>(s.data)[row]);
                TORCH_CHECK(std::memcmp(got + 2 * j, &expected, 2) == 0,
                            "UVA FP8 canary mismatch at row ", row, ", column ", j);
            }
        }
    }
}

void UvaRowTablePlan::close(bool sync_device)
{
    if (!owners_) return;
    const c10::cuda::CUDAGuard guard(static_cast<c10::DeviceIndex>(device_));
    uva_require_eager(device_);
    const bool fence_failed = closed_;
    closed_ = true;
    if (sync_device || fence_failed) uva_check(cudaDeviceSynchronize(), "reader fence");
    owners_.reset();
}

UvaRowTablePlan::~UvaRowTablePlan()
{
    try {
        close(true);
    } catch (...) {
        // No caller remains to retry the fence. Never unmap a possible in-flight read.
        (void)owners_.release();
    }
}

static void uva_disjoint(const at::Tensor& a, const at::Tensor& b)
{
    if (!a.numel() || !b.numel()) return;
    const uintptr_t x = uintptr_t(a.data_ptr()), y = uintptr_t(b.data_ptr());
    TORCH_CHECK(x <= y ? y - x >= a.nbytes() : x - y >= b.nbytes(), "UVA gather buffers overlap");
}

void UvaRowTablePlan::gather_into(const at::Tensor& ids, at::Tensor out, int policy,
                                  const std::optional<at::Tensor>& count) const
{
    TORCH_CHECK(!closed_, "UVA plan is closed");
    owners_->weight.check();
    if (scale_bytes_) owners_->scale.check();
    TORCH_CHECK(policy == kUvaOobZeroMask || policy == kUvaOobSentinelMinus1, "Invalid UVA OOB policy");
    TORCH_CHECK(ids.is_cuda() && ids.get_device() == device_ && (ids.scalar_type() == at::kInt
                || ids.scalar_type() == at::kLong), "UVA row_ids must be int32 or int64 on the bound device");
    TORCH_CHECK(out.device() == ids.device() && out.scalar_type() == dtype_ && out.dim() == ids.dim() + 1
                && out.size(-1) == dim_ && out.sizes().slice(0, ids.dim()).equals(ids.sizes()),
                "UVA out must have the plan dtype and shape [*row_ids.shape, D] on the bound device");
    uva_extent(ids, "row_ids");
    uva_extent(out, "out");
    uva_disjoint(ids, out);
    uint32_t* counter = nullptr;
    if (count) {
        TORCH_CHECK(count->device() == ids.device() && count->scalar_type() == at::kInt && count->numel() == 1,
                    "UVA oob_count must be one int32 on the bound device");
        uva_extent(*count, "oob_count");
        uva_disjoint(out, *count);
        uva_disjoint(ids, *count);
        counter = static_cast<uint32_t*>(count->data_ptr());
    }
    const int64_t n = ids.numel();
    if (!n) return;
    TORCH_CHECK(n <= INT32_MAX, "UVA row count exceeds the grid limit");
    const c10::cuda::CUDAGuard guard(ids.device());
    const auto stream = at::cuda::getCurrentCUDAStream(device_).stream();
    const UvaRaw16Params p{owners_->weight.mapped, ids.data_ptr(), out.data_ptr(), counter,
                           rows_, dim_, offset_, n, ids.scalar_type() == at::kLong, policy};
    const bool raw = codec_ == kUvaCodecRaw16;
    const bool vec = dim_ % 8 == 0 && !((uintptr_t(p.weight) | uintptr_t(p.out)) & 15u);
    const int lanes = raw ? (vec ? 8 : 1) : 16;
    const int64_t chunks = 1 + (dim_ - 1) / lanes;
    const unsigned threads = uva_imin64(chunks, 128);
    const dim3 grid(n, uva_imin64(65535, 1 + (chunks - 1) / threads));
    if (raw) {
        if (vec) {
            uva_gather_raw16_vec8<<<grid, threads, 0, stream>>>(p);
        } else {
            uva_gather_raw16_scalar<<<grid, threads, 0, stream>>>(p);
        }
    } else if (codec_ == kUvaCodecFp8E8M0) {
        const UvaFp8E8M0Params fp{p, static_cast<const uint8_t*>(owners_->scale.mapped)};
        if (dim_ == 256) {
            uva_gather_fp8_e8m0_subwarp16<<<dim3((n + 7) / 8), 128, 0, stream>>>(fp);
        } else {
            uva_gather_fp8_e8m0_vec16<<<grid, threads, 0, stream>>>(fp);
        }
    } else {
        const UvaFp8RowScaleParams fp{p, static_cast<const float*>(owners_->scale.mapped)};
        uva_gather_fp8_rowscale_vec16<<<grid, threads, 0, stream>>>(fp);
    }
    uva_check(cudaPeekAtLastError(), "kernel launch");
}
