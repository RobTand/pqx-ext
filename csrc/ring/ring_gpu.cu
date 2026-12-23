// SPDX-License-Identifier: MIT
// Copyright (c) 2026 PrismaQuant Contributors
//
// Clean-room CUDA / HIP GPU dequantization kernel for pqx_ext._ring:
// decodes circular K-bit trellis ring embeddings (1 <= K <= 8, 16 <= dim <= 256) with optional
// shared-memory Walsh-Hadamard transform and per-head auxiliary scale/bias.

#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/Exceptions.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include <cstdint>

#include "pqx_compat.cuh"
#include "ring/ring_plan.h"

int ring_is_hip() { return PQX_HIP; }

// Parameter types use int16_t / int32_t / uint16_t (plain integral pointers rather than __half*) so
// the Itanium ABI mangled symbol (_Z23pqx_ring_dequant_kernelPKsPKiPKtPviiibb) is identical across
// CUDA and ROCm toolchains.
__global__ void __launch_bounds__(256) pqx_ring_dequant_kernel(
    const int16_t* packed,
    const int32_t* heads,
    const uint16_t* aux,
    void* out,
    int K,
    int dim,
    int num_heads,
    bool out_fp32,
    bool rotate)
{
    alignas(16) __shared__ uint16_t sw[136];
    alignas(16) __shared__ float sh_wht[256];

    const int tid = static_cast<int>(threadIdx.x);
    const int64_t r = static_cast<int64_t>(blockIdx.x);
    const int words = 1 + ((dim * K) >> 4);
    const int16_t* row_packed = packed + r * words;

    for (int t = tid; t < words; t += dim)
    {
        sw[t] = static_cast<uint16_t>(row_packed[t]);
    }
    __syncthreads();

    const float scale = __half2float(__ushort_as_half(sw[0]));

    uint32_t state = 0u;
    int q = 0;
    int rem = 0;
    #pragma unroll
    for (int m = 0; m < 16; ++m)
    {
        int pos = tid - q;
        if (pos < 0)
            pos += dim;
        const int bit_idx = pos * K + rem;
        const uint32_t bit = (static_cast<uint32_t>(sw[1 + (bit_idx >> 4)]) >> (bit_idx & 15)) & 1u;
        state |= (bit << m);
        if (++rem == K)
        {
            rem = 0;
            ++q;
        }
    }

    const uint32_t h = state * 0x83DCD12Du;
    const uint32_t z = pqx_bytesum_add(h, 0u);
    const float cb_scale = __half2float(__ushort_as_half(static_cast<unsigned short>(0x1EEEu)));
    const float cb_bias = __half2float(__ushort_as_half(static_cast<unsigned short>(0xC931u)));
    float val = __half2float(__float2half_rn((1024.0f + static_cast<float>(z)) * cb_scale + cb_bias)) * scale;

    float a = 0.0f;
    if (aux != nullptr)
    {
        int hd = heads != nullptr
            ? static_cast<int>(heads[r])
            : static_cast<int>(blockIdx.x % static_cast<unsigned int>(num_heads));
        if (hd < 0)
            hd = 0;
        if (hd >= num_heads)
            hd = num_heads - 1;
        a = __half2float(__ushort_as_half(aux[static_cast<int64_t>(hd) * dim + tid]));
    }

    if (rotate)
    {
        sh_wht[tid] = val;
        __syncthreads();
        for (int stride = 1; stride < dim; stride <<= 1)
        {
            const float mine = sh_wht[tid];
            const float other = sh_wht[tid ^ stride];
            __syncthreads();
            sh_wht[tid] = (tid & stride) ? (other - mine) : (mine + other);
            __syncthreads();
        }
        val = sh_wht[tid] * (1.0f / sqrtf(static_cast<float>(dim)));
        if (aux != nullptr)
            val *= a;
    }
    else
    {
        if (aux != nullptr)
            val += a;
    }

    const int64_t out_idx = r * dim + tid;
    if (out_fp32)
        static_cast<float*>(out)[out_idx] = val;
    else
        static_cast<uint16_t*>(out)[out_idx] = static_cast<uint16_t>(__half_as_ushort(__float2half_rn(val)));
}

void ngram_dequant(
    const at::Tensor& packed,
    int64_t K,
    const c10::optional<at::Tensor>& heads,
    const c10::optional<at::Tensor>& aux,
    at::Tensor out,
    bool rotate)
{
    TORCH_CHECK(packed.is_cuda() && packed.is_contiguous() && packed.scalar_type() == at::kShort && packed.dim() == 2,
                "ngram_dequant: packed must be a contiguous 2D int16 CUDA/HIP tensor");
    TORCH_CHECK(out.is_cuda() && out.device() == packed.device() && out.is_contiguous() && out.dim() == 2
                && (out.scalar_type() == at::kHalf || out.scalar_type() == at::kFloat),
                "ngram_dequant: out must be a contiguous 2D float16/float32 tensor on packed's device");

    const int64_t U = packed.size(0);
    const int64_t words = packed.size(1);
    const int64_t dim = out.size(1);

    TORCH_CHECK(K >= 1 && K <= 8, "ngram_dequant: K must be in [1, 8]");
    TORCH_CHECK(dim >= 16 && dim <= 256 && (dim % 16 == 0),
                "ngram_dequant: dim must be a multiple of 16 in [16, 256]");
    TORCH_CHECK(out.size(0) >= U, "ngram_dequant: out.size(0) must be >= packed.size(0)");
    TORCH_CHECK(words == 1 + (dim * K) / 16,
                "ngram_dequant: packed.size(1) must equal 1 + (dim * K) / 16");
    TORCH_CHECK(!rotate || (dim & (dim - 1)) == 0,
                "ngram_dequant: dim must be a power of 2 when rotate=True");

    const bool has_heads = heads.has_value() && heads->defined();
    const bool has_aux = aux.has_value() && aux->defined();

    const int32_t* heads_ptr = nullptr;
    const uint16_t* aux_ptr = nullptr;
    int num_heads = 0;

    if (has_heads)
    {
        TORCH_CHECK(has_aux, "ngram_dequant: aux is required when heads is provided");
        TORCH_CHECK(heads->is_cuda() && heads->device() == packed.device() && heads->is_contiguous()
                    && heads->scalar_type() == at::kInt,
                    "ngram_dequant: heads must be a contiguous int32 tensor on packed's device");
        TORCH_CHECK(heads->numel() >= U, "ngram_dequant: heads.numel() must be >= U");
        heads_ptr = heads->data_ptr<int32_t>();
    }

    if (has_aux)
    {
        TORCH_CHECK(aux->is_cuda() && aux->device() == packed.device() && aux->is_contiguous()
                    && aux->scalar_type() == at::kHalf && aux->dim() == 2 && aux->size(1) == dim,
                    "ngram_dequant: aux must be a contiguous 2D float16 (num_heads, dim) tensor on packed's device");
        TORCH_CHECK(U == 0 || aux->size(0) > 0, "ngram_dequant: aux.size(0) must be > 0 when U > 0");
        TORCH_CHECK(aux->size(0) <= 2147483647LL, "ngram_dequant: aux.size(0) exceeds int32");
        num_heads = static_cast<int>(aux->size(0));
        aux_ptr = reinterpret_cast<const uint16_t*>(aux->data_ptr());
    }

    if (U == 0)
        return;

    TORCH_CHECK(U <= 2147483647LL, "ngram_dequant: U exceeds 32-bit grid dimension");

    const c10::cuda::CUDAGuard guard(packed.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(packed.device().index()).stream();
    const bool out_fp32 = out.scalar_type() == at::kFloat;

    pqx_ring_dequant_kernel<<<dim3(static_cast<unsigned int>(U)), dim3(static_cast<unsigned int>(dim)), 0, stream>>>(
        packed.data_ptr<int16_t>(),
        heads_ptr,
        aux_ptr,
        out.data_ptr(),
        static_cast<int>(K),
        static_cast<int>(dim),
        num_heads,
        out_fp32,
        rotate);

    const cudaError_t err = cudaPeekAtLastError();
    TORCH_CHECK(err == cudaSuccess, "ngram_dequant: launch failed: ", cudaGetErrorString(err));
}
