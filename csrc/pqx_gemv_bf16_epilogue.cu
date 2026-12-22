// SPDX-License-Identifier: MIT
// Kernels and launchers of the stacked BF16 decode (contract, guards and device helpers in pqx_gemv_bf16_epilogue.cuh).
// 256 threads per block, 32-lane warps (CUDA warps, RDNA wave32; the entrypoints check warpSize on ROCm). No allocation,
// no grid barrier, no atomics, no host synchronization, by-value parameters only: every launch is graph-capture safe.
//   pqx_bf16_rescale_had128_kernel            one block per row: scale, a_had and sa_part
//   pqx_stacked_gemv_bf16_epilogue_kernel     ksplit == 1: GEMV over all of K, then the epilogue
//   pqx_stacked_gemv_bf16_splitk_kernel       ksplit > 1: GEMV over the k tiles of slice blockIdx.z -> fp32 partial sums
//   pqx_stacked_gemv_bf16_reduce_kernel       ksplit > 1: the partial sums in slice order, then the same epilogue
#include "pqx_gemv_bf16_epilogue.cuh"

static __device__ __forceinline__ float pqx_epi_shfl_xor(float v, int m)
{
#if PQX_HIP
    return __shfl_xor(v, m, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, m);
#endif
}

static __device__ __forceinline__ uint32_t pqx_epi_shfl_xor_u(uint32_t v, int m)
{
#if PQX_HIP
    return __shfl_xor(v, m, 32);
#else
    return __shfl_xor_sync(0xffffffffu, v, m);
#endif
}

// Sum over the warp, xor tree 16, 8, 4, 2, 1
static __device__ __forceinline__ float pqx_epi_warp_sum(float s)
{
    PQX_EPI_UNROLL
    for (int o = 16; o > 0; o >>= 1)
        s = pqx_bf16_fadd_hw(s, pqx_epi_shfl_xor(s, o));
    return s;
}

// Normalized 128-point Hadamard across the warp, columns 4 lane .. 4 lane + 3 in v: two local stages, five lane
// stages (the lower index takes a + b, the upper b - a), then one fp32 product by fp32(1 / sqrt(128))
static __device__ __forceinline__ void pqx_epi_had128(float (&v)[4], int lane)
{
    const float s0 = v[0] + v[1], d0 = v[0] - v[1], s1 = v[2] + v[3], d1 = v[2] - v[3];
    float h[4] = { s0 + s1, d0 + d1, s0 - s1, d0 - d1 };
    PQX_EPI_UNROLL
    for (int i = 1; i < 32; i <<= 1)
    {
        const bool upper = (lane & i) != 0;
        PQX_EPI_UNROLL
        for (int j = 0; j < 4; ++j)
        {
            const float o = pqx_epi_shfl_xor(h[j], i);
            h[j] = upper ? o - h[j] : h[j] + o;
        }
    }
    PQX_EPI_UNROLL
    for (int j = 0; j < 4; ++j)
        v[j] = pqx_bf16_fmul_hw(h[j], kPqxRScale);
}

// One block per row (grid-stride). The row is loaded from global memory once, into shared memory; the amax, the
// "auto" norms and the write pass read it there. Every thread reaches every __syncthreads(): the branches around
// them are uniform in the block.
__global__ void __launch_bounds__(kPqxEpiThreads, 1) pqx_bf16_rescale_had128_kernel(PqxRescaleHadParams p)
{
    extern __shared__ __align__(16) unsigned char pqx_epi_dyn[];
    uint16_t* s_x = reinterpret_cast<uint16_t*>(pqx_epi_dyn);
    __shared__ float s_red[kPqxEpiThreads];
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int64_t K = p.K, blocks = K >> 7;
    const bool autom = p.mode == kPqxEpiAuto;
    const float suh_max = autom ? p.suh_max[0] : 1.0f;
    PQX_EPI_NO_UNROLL
    for (int64_t row = blockIdx.x; row < p.M; row += gridDim.x)
    {
        const uint16_t* xr = p.x + row * K;
        __syncthreads();                                   // the previous row is done with s_x and s_red
        uint32_t amax = 0;                                 // the largest |x| as bf16 bits; a NaN is above Inf
        PQX_EPI_NO_UNROLL
        for (int64_t k = t; k < K; k += kPqxEpiThreads)
        {
            const uint16_t v = xr[k];
            s_x[k] = v;
            amax = pqx_bf16_umax(amax, v & 0x7FFFu);
        }
        PQX_EPI_UNROLL
        for (int o = 16; o > 0; o >>= 1)
            amax = pqx_bf16_umax(amax, pqx_epi_shfl_xor_u(amax, o));
        if (lane == 0)
            s_red[warp] = pqx_bf16_ffrom(amax);            // bits only: no fp32 operation touches them
        __syncthreads();
        uint32_t row_amax = 0;
        PQX_EPI_UNROLL
        for (int w = 0; w < kPqxEpiWarps; ++w)
            row_amax = pqx_bf16_umax(row_amax, pqx_bf16_fbits(s_red[w]));
        bool unit = false;
        float first = 1.0f, second = 1.0f;
        if (autom)
        {
            unit = pqx_bf16_auto_is_unit_scale(row_amax, suh_max);
            if (!unit)                                     // pqx_bf16_rescale_auto_kernel, in its order
            {
                const float peak = pqx_bf16_peak(row_amax);
                const int lane16 = t % kPqxBf16Lanes, group = t / kPqxBf16Lanes;
                float top = pqx_bf16_ffrom(0xFF800000u);
                PQX_EPI_NO_UNROLL
                for (int64_t b0 = 0; b0 < blocks; b0 += kPqxEpiThreads / kPqxBf16Lanes)
                {
                    const int64_t b = b0 + group;
                    __syncthreads();
                    s_red[t] = b < blocks ? pqx_bf16_lane_sum(s_x, p.suh_abs, b * 128 + lane16 * kPqxBf16LaneCols, peak,
                                                              suh_max, top)
                                          : 0.0f;
                    __syncthreads();
                    if (lane16 == 0 && b < blocks)
                        top = pqx_fmax_nan(top, pqx_bf16_block_bound(s_red + t));
                }
                __syncthreads();
                s_red[t] = top;
                __syncthreads();
                PQX_EPI_NO_UNROLL
                for (int s = kPqxEpiThreads / 2; s > 0; s >>= 1)
                {
                    if (t < s)
                        s_red[t] = pqx_fmax_nan(s_red[t], s_red[t + s]);
                    __syncthreads();
                }
                pqx_bf16_row_scale(peak, suh_max, s_red[0], first, second);
            }
            if (t == 0)
            {
                p.scale[2 * row] = first;
                p.scale[2 * row + 1] = second;
            }
        }
        PQX_EPI_NO_UNROLL
        for (int64_t b = warp; b < blocks; b += kPqxEpiWarps)
        {
            const int64_t col = b * 128 + lane * 4;
            float xf[4];
            PQX_EPI_UNROLL
            for (int i = 0; i < 4; ++i)
                xf[i] = pqx_f16_to_f32(pqx_epi_to_f16(s_x[col + i], p.mode, unit, first, second));
            PQX_EPI_UNROLL
            for (int j = 0; j < kPqxEpiMaxSuh; ++j)
            {
                if (j >= p.num_suh)
                    break;
                const uint2 sv = *reinterpret_cast<const uint2*>(p.suh[j] + col);
                // fp16 * fp16 is exact in fp32 and at least 2^-48: no flush changes it
                float v[4] = { pqx_bf16_fmul_hw(xf[0], pqx_f16_to_f32(static_cast<uint16_t>(sv.x & 0xFFFFu))),
                               pqx_bf16_fmul_hw(xf[1], pqx_f16_to_f32(static_cast<uint16_t>(sv.x >> 16))),
                               pqx_bf16_fmul_hw(xf[2], pqx_f16_to_f32(static_cast<uint16_t>(sv.y & 0xFFFFu))),
                               pqx_bf16_fmul_hw(xf[3], pqx_f16_to_f32(static_cast<uint16_t>(sv.y >> 16))) };
                pqx_epi_had128(v, lane);
                const int64_t r = j * p.M + row;
                *reinterpret_cast<float4*>(p.a_had + r * K + col) = make_float4(v[0], v[1], v[2], v[3]);
                const float s = pqx_epi_warp_sum(pqx_bf16_fadd_hw(pqx_bf16_fadd_hw(pqx_bf16_fadd_hw(v[0], v[1]), v[2]), v[3]));
                if (lane == 0)
                    p.sa_part[r * blocks + b] = s;
            }
        }
    }
}

// The GEMV of one block over the k tiles [kt_beg, kt_end): block (g, z) owns 128-column group g of the stacked output
// (one leaf, exactly one H_128 vector) and rows z * ROWS .. z * ROWS + ROWS - 1. Warp w owns tile column gl * 8 + w; the
// four lanes of a column reduce by shuffles, and the 128 sums of each row go to s_y. Rows past M repeat row M - 1.
template <int ROWS>
static __device__ __forceinline__ void pqx_epi_block_gemv(const PqxStackedGemvDesc& d, const PqxStackedLeaf& L, int gl,
                                                          int row0, int kt_beg, int kt_end, float (&s_y)[ROWS][128])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float* a[ROWS];
    PQX_EPI_UNROLL
    for (int q = 0; q < ROWS; ++q)
    {
        const int row = row0 + q < d.M ? row0 + q : d.M - 1;
        a[q] = d.a_had + (static_cast<int64_t>(L.a_had_idx) * d.M + row) * d.K + 2 * (lane & 3);
    }
    float acc[2 * ROWS];
    PQX_EPI_UNROLL
    for (int i = 0; i < 2 * ROWS; ++i)
        acc[i] = 0.0f;
    const uint32_t meta = pqx_ring_lane_meta(L.k2, lane);
    const int tn = gl * 8 + warp, tiles_n = L.n_pad >> 4;
    switch (L.k2)
    {
        case 3: pqx_epi_gemv_range<3, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 4: pqx_epi_gemv_range<4, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 5: pqx_epi_gemv_range<5, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 6: pqx_epi_gemv_range<6, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 7: pqx_epi_gemv_range<7, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 8: pqx_epi_gemv_range<8, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 9: pqx_epi_gemv_range<9, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 10: pqx_epi_gemv_range<10, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        case 11: pqx_epi_gemv_range<11, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
        default: pqx_epi_gemv_range<12, ROWS>(L.trellis, tn, tiles_n, kt_beg, kt_end, meta, a, acc); break;
    }
    PQX_EPI_UNROLL
    for (int i = 0; i < 2 * ROWS; ++i)
    {
        acc[i] = pqx_bf16_fadd_hw(acc[i], pqx_epi_shfl_xor(acc[i], 1));
        acc[i] = pqx_bf16_fadd_hw(acc[i], pqx_epi_shfl_xor(acc[i], 2));
    }
    if ((lane & 3) == 0)
    {
        const int c = warp * 16 + (lane >> 2);
        PQX_EPI_UNROLL
        for (int q = 0; q < ROWS; ++q)
        {
            s_y[q][c] = acc[2 * q];
            s_y[q][c + 8] = acc[2 * q + 1];
        }
    }
}

// The epilogue of one block, shared by the direct and the reduce kernel: warp q < ROWS takes row row0 + q (< M) from the
// 128 sums in s_y: the sa sum, K_INV * acc + K_RESID * sa, had128, the svh product, the unscale, the bias, and the
// columns below the width of the leaf.
template <int ROWS>
static __device__ __forceinline__ void pqx_epi_finish(const PqxStackedGemvDesc& d, const PqxStackedLeaf& L, int gl, int row0,
                                                      const float (&s_y)[ROWS][128])
{
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp >= ROWS || row0 + warp >= d.M)
        return;
    const int row = row0 + warp, nb = d.K >> 7;
    const float* sp = d.sa_part + (static_cast<int64_t>(L.a_had_idx) * d.M + row) * nb;
    float sa = 0.0f;
    PQX_EPI_NO_UNROLL
    for (int b = lane; b < nb; b += 32)
        sa = pqx_bf16_fadd_hw(sa, sp[b]);
    sa = pqx_epi_warp_sum(sa);
    const float rb = pqx_bf16_fmul_hw(kPqxKResid, sa);
    float v[4];
    PQX_EPI_UNROLL
    for (int i = 0; i < 4; ++i)
        v[i] = PQX_EPI_FMA(kPqxKInv, s_y[warp][4 * lane + i], rb);
    pqx_epi_had128(v, lane);
    const int col = gl * 128 + 4 * lane;
    const uint2 sv = *reinterpret_cast<const uint2*>(L.svh + col);
    const uint16_t svb[4] = { static_cast<uint16_t>(sv.x & 0xFFFFu), static_cast<uint16_t>(sv.x >> 16),
                              static_cast<uint16_t>(sv.y & 0xFFFFu), static_cast<uint16_t>(sv.y >> 16) };
    const bool scaled = d.scale != nullptr, biased = L.bias != nullptr;
    const float first = scaled ? d.scale[2 * row] : 1.0f, second = scaled ? d.scale[2 * row + 1] : 1.0f;
    uint16_t* o = d.out + static_cast<int64_t>(row) * d.out_cols + L.col_offset;
    PQX_EPI_UNROLL
    for (int i = 0; i < 4; ++i)
        if (col + i < L.width)
            o[col + i] = pqx_epi_out_one(v[i], svb[i], scaled, first, second, biased,
                                         biased ? L.bias[col + i] : static_cast<uint16_t>(0));
}

template <int ROWS>
__global__ void __launch_bounds__(kPqxEpiThreads, 1) pqx_stacked_gemv_bf16_epilogue_kernel(PqxStackedGemvDesc d)
{
    __shared__ float s_y[ROWS][128];
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS;
    const PqxStackedLeaf L = pqx_epi_pick_leaf(d, pqx_epi_leaf_of(d, g));
    pqx_epi_block_gemv<ROWS>(d, L, g - L.group_begin, row0, 0, d.K >> 4, s_y);
    __syncthreads();
    pqx_epi_finish<ROWS>(d, L, g - L.group_begin, row0, s_y);
}

// Slice blockIdx.z: the partial sums of rows row0 .. row0 + ROWS - 1 (below M) go to splitk[(z * M + row) * cols + 128 g + c],
// cols = 128 total_groups, with coalesced stores
template <int ROWS>
__global__ void __launch_bounds__(kPqxEpiThreads, 1) pqx_stacked_gemv_bf16_splitk_kernel(PqxStackedGemvDesc d)
{
    __shared__ float s_y[ROWS][128];
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS, ks = blockIdx.z, tiles_k = d.K >> 4;
    const PqxStackedLeaf L = pqx_epi_pick_leaf(d, pqx_epi_leaf_of(d, g));
    pqx_epi_block_gemv<ROWS>(d, L, g - L.group_begin, row0, pqx_epi_slice_begin(tiles_k, ks, d.ksplit),
                             pqx_epi_slice_begin(tiles_k, ks + 1, d.ksplit), s_y);
    __syncthreads();
    const int64_t cols = static_cast<int64_t>(d.total_groups) * 128;
    PQX_EPI_UNROLL
    for (int j = 0; j < (ROWS * 128 + kPqxEpiThreads - 1) / kPqxEpiThreads; ++j)
    {
        const int i = static_cast<int>(threadIdx.x) + j * kPqxEpiThreads, q = i >> 7, c = i & 127;
        if (i < ROWS * 128 && row0 + q < d.M)
            d.splitk[(static_cast<int64_t>(ks) * d.M + row0 + q) * cols + static_cast<int64_t>(g) * 128 + c] = s_y[q][c];
    }
}

// The partial sums of slices 0 .. ksplit - 1, added in that order, then the epilogue of the direct kernel
template <int ROWS>
__global__ void __launch_bounds__(kPqxEpiThreads, 1) pqx_stacked_gemv_bf16_reduce_kernel(PqxStackedGemvDesc d)
{
    __shared__ float s_y[ROWS][128];
    const int g = blockIdx.x, row0 = blockIdx.y * ROWS;
    const PqxStackedLeaf L = pqx_epi_pick_leaf(d, pqx_epi_leaf_of(d, g));
    const int64_t cols = static_cast<int64_t>(d.total_groups) * 128, slice = static_cast<int64_t>(d.M) * cols;
    PQX_EPI_UNROLL
    for (int j = 0; j < (ROWS * 128 + kPqxEpiThreads - 1) / kPqxEpiThreads; ++j)
    {
        const int i = static_cast<int>(threadIdx.x) + j * kPqxEpiThreads, q = i >> 7, c = i & 127;
        if (i >= ROWS * 128 || row0 + q >= d.M)
            continue;
        const float* p = d.splitk + static_cast<int64_t>(row0 + q) * cols + static_cast<int64_t>(g) * 128 + c;
        float s = p[0];
        PQX_EPI_NO_UNROLL
        for (int ks = 1; ks < d.ksplit; ++ks)
            s = pqx_bf16_fadd_hw(s, p[ks * slice]);
        s_y[q][c] = s;
    }
    __syncthreads();
    pqx_epi_finish<ROWS>(d, L, g - L.group_begin, row0, s_y);
}

const char* pqx_rescale_had128_launch(const PqxRescaleHadParams& p, cudaStream_t stream)
{
    if (const char* why = pqx_rescale_had128_check(p))
        return why;
    auto fn = pqx_bf16_rescale_had128_kernel;
    fn<<<static_cast<unsigned>(p.M), kPqxEpiThreads, static_cast<size_t>(p.K) * 2, stream>>>(p);
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}

const char* pqx_stacked_gemv_bf16_launch(PqxStackedGemvDesc d, cudaStream_t stream)
{
    if (const char* why = pqx_epilogue_check_desc(d))
        return why;
    const int rows = pqx_epi_rows(d.M);
    const dim3 grid(static_cast<unsigned>(d.total_groups), static_cast<unsigned>((d.M + rows - 1) / rows));
    if (d.ksplit == 1)
    {
        auto fn = rows == 1 ? pqx_stacked_gemv_bf16_epilogue_kernel<1>
                : rows == 2 ? pqx_stacked_gemv_bf16_epilogue_kernel<2> : pqx_stacked_gemv_bf16_epilogue_kernel<4>;
        fn<<<grid, kPqxEpiThreads, 0, stream>>>(d);
    }
    else
    {
        auto fs = rows == 1 ? pqx_stacked_gemv_bf16_splitk_kernel<1>
                : rows == 2 ? pqx_stacked_gemv_bf16_splitk_kernel<2> : pqx_stacked_gemv_bf16_splitk_kernel<4>;
        fs<<<dim3(grid.x, grid.y, static_cast<unsigned>(d.ksplit)), kPqxEpiThreads, 0, stream>>>(d);
        const cudaError_t e = cudaPeekAtLastError();
        if (e != cudaSuccess)
            return cudaGetErrorString(e);
        auto fr = rows == 1 ? pqx_stacked_gemv_bf16_reduce_kernel<1>
                : rows == 2 ? pqx_stacked_gemv_bf16_reduce_kernel<2> : pqx_stacked_gemv_bf16_reduce_kernel<4>;
        fr<<<grid, kPqxEpiThreads, 0, stream>>>(d);
    }
    const cudaError_t e = cudaPeekAtLastError();
    return e == cudaSuccess ? nullptr : cudaGetErrorString(e);
}
