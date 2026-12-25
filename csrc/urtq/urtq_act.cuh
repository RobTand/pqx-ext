#pragma once

// SPDX-License-Identifier: MIT
// Prefill of URTQ leaves with low-bit activations from the unchanged trellis bytes: E4M3, INT8 and NVFP4 on sm_121a; E4M3,
// INT8 and INT4 on gfx1201.
//
//   FP8   q = x su per distinct su, W = C.   a = RN_e4m3(q 2^-er), w = RN_e4m3(C 2^6)
//   INT8  q = x su, W = C.   a = round(q / s), s = max|q| / 127 of 128 channels of a row; w = round(C / d), d = 1.5068 / 127
//   INT4  as INT8 with 7 for 127, and d = 0.8165 / 7 with saturation: the exact least-squares step of the 65,536 codeword
//         states (NMSE 0.0166; 0.0446 without saturation)
//   NVFP4 q = x once for all leaves, W = C su.  A 1x16 k block has the scale s = RN_ue4m3(max / 6), at least 2^-9, and the
//         codes RN_e2m1(v / s), of v = q 2^-er and v = W 2^-el
//   er = ceil(log2 max|q|) - 8 of a row; el = -6 (FP8), 0 (INT8, INT4) or ceil(log2(max|su| 1.5068)) - 8 of a leaf (NVFP4)
//   Every format reads v = q 2^-er, |v| <= 256, so the range of q does not matter; the INT rules above are free of scale
//   y = RN(sum(a w) sv 2^(er + el)), row_exp[leaf][row] = er + el; INT8: the sum is over the groups, of s d sum(a w)
//   A row with a nonfinite q gives NaN in all its outputs: row_exp = kActBadRow
//
// NVFP4 folds su into W because its block scales absorb the channel spread; for FP8 that raised the largest per-sequence KL.
// Operand rows are zero-padded to 128 k, so the last K step of every K % 16 == 0 is complete. The NVFP4 scales are tile-major,
// [tile of 128 rows][K step of 128][row][8]: a row-major layout costs one uncoalesced access per row and step (+37 ms of
// 117 ms on the Qwen3-4B shapes). Needs urtq/urtq_prefill.cuh first.

constexpr int kActTile = 128;                      // columns of a tile, and rows of an NVFP4 scale tile
constexpr int kActGroup = 128;                     // channels of one INT8 activation scale. Uniform INT8 on Qwen3-4B, held-out KL:
                                                   // +0.0066 with 128, +0.0098 with 256, +0.0163 with 512 (FP8: +0.0144)
constexpr int kActBadRow = 1 << 20;
constexpr int kActWideRow = (1 << 20) + 1;
__host__ __device__ constexpr float urtq_act_int_max(bool i4) { return i4 ? 7.0f : 127.0f; }
__host__ __device__ constexpr float urtq_act_int_step(bool i4) { return i4 ? 0.8165f / 7.0f : 1.5068359375f / 127.0f; }   // d

// Modes of a leaf. The name is the activation_format of the checkpoint. Mode 3 is the 4-bit format that the platform has an
// MMA for, so the kernels of both builds have one roster; mode 4 is the 4-bit format of the other platform and has no kernel
enum UrtqActMode : int { kActA16 = 0, kActFp8 = 1, kActInt8 = 2, kActNvfp4 = PQX_HIP ? 4 : 3, kActInt4 = PQX_HIP ? 3 : 4 };
constexpr int kActModes = 5;
constexpr const char* kActNames[kActModes] = {"bf16", "fp8_e4m3", "int8", PQX_HIP ? "iu4" : "nvfp4", PQX_HIP ? "nvfp4" : "iu4"};
constexpr bool urtq_act_is4(int mode) { return mode == kActNvfp4 || mode == kActInt4; }
constexpr bool urtq_act_is_int(int mode) { return mode == kActInt8 || mode == kActInt4; }

struct UrtqActParams
{
    UrtqLeaf leaf[kUrtqMaxLeaves];                   // group_begin: first 128-column tile of the leaf
    int32_t leaf_exp[kUrtqMaxLeaves];               // el
    const uint16_t* x;                             // [m, k] BF16 or FP16
    uint8_t *a, *w, *sa, *sw;                      // 8 bits: [num_a, m, ld], [tiles 128, ld]; 4 bits: half the bytes. NVFP4: num_a = 1
                                                   // sa: INT8, INT4 FP32 s d [num_a, groups, urtq_act_rows_pad(m)]; sa, sw: NVFP4 block scales
    int16_t* sa_exp;                               // INT8, INT4 per-group exponent eg [num_a, groups, urtq_act_rows_pad(m)] for wide rows
    uint32_t* wide_flag;                           // INT8, INT4 device flag: nonzero iff any row took the exponent-safe wide path
    int32_t* row_exp;                              // [num_leaves, m]
    const void* bias;
    void* out;                                     // [m, n_total]
    int num_leaves, num_a, m, k, ld, n_total, tiles_n, x_bf16, out_fmt;
};

// ---------------------------------------------------------------- number formats
template <bool I4>
__device__ __forceinline__ uint32_t urtq_act_int(float v)              // FP32 -> INT8 or INT4 bits, one RNE, saturating
{
    constexpr float top = urtq_act_int_max(I4);
    return static_cast<uint32_t>(static_cast<int>(rintf(fminf(fmaxf(v, -top), top)))) & (I4 ? 15u : 255u);
}

__device__ __forceinline__ int urtq_ceil_log2(uint32_t b)               // of the bits of a finite FP32 > 0, subnormals too
{
    return urtq_floor_log2(b) + ((b & (b >= 0x00800000u ? 0x7FFFFFu : b - 1u)) != 0u);
}

// UE4M3 of v >= 0, at least 2^-9 (code 1), and its value
__device__ __forceinline__ uint32_t urtq_act_ue4m3(float v, float& back)
{
    const uint32_t b = max(pqx_cvt_fp8x2(v, 0.0f) & 0x7Fu, 1u), e = b >> 3, m = b & 7u;
    back = e ? ldexpf(static_cast<float>(8u + m), static_cast<int>(e) - 10) : static_cast<float>(m) * 0.001953125f;
    return b;
}

// E2M1 code of v, nearest with ties to even, saturation at 6: magnitudes 0 .5 1 1.5 2 3 4 6 are the codes 0 .. 7
__device__ __forceinline__ uint32_t urtq_act_e2m1(float v)
{
    const float a = fminf(fabsf(v), 6.0f), inv_step = a < 2.0f ? 2.0f : a < 4.0f ? 1.0f : 0.5f;
    const uint32_t r = static_cast<uint32_t>(rintf(a * inv_step));
    return (a < 2.0f ? r : a < 4.0f ? r + 2u : r + 4u) | ((__float_as_uint(v) >> 28) & 8u);
}

__device__ __forceinline__ int64_t urtq_act_scale_at(int64_t r, int block, int ld)
{
    return r / kActTile * (static_cast<int64_t>(ld) * (kActTile / 16)) + static_cast<int64_t>(block >> 3) * (kActTile * 8) + r % kActTile * 8 + (block & 7);
}

__host__ __device__ __forceinline__ int urtq_act_groups(int ld) { return (ld + kActGroup - 1) / kActGroup; }
// Rows of a scale group are padded to whole tiles: a tile reads them from one base address. A clamp per row took 96 VGPRs on
// gfx1201. The scales past the last row are not set; those rows have zero operands and are never stored
__host__ __device__ __forceinline__ int64_t urtq_act_rows_pad(int64_t m) { return (m + kActTile - 1) / kActTile * kActTile; }

__device__ __forceinline__ int urtq_act_leaf_of_tile(const UrtqActParams& p, int tile)
{
    int li = 0;
    #pragma unroll
    for (int i = 1; i < kUrtqMaxLeaves; ++i) li = (i < p.num_leaves && tile >= p.leaf[i].group_begin) ? i : li;
    return li;
}

// Selects, not an index: a run-time index into the parameter block makes a private copy of it on gfx1201
__device__ __forceinline__ UrtqLeaf urtq_act_leaf(const UrtqActParams& p, int li) { return urtq_prefill_pick_leaf(p.leaf, li); }
__device__ __forceinline__ int urtq_act_exp(const UrtqActParams& p, int li)
{
    int e = p.leaf_exp[0];
    #pragma unroll
    for (int i = 1; i < kUrtqMaxLeaves; ++i) e = li == i ? p.leaf_exp[i] : e;
    return e;
}

// Eight FP32 of q: x, times su when sr is given; zeros past the last channel
__device__ __forceinline__ void urtq_act_load(const uint4* xr, const uint4* sr, bool in, int x_bf16, int s_bf16, float (&f)[8])
{
    const uint4 z = make_uint4(0u, 0u, 0u, 0u), q = in ? *xr : z, u = sr && in ? *sr : z;
    const uint32_t w[4] = {q.x, q.y, q.z, q.w}, s[4] = {u.x, u.y, u.z, u.w};
    #pragma unroll
    for (int j = 0; j < 8; ++j)
    {
        f[j] = urtq_h2f(static_cast<uint16_t>(w[j >> 1] >> (16 * (j & 1))), x_bf16);
        if (sr) f[j] = pqx_bf16_fmul_hw(f[j], urtq_h2f(static_cast<uint16_t>(s[j >> 1] >> (16 * (j & 1))), s_bf16));
    }
}

// ---------------------------------------------------------------- activations. Block: one (operand set, row)
template <int MODE>
__global__ __launch_bounds__(kUrtqThreads) void urtq_act_rows(UrtqActParams p)
{
    constexpr bool FP4 = MODE == kActNvfp4, INT = urtq_act_is_int(MODE), I4 = MODE == kActInt4;
    __shared__ uint32_t s_max[kUrtqWarps];
    __shared__ int32_t s_min_eg[kUrtqWarps];
    const int tid = threadIdx.x, nv = p.k / 8, np = p.ld / 8;
    const int64_t total = static_cast<int64_t>(p.num_a) * p.m;
    for (int64_t b = blockIdx.x; b < total; b += gridDim.x)
    {
        const int set = static_cast<int>(b % p.num_a), row = static_cast<int>(b / p.num_a);      // the sets of a row share its x in L2
        int li = 0;                                                    // the leaf whose su makes operand set `set`
        #pragma unroll
        for (int i = kUrtqMaxLeaves - 1; i >= 0; --i) li = (i < p.num_leaves && p.leaf[i].su_idx == set) ? i : li;
        const UrtqLeaf L = urtq_act_leaf(p, li);
        const uint4 *xr = reinterpret_cast<const uint4*>(p.x + static_cast<int64_t>(row) * p.k), *sr = reinterpret_cast<const uint4*>(L.su);
        uint32_t hi = 0u;
        int32_t min_eg = 1000;
        if constexpr (INT)
        {
            for (int v = tid; v < (np + 31) / 32 * 32; v += kUrtqThreads)
            {
                const int at_v = v < nv ? v : 0;
                float f[8]; urtq_act_load(xr + at_v, sr + at_v, v < nv, p.x_bf16, L.scale_bf16, f);
                uint32_t g_hi = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) { const uint32_t ab = __float_as_uint(fabsf(f[j])); hi = max(hi, ab); g_hi = max(g_hi, ab); }
                #pragma unroll
                for (int o = kActGroup / 16; o > 0; o >>= 1) g_hi = max(g_hi, pqx_shfl_xor(g_hi, o));
                if (v < np && g_hi != 0u && g_hi < 0x7F800000u) min_eg = min(min_eg, urtq_ceil_log2(g_hi));
            }
        }
        else
        {
            for (int v = tid; v < nv; v += kUrtqThreads)
            {
                float f[8]; urtq_act_load(xr + v, FP4 ? nullptr : sr + v, true, p.x_bf16, L.scale_bf16, f);
                #pragma unroll
                for (int j = 0; j < 8; ++j) hi = max(hi, __float_as_uint(fabsf(f[j])));
            }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1)
        {
            hi = max(hi, pqx_shfl_xor(hi, o));
            if constexpr (INT) min_eg = min(min_eg, static_cast<int32_t>(pqx_shfl_xor(static_cast<uint32_t>(min_eg), o)));
        }
        if ((tid & 31) == 0)
        {
            s_max[tid >> 5] = hi;
            if constexpr (INT) s_min_eg[tid >> 5] = min_eg;
        }
        __syncthreads();
        hi = 0u;
        min_eg = 1000;
        #pragma unroll
        for (int w = 0; w < kUrtqWarps; ++w)
        {
            hi = max(hi, s_max[w]);
            if constexpr (INT) min_eg = min(min_eg, s_min_eg[w]);
        }
        const bool bad = hi >= 0x7F800000u;
        const int er = bad || hi == 0u ? 0 : urtq_ceil_log2(hi) - 8;                      // -157 .. 120
        const bool wide = INT && !bad && hi != 0u && min_eg < 1000 && (min_eg - er < -100);
        if constexpr (INT)
            if (wide && tid == 0) atomicOr(p.wide_flag, 1u);
        #pragma unroll
        for (int i = 0; i < kUrtqMaxLeaves; ++i)
            if (tid == i && i < p.num_leaves && (FP4 || p.leaf[i].su_idx == set))
                p.row_exp[static_cast<int64_t>(i) * p.m + row] = bad ? kActBadRow : (wide ? kActWideRow : er + p.leaf_exp[i]);
        __syncthreads();                                               // s_max / s_min_eg are read before the next row writes them
        const float s1 = urtq_pow2(-er < 127 ? -er : 127), s2 = urtq_pow2(-er < 127 ? 0 : -er - 127);
        // np % 16 == 0: a scale block or group is a set of whole lanes. The last warp runs with all lanes: the shuffles name them
        for (int v = tid; v < (np + 31) / 32 * 32; v += kUrtqThreads)
        {
            const int at_v = v < nv ? v : 0; const bool own = v < np;
            float f[8], mx = 0.0f; urtq_act_load(xr + at_v, FP4 ? nullptr : sr + at_v, v < nv, p.x_bf16, L.scale_bf16, f);
            if constexpr (!INT)
            {
                #pragma unroll
                for (int j = 0; j < 8; ++j) { f[j] = f[j] * s1 * s2; mx = fmaxf(mx, fabsf(f[j])); }
            }
            if constexpr (FP4)
            {
                mx = fmaxf(mx, __uint_as_float(pqx_shfl_xor(__float_as_uint(mx), 1)));      // a block belongs to two threads
                float s; const uint32_t sb = urtq_act_ue4m3(mx * (1.0f / 6.0f), s);
                const float inv = 1.0f / s;
                uint32_t c = 0u;
                #pragma unroll
                for (int j = 0; j < 8; ++j) c |= urtq_act_e2m1(f[j] * inv) << (4 * j);
                if (own) reinterpret_cast<uint32_t*>(p.a + static_cast<int64_t>(row) * (p.ld / 2))[v] = c;
                if (own && (tid & 1) == 0) p.sa[urtq_act_scale_at(row, v / 2, p.ld)] = static_cast<uint8_t>(sb);
            }
            else if constexpr (INT)
            {
                #pragma unroll
                for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(f[j]));
                #pragma unroll
                for (int o = kActGroup / 16; o > 0; o >>= 1) mx = fmaxf(mx, __uint_as_float(pqx_shfl_xor(__float_as_uint(mx), o)));   // 16 lanes own a group
                constexpr float top = urtq_act_int_max(I4);
                uint32_t c[2] = {};
                float coeff = 0.0f;
                int16_t eg_store = 0;
                if (mx > 0.0f && !bad)
                {
                    const int eg = urtq_ceil_log2(__float_as_uint(mx));                           // -149 .. 128
                    const int g1 = -eg < 127 ? (-eg > -126 ? -eg : -126) : 127, g2 = -eg - g1;
                    const float gs1 = urtq_pow2(g1), gs2 = urtq_pow2(g2);
                    const float mx_n = mx * gs1 * gs2, inv = top / mx_n;                         // mx_n in (0.5, 1.0]
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) c[I4 ? 0 : j >> 2] |= urtq_act_int<I4>(f[j] * gs1 * gs2 * inv) << (I4 ? 4 * j : 8 * (j & 3));
                    const float mant = (mx_n / top) * urtq_act_int_step(I4);
                    coeff = wide ? mant : ldexpf(mant, eg - er);
                    eg_store = static_cast<int16_t>(eg);
                }
                const int64_t at = static_cast<int64_t>(set) * p.m + row;
                if constexpr (I4) { if (own) reinterpret_cast<uint32_t*>(p.a + at * (p.ld / 2))[v] = c[0]; }
                else if (own) reinterpret_cast<uint2*>(p.a + at * p.ld)[v] = make_uint2(c[0], c[1]);
                if (own && v % (kActGroup / 8) == 0)
                {
                    const int64_t sidx = (static_cast<int64_t>(set) * urtq_act_groups(p.ld) + v / (kActGroup / 8)) * urtq_act_rows_pad(p.m) + row;
                    reinterpret_cast<float*>(p.sa)[sidx] = coeff;
                    p.sa_exp[sidx] = eg_store;
                }
            }
            else if (own)
                reinterpret_cast<uint2*>(p.a + (static_cast<int64_t>(set) * p.m + row) * p.ld)[v] = make_uint2(pqx_cvt_fp8x2(f[0], f[1]) | (pqx_cvt_fp8x2(f[2], f[3]) << 16),
                                                                        pqx_cvt_fp8x2(f[4], f[5]) | (pqx_cvt_fp8x2(f[6], f[7]) << 16));
        }
    }
}

// ---------------------------------------------------------------- weights. Block: 16 columns x 16 k tiles, two k tiles per warp
template <int MODE>
__global__ __launch_bounds__(kUrtqThreads) void urtq_act_weights(UrtqActParams p)
{
    constexpr bool FP4 = MODE == kActNvfp4, INT = urtq_act_is_int(MODE), I4 = MODE == kActInt4;
    constexpr int KB = FP4 || I4 ? 8 : 16;                                   // bytes of a k tile in one operand row
    __shared__ __align__(16) uint8_t s_w[16][16 * KB];
    __shared__ __align__(16) uint8_t s_s[16][16];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, c = lane >> 2, t = lane & 3, tiles_k = p.k / 16, kbs = p.ld / 16;
    const int kblocks = (kbs + 15) / 16;
    const int64_t total = static_cast<int64_t>(p.tiles_n) * (kActTile / 16) * kblocks;
    for (int64_t b = blockIdx.x; b < total; b += gridDim.x)
    {
        const int nt = static_cast<int>(b / kblocks), kb = static_cast<int>(b % kblocks);      // nt: 16-column tile over all 128-column tiles
        const int li = urtq_act_leaf_of_tile(p, nt / (kActTile / 16));
        const UrtqLeaf L = urtq_act_leaf(p, li);
        const int ln = nt - L.group_begin * (kActTile / 16);
        if (ln * 16 >= L.n) continue;                                  // padding columns: the GEMM zero-fills them
        const int le = urtq_act_exp(p, li);
        const float el1 = INT ? 1.0f / urtq_act_int_step(I4) : urtq_pow2(-le < 127 ? -le : 127);
        const float el2 = INT ? 1.0f : urtq_pow2(-le < 127 ? 0 : -le - 127);
        uint32_t meta[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) meta[j] = pqx_ring_pair_meta(L.k2, 8 * lane + 2 * j);
        const uint32_t gap = static_cast<uint32_t>(L.k2 + 1) >> 1;
        #pragma unroll 1
        for (int i = 0; i < 2; ++i)
        {
            const int kk = 2 * warp + i, kt = kb * 16 + kk;
            const bool ok = kt < tiles_k;
            const uint32_t* tl = L.trellis + (static_cast<int64_t>(ok ? kt : 0) * (L.n / 16) + ln) * 4 * L.k2;
            #pragma unroll
            for (int h = 0; h < 2; ++h)                                 // column c + 8 h; k rows 2 t, 2 t + 1, 2 t + 8, 2 t + 9
            {
                float f[4], mx = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2; ++j)
                {
                    const uint32_t m = meta[2 * h + j], v = pqx_ring_fshr(tl[(m >> 6) & 63u], tl[m & 63u], m >> 12);
                    const __half2 cw = urtq_cw2((v >> gap) & 0xFFFFu, v & 0xFFFFu);
                    f[2 * j] = __low2float(cw); f[2 * j + 1] = __high2float(cw);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                {
                    if constexpr (FP4)
                    {
                        const float su = ok ? urtq_h2f(L.su[kt * 16 + 2 * t + (j & 1) + 8 * (j >> 1)], L.scale_bf16) : 0.0f;
                        f[j] = ok ? f[j] * (su * el1 * el2) : 0.0f;
                    }
                    else
                    {
                        f[j] = ok ? f[j] * el1 : 0.0f;
                    }
                    mx = fmaxf(mx, fabsf(f[j]));
                }
                uint8_t* row = s_w[c + 8 * h] + KB * kk;
                if constexpr (FP4)
                {
                    mx = fmaxf(mx, __uint_as_float(pqx_shfl_xor(__float_as_uint(mx), 1)));
                    mx = fmaxf(mx, __uint_as_float(pqx_shfl_xor(__float_as_uint(mx), 2)));
                    float s; const uint32_t sb = urtq_act_ue4m3(mx * (1.0f / 6.0f), s);
                    const float inv = 1.0f / s;
                    row[t] = static_cast<uint8_t>(urtq_act_e2m1(f[0] * inv) | (urtq_act_e2m1(f[1] * inv) << 4));
                    row[t + 4] = static_cast<uint8_t>(urtq_act_e2m1(f[2] * inv) | (urtq_act_e2m1(f[3] * inv) << 4));
                    if (t == 0) s_s[c + 8 * h][kk] = static_cast<uint8_t>(sb);
                }
                else
                {
                    const auto two = [](float a, float b) { return INT ? urtq_act_int<I4>(a) | (urtq_act_int<I4>(b) << (I4 ? 4 : 8)) : pqx_cvt_fp8x2(a, b); };
                    if constexpr (I4) { row[t] = static_cast<uint8_t>(two(f[0], f[1])); row[t + 4] = static_cast<uint8_t>(two(f[2], f[3])); }
                    else
                    {
                        *reinterpret_cast<uint16_t*>(row + 2 * t) = static_cast<uint16_t>(two(f[0], f[1]));
                        *reinterpret_cast<uint16_t*>(row + 2 * t + 8) = static_cast<uint16_t>(two(f[2], f[3]));
                    }
                }
            }
        }
        __syncthreads();
        const int r = threadIdx.x / KB, off = kb * 16 * KB + threadIdx.x % KB * 16;           // KB chunks of 16 B per row
        if (r < 16 && off < kbs * KB)
            *reinterpret_cast<uint4*>(p.w + (static_cast<int64_t>(nt) * 16 + r) * (static_cast<int64_t>(kbs) * KB) + off) =
                *reinterpret_cast<const uint4*>(s_w[r] + threadIdx.x % KB * 16);
        if constexpr (FP4)
            if (threadIdx.x < 16)
                #pragma unroll
                for (int i = 0; i < 16; ++i)
                    if (kb * 16 + i < kbs) p.sw[urtq_act_scale_at(static_cast<int64_t>(nt) * 16 + threadIdx.x, kb * 16 + i, p.ld)] = s_s[threadIdx.x][i];
        __syncthreads();
    }
}

// HR rows of FP32 sums in padded shared rows f[r][BN + 8]: y = RN(f sv 2^e) and the bias. A thread stores four columns.
// 16-bit outputs: one range test for four products; urtq_h16_elem_16 only for ties and range edges
template <int BN, int HR, int THR>
__device__ __forceinline__ void urtq_act_store(const UrtqActParams& p, const UrtqLeaf& L, int n0, int r_first, const int32_t* re, const float* f)
{
    constexpr int LD = BN + 8;
    const int tid = threadIdx.x;
    const int c4 = tid % (BN / 4) * 4, bc = L.col_offset + n0 + c4;     // the 4 columns of this thread; N % 16 == 0
    uint32_t svb[4] = {}; int emin = 255, emax = 0;
    if (n0 + c4 < L.n)
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            svb[i] = __float_as_uint(urtq_h2f(L.sv[n0 + c4 + i], L.scale_bf16));
            const int e = (svb[i] >> 23) & 0xFF;
            emin = min(emin, e); emax = max(emax, e);
        }
    #pragma unroll 1
    for (int r = tid / (BN / 4); r < HR && n0 + c4 < L.n; r += THR / (BN / 4))
    {
        const int gr = r_first + r;
        if (gr >= p.m) break;
        if (re[gr] == kActWideRow) continue;
        const int64_t o = static_cast<int64_t>(gr) * p.n_total + bc;
        uint32_t y[4];
        const bool half = p.out_fmt != kUrtqOutF32, bf16 = p.out_fmt == kUrtqOutBF16;
        bool fast = half && !p.bias && emin >= 1 && emax <= 254 && emin + re[gr] >= 1 && emax + re[gr] <= 254;
        #pragma unroll
        for (int i = 0; i < 4; ++i)
        {
            const uint32_t q = __float_as_uint(pqx_bf16_fmul_hw(f[r * LD + c4 + i], __uint_as_float(svb[i] + (static_cast<uint32_t>(re[gr]) << 23)))), m = q & 0x7FFFFFFFu;
            fast = fast && (bf16 ? m >= 0x00800000u && m < 0x7F800000u && (q & 0xFFFFu) != 0x8000u
                                 : m >= 0x38800000u && m < 0x477FE000u && (q & 0x1FFFu) != 0x1000u);
            y[i] = bf16 ? (q + 0x7FFFu + ((q >> 16) & 1u)) >> 16
                        : ((q >> 16) & 0x8000u) | ((m - 0x38000000u + 0x0FFFu + (((m - 0x38000000u) >> 13) & 1u)) >> 13);
        }
        if (__builtin_expect(!fast, 0))
        #pragma unroll 1
        for (int i = 0; i < 4; ++i)
        {
            const int e = re[gr] == kActBadRow ? 0 : re[gr];
            const float v = re[gr] == kActBadRow ? __uint_as_float(0x7FC00000u) : f[r * LD + c4 + i], sv = urtq_h2f(L.sv[n0 + c4 + i], L.scale_bf16);
            const bool f32 = p.out_fmt == kUrtqOutF32, bf = p.out_fmt == kUrtqOutBF16;
            uint32_t z = f32 ? __float_as_uint(urtq_h16_elem_f32(v, sv, e)) : urtq_h16_elem_16(v, sv, e, bf);
            if (p.bias)
            {
                const float q = f32 ? pqx_bf16_fadd(__uint_as_float(z), static_cast<const float*>(p.bias)[bc + i])
                                    : pqx_bf16_fadd(urtq_h2f(static_cast<uint16_t>(z), bf), urtq_h2f(static_cast<const uint16_t*>(p.bias)[bc + i], bf));
                z = f32 ? __float_as_uint(q) : bf ? pqx_f32_to_bf16(q) : pqx_f32_to_f16(q);
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) y[j] = j == i ? z : y[j];     // selects keep y in registers
        }
        if (p.out_fmt == kUrtqOutF32) pqx_stream_store_u4(static_cast<float*>(p.out) + o, make_uint4(y[0], y[1], y[2], y[3]));
        else pqx_stream_store_u2(static_cast<uint16_t*>(p.out) + o, make_uint2(y[0] | (y[1] << 16), y[2] | (y[3] << 16)));
    }
}

#if !PQX_HIP
// ---------------------------------------------------------------- the tile: 128 columns, warps of 64 rows x 32 columns
// A K step is 64 B per operand row: 64 k of 8 bits or 128 k of E2M1, two MMA halves. Rows, chunk swizzle and ldmatrix
// addresses are thus the same. FP8 and NVFP4: 128 columns, two blocks per SM (slots: 48 KiB, 36 KiB). INT8 keeps an INT32
// and an FP32 accumulator per element.
#ifndef URTQ_ACT_INT8_BN
#define URTQ_ACT_INT8_BN 64
#endif
template <int MODE>
struct UrtqActTile
{
    static constexpr int BM = 128, BN = MODE == kActInt8 ? URTQ_ACT_INT8_BN : kActTile, THR = kUrtqThreads, ROW = 64, WM = 64, WN = BN / 4, MI = 4, NI = WN / 8;
    static constexpr int SLOTS = MODE == kActNvfp4 ? 2 : 3, RS = THR / 4, MINB = MODE == kActInt8 && BN == 128 ? 1 : 2, SPLIT = kActTile / BN;
    static constexpr int A_BYTES = BM * ROW, B_BYTES = BN * ROW, SLOT = A_BYTES + B_BYTES + (MODE == kActNvfp4 ? (BM + BN) * 8 : 0);
    static constexpr int LD = BN + 8, HR = 64, SMEM = SLOTS * SLOT > HR * LD * 4 ? SLOTS * SLOT : HR * LD * 4;
};

template <int MODE>
__device__ __forceinline__ void urtq_act_mma(uint32_t (&d)[4], const uint32_t (&a)[4], const uint32_t (&b)[2], uint32_t sa, uint32_t sb)
{
    if constexpr (MODE == kActInt8) pqx_mma_m16n8k32_s8(d, a, b);
    else
    {
        float f[4] = {__uint_as_float(d[0]), __uint_as_float(d[1]), __uint_as_float(d[2]), __uint_as_float(d[3])};
        if constexpr (MODE == kActFp8) pqx_mma_m16n8k32_fp8(f, a, b);
        else pqx_mma_m16n8k64_nvfp4(f, a, b, sa, sb);
        #pragma unroll
        for (int i = 0; i < 4; ++i) d[i] = __float_as_uint(f[i]);
    }
}

template <int MODE>
__global__ __launch_bounds__(UrtqActTile<MODE>::THR, UrtqActTile<MODE>::MINB) void urtq_act_gemm(UrtqActParams p)
{
    static_assert(MODE != kActInt4, "sm_121a has no INT4 MMA");
    using G = UrtqActTile<MODE>;
    extern __shared__ __align__(128) uint8_t smem[];
    constexpr bool FP4 = MODE == kActNvfp4, I8 = MODE == kActInt8;
    constexpr int BM = G::BM, BN = G::BN, THR = G::THR, ROW = G::ROW, SLOT = G::SLOT, SLOTS = G::SLOTS, MI = G::MI, NI = G::NI, RS = G::RS, LD = G::LD, HR = G::HR, SPLIT = G::SPLIT;
    // about 1,024 rows sweep all columns before the next group, so their operand rows stay in L2
    constexpr int GM = 1024 / BM;
    const int grid_m = (p.m + BM - 1) / BM, bid = blockIdx.x, gb = GM * SPLIT * p.tiles_n, first_m = bid / gb * GM, cur_gm = min(grid_m - first_m, GM);
    const int m0 = (first_m + bid % gb % cur_gm) * BM, tc = bid % gb / cur_gm, tn = tc / SPLIT, li = urtq_act_leaf_of_tile(p, tn);
    const UrtqLeaf L = urtq_act_leaf(p, li);
    const int cs = tc % SPLIT * BN, n0 = (tn - L.group_begin) * kActTile + cs, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, wm = warp / 4, wn = warp % 4;
    const int ch = tid & 3, r_t = tid >> 2, rb = FP4 ? p.ld / 2 : p.ld, steps = rb / ROW;
    const uint32_t sbase = static_cast<uint32_t>(__cvta_generic_to_shared(smem)), dst = sbase + r_t * ROW + ((ch ^ ((r_t >> 1) & 3)) << 4);
    const int64_t a_first = FP4 ? 0 : static_cast<int64_t>(L.su_idx) * p.m;
    const uint8_t* pa = p.a + (a_first + min(m0 + r_t, p.m - 1)) * rb + ch * 16;
    const uint8_t* pb = p.w + (static_cast<int64_t>(tn) * kActTile + cs + min(r_t, max(L.n - n0, 1) - 1)) * rb + ch * 16;
    const uint8_t* ps = (tid < BM / 2 ? p.sa + static_cast<int64_t>(m0) * (p.ld / 16) : p.sw + static_cast<int64_t>(tn) * kActTile * (p.ld / 16)) + tid % (BM / 2) * 16;
    const auto issue = [&](int j, uint32_t slot)
    {
        if (j >= steps) return;
        #pragma unroll
        for (int i = 0; i < BM / RS; ++i)
        {
            const bool oa = m0 + r_t + RS * i < p.m;
            pqx_cp16z_u32(dst + slot + RS * i * ROW, pa + (oa ? static_cast<int64_t>(RS * i) * rb : 0) + j * ROW, oa);
        }
        #pragma unroll
        for (int i = 0; i < (BN + RS - 1) / RS; ++i)
        {
            const bool ob = n0 + r_t + RS * i < L.n;
            pqx_cp16z_u32(dst + slot + G::A_BYTES + RS * i * ROW, pb + (ob ? static_cast<int64_t>(RS * i) * rb : 0) + j * ROW, ob);
        }
        if constexpr (FP4)
            if (tid < (BM + BN) / 2) pqx_cp16z_u32(sbase + slot + G::A_BYTES + G::B_BYTES + tid * 16, ps + j * (kActTile * 8), true);
    };

    uint32_t acc[MI][NI][4];                                           // FP32 bits, or INT32
    float sum[I8 ? MI : 1][I8 ? NI : 1][4];                            // INT8: the finished groups
    #pragma unroll
    for (int i = 0; i < MI * NI * 4; ++i) { acc[i / (NI * 4)][i / 4 % NI][i & 3] = 0u; if constexpr (I8) sum[i / (NI * 4)][i / 4 % NI][i & 3] = 0.0f; }
    #pragma unroll
    for (int j = 0; j < SLOTS - 1; ++j) { issue(j, j * SLOT); pqx_cp_commit(); }
    pqx_cp_wait<SLOTS - 2>();
    __syncthreads();
    const int sw = (lane >> 1) & 3, ya = (lane >> 4) ^ sw, yb = ((lane >> 3) & 1) ^ sw, g = lane >> 2, t = lane & 3;
    uint32_t cur = 0, next = (SLOTS - 1) * SLOT;                       // slots of steps j and j + SLOTS - 1
    #pragma unroll 1
    for (int j = 0; j < steps; ++j, next = cur, cur = cur == (SLOTS - 1) * SLOT ? 0 : cur + SLOT)
    {
        issue(j + SLOTS - 1, next); pqx_cp_commit();                   // the slot of step j - 1, last read before the barrier
        const uint32_t a_off = sbase + cur + (wm * G::WM + (lane & 15)) * ROW;
        const uint32_t b_off = sbase + cur + G::A_BYTES + (wn * G::WN + ((lane >> 4) << 3) + (lane & 7)) * ROW;
        const uint32_t* s = reinterpret_cast<const uint32_t*>(smem + cur + G::A_BYTES + G::B_BYTES);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh)
        {
            uint32_t bf[NI][2], fsb[NI];
            #pragma unroll
            for (int n = 0; n < NI / 2; ++n)
                pqx_ldmatrix_x4_u32(bf[2 * n][0], bf[2 * n][1], bf[2 * n + 1][0], bf[2 * n + 1][1], b_off + (((kh << 1) ^ yb) << 4) + n * 16 * ROW);
            // the MMA reads the scale of row g in lane 4 g, of row g + 8 in lane 4 g + 1, and of column g in lane 4 g
            #pragma unroll
            for (int n = 0; n < NI; ++n) fsb[n] = FP4 ? s[(BM + wn * G::WN + n * 8 + g) * 2 + kh] : 0u;
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
            {
                uint32_t af[4];
                pqx_ldmatrix_x4_u32(af[0], af[1], af[2], af[3], a_off + (((kh << 1) ^ ya) << 4) + mi * 16 * ROW);
                const uint32_t fsa = FP4 ? s[(wm * G::WM + mi * 16 + g + (t == 1 ? 8 : 0)) * 2 + kh] : 0u;
                #pragma unroll
                for (int n = 0; n < NI; ++n) urtq_act_mma<MODE>(acc[mi][n], af, bf[n], fsa, fsb[n]);
            }
        }
        if constexpr (I8)
            if (j % (kActGroup / 64) == kActGroup / 64 - 1 || j == steps - 1)      // |sum| <= 128 * 127^2
            {
                const float* sg = reinterpret_cast<const float*>(p.sa) + (static_cast<int64_t>(L.su_idx) * urtq_act_groups(p.ld) + j / (kActGroup / 64)) * urtq_act_rows_pad(p.m) + m0 + wm * G::WM + g;
                #pragma unroll
                for (int mi = 0; mi < MI; ++mi)
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                    {
                        const float c = sg[mi * 16 + 8 * h];
                        #pragma unroll
                        for (int e = 0; e < 2 * NI; ++e)
                        {
                            uint32_t& i = acc[mi][e >> 1][2 * h + (e & 1)];
                            sum[mi][e >> 1][2 * h + (e & 1)] += static_cast<float>(static_cast<int>(i)) * c;
                            i = 0u;
                        }
                    }
            }
        pqx_cp_wait<SLOTS - 2>();
        __syncthreads();
    }
    pqx_cp_wait<0>();
    const auto value = [&](int mi, int n, int i) { if constexpr (I8) return sum[mi][n][i]; else return __uint_as_float(acc[mi][n][i]); };

    // epilogue: warp row wm owns 64 rows, so the FP32 sums go through shared memory in BM / 64 passes
    float* f = reinterpret_cast<float*>(smem);
    const UrtqLeaf E = urtq_act_leaf(p, li);                             // read again: L would hold registers through the K loop
    const int32_t* re = p.row_exp + static_cast<int64_t>(li) * p.m;
    #pragma unroll 1
    for (int pass = 0; pass < BM / HR; ++pass)
    {
        __syncthreads();
        if (wm == pass)
            #pragma unroll
            for (int mi = 0; mi < MI; ++mi)
                #pragma unroll
                for (int n = 0; n < NI; ++n)
                {
                    float* row = f + (mi * 16 + g) * LD + wn * G::WN + 8 * n + 2 * t;
                    *reinterpret_cast<float2*>(row) = make_float2(value(mi, n, 0), value(mi, n, 1));
                    *reinterpret_cast<float2*>(row + 8 * LD) = make_float2(value(mi, n, 2), value(mi, n, 3));
                }
        __syncthreads();
        urtq_act_store<BN, HR, THR>(p, E, n0, m0 + pass * HR, re, f);
    }
}
#else  // PQX_HIP

// ---------------------------------------------------------------- the gfx1201 tile: 128 rows, 8 waves of 64 rows x BN / 4 columns
// 64 B per operand row and K step: 64 k of 8 bits (four 16-k WMMAs) or 128 k of 4 bits (four 32-k WMMAs). gfx12 wave32 fragments:
// A lane l = row l % 16, B lane l = column l % 16, both k half l / 16, 8 B; result lane l = column l % 16, rows 8 (l / 16) .. + 7.
// FP32 sums of a 256-column tile are 128 VGPRs. The integer modes also hold INT32 sums, so their tile has 128 columns.
template <int MODE>
struct UrtqActTile
{
    static constexpr int BM = 128, BN = urtq_act_is_int(MODE) ? 128 : 256, THR = kUrtqThreads, ROW = 64, WM = 64, WN = BN / 4, MI = 4, NI = WN / 16;
    static constexpr int A_BYTES = BM * ROW, B_BYTES = BN * ROW, LD = BN + 8, HR = BN > 128 ? 16 : 32, SMEM = 0;
};
template <int MODE> struct UrtqActAcc { typedef pqx_v8i T; };
template <> struct UrtqActAcc<kActFp8> { typedef pqx_v8f T; };

template <int MODE>
__device__ __forceinline__ typename UrtqActAcc<MODE>::T urtq_act_wmma(pqx_v2i a, pqx_v2i b, typename UrtqActAcc<MODE>::T c)
{
    if constexpr (MODE == kActFp8) return pqx_wmma_fp8(a, b, c);
    else if constexpr (MODE == kActInt8) return pqx_wmma_iu8(a, b, c);
    else return pqx_wmma_iu4(a, b, c);
}

template <int MODE>
__global__ __launch_bounds__(kUrtqThreads) void urtq_act_gemm(UrtqActParams p)
{
    using G = UrtqActTile<MODE>;
    constexpr bool INT = urtq_act_is_int(MODE), I4 = MODE == kActInt4;
    constexpr int BM = G::BM, BN = G::BN, ROW = G::ROW, MI = G::MI, NI = G::NI, LD = G::LD, HR = G::HR, NA = BM * 4 / G::THR, NW = BN * 4 / G::THR;
    __shared__ __align__(16) union { struct { uint8_t a[BM * ROW], b[BN * ROW]; } o; float s[HR * LD]; } lds;
    constexpr int GM = 1024 / BM;
    const int cols = p.tiles_n * kActTile / 128, grid_n = BN == 256 ? (cols + 1) / 2 : cols;      // 256 columns: two neighbour 128-column tiles
    const int grid_m = (p.m + BM - 1) / BM, bid = blockIdx.x, gb = GM * grid_n, first_m = bid / gb * GM, cur_gm = min(grid_m - first_m, GM);
    const int m0 = (first_m + bid % gb % cur_gm) * BM, tn = bid % gb / cur_gm * (BN / 128);
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5, wm = wave / 4, wn = wave % 4, c = lane & 15, kh = lane >> 4, ch = tid & 3, r_t = tid >> 2;
    const int rb = urtq_act_is4(MODE) ? p.ld / 2 : p.ld, steps = rb / ROW;
    // the two 128-column halves can belong to different leaves, thus to different su rows: one A operand serves a tile, so such a
    // tile is refused by the host, which gives every leaf an even number of 128-column tiles when BN is 256
    const int li = urtq_act_leaf_of_tile(p, tn);
    const UrtqLeaf L = urtq_act_leaf(p, li);
    const int n0 = (tn - L.group_begin) * kActTile;
    const int64_t a_first = static_cast<int64_t>(L.su_idx) * p.m;
    const uint8_t* ga = p.a + (a_first + m0) * rb;
    const uint8_t* gw = p.w + static_cast<int64_t>(tn) * kActTile * rb;
    uint4 va[NA], vb[NW];
    const auto fetch = [&](int j)
    {
        #pragma unroll
        for (int i = 0; i < NA; ++i)
        {
            const int r = r_t + G::THR / 4 * i;
            va[i] = make_uint4(0u, 0u, 0u, 0u);
            if (m0 + r < p.m) va[i] = *reinterpret_cast<const uint4*>(ga + static_cast<int64_t>(r) * rb + j * ROW + ch * 16);
        }
        #pragma unroll
        for (int i = 0; i < NW; ++i)
        {
            const int r = r_t + G::THR / 4 * i;
            vb[i] = make_uint4(0u, 0u, 0u, 0u);
            if (n0 + r < L.n) vb[i] = *reinterpret_cast<const uint4*>(gw + static_cast<int64_t>(r) * rb + j * ROW + ch * 16);
        }
    };
    const auto stage = [&]()                                           // the swizzle spreads the 16 rows of a WMMA over the LDS banks
    {
        #pragma unroll
        for (int i = 0; i < NA; ++i) { const int r = r_t + G::THR / 4 * i; *reinterpret_cast<uint4*>(lds.o.a + r * ROW + (ch ^ ((r >> 1) & 3)) * 16) = va[i]; }
        #pragma unroll
        for (int i = 0; i < NW; ++i) { const int r = r_t + G::THR / 4 * i; *reinterpret_cast<uint4*>(lds.o.b + r * ROW + (ch ^ ((r >> 1) & 3)) * 16) = vb[i]; }
    };
    typename UrtqActAcc<MODE>::T acc[MI][NI];
    pqx_v8f sum[INT ? MI : 1][INT ? NI : 1];
    #pragma unroll
    for (int i = 0; i < MI * NI; ++i)
        #pragma unroll
        for (int r = 0; r < 8; ++r) { acc[i / NI][i % NI][r] = 0; if constexpr (INT) sum[i / NI][i % NI][r] = 0.0f; }
    fetch(0); stage();
    __syncthreads();
    for (int j = 0; j < steps; ++j)
    {
        if (!I4 && j + 1 < steps) fetch(j + 1);                        // INT4: after the WMMAs, which need its 16 VGPRs
        pqx_sched_barrier();
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt)
        {
            const int off = (kt ^ ((c >> 1) & 3)) * 16 + 8 * kh + c * ROW;
            pqx_v2i fa[MI], fb[NI];
            #pragma unroll
            for (int i = 0; i < MI; ++i) fa[i] = *reinterpret_cast<const pqx_v2i*>(lds.o.a + (wm * G::WM + 16 * i) * ROW + off);
            #pragma unroll
            for (int i = 0; i < NI; ++i) fb[i] = *reinterpret_cast<const pqx_v2i*>(lds.o.b + (wn * G::WN + 16 * i) * ROW + off);
            pqx_sched_barrier();
            #pragma unroll
            for (int i = 0; i < MI; ++i)
                #pragma unroll
                for (int n = 0; n < NI; ++n) acc[i][n] = urtq_act_wmma<MODE>(fa[i], fb[n], acc[i][n]);
            pqx_sched_barrier();
        }
        if constexpr (INT)
        {
            constexpr int FS = I4 ? 1 : kActGroup / 64;                // K steps of a scale group
            if (j % FS == FS - 1 || j == steps - 1)
            {
                const float* sg = reinterpret_cast<const float*>(p.sa) + (static_cast<int64_t>(L.su_idx) * urtq_act_groups(p.ld) + j / FS) * urtq_act_rows_pad(p.m) + m0 + wm * G::WM + 8 * kh;
                #pragma unroll
                for (int i = 0; i < MI; ++i)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        const float f = sg[16 * i + r];
                        #pragma unroll
                        for (int n = 0; n < NI; ++n) { sum[i][n][r] += static_cast<float>(acc[i][n][r]) * f; acc[i][n][r] = 0; }
                        pqx_sched_barrier();
                    }
            }
        }
        if (I4 && j + 1 < steps) fetch(j + 1);
        __syncthreads();
        if (j + 1 < steps) { stage(); __syncthreads(); }
    }
    const int32_t* re = p.row_exp + static_cast<int64_t>(li) * p.m;
    #pragma unroll 1
    for (int pass = 0; pass < BM / HR; ++pass)
    {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < MI * 2; ++i)                               // rows 8 i .. 8 i + 7 of this wave row, in the lanes of k half i % 2
            if ((wm * G::WM + 8 * i) / HR == pass && kh == (i & 1))
                #pragma unroll
                for (int n = 0; n < NI; ++n)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                    {
                        float v;
                        if constexpr (INT) v = sum[i >> 1][n][r]; else v = acc[i >> 1][n][r];
                        lds.s[((8 * i) % HR + r) * LD + wn * G::WN + 16 * n + c] = v;
                    }
        __syncthreads();
        urtq_act_store<BN, HR, G::THR>(p, L, n0, m0 + pass * HR, re, lds.s);
    }
}
#endif  // PQX_HIP

// Exponent-safe fallback for INT8 / IU4 rows whose non-zero groups span > 2^108 (min_eg - er < -100):
// the host always launches it, and each thread returns after one read when *p.wide_flag == 0. A call without a wide row
// thus pays the flag clear, one launch and that read. The launch sequence does not depend on the data (CUDA graphs).
__global__ __launch_bounds__(kUrtqThreads) void urtq_act_wide_fixup(UrtqActParams p, int is_i4)
{
    if (*p.wide_flag == 0u) return;
    const bool i4 = is_i4 != 0;
    const int groups = urtq_act_groups(p.ld);
    const int64_t rows_pad = urtq_act_rows_pad(p.m);
    const int64_t row_bytes = i4 ? p.ld / 2 : p.ld;
    const int64_t total = static_cast<int64_t>(p.num_leaves) * p.m;
    const bool f32 = p.out_fmt == kUrtqOutF32, bf = p.out_fmt == kUrtqOutBF16;
    for (int64_t b = blockIdx.x; b < total; b += gridDim.x)
    {
        const int li = static_cast<int>(b / p.m), row = static_cast<int>(b % p.m);
        if (p.row_exp[static_cast<int64_t>(li) * p.m + row] != kActWideRow) continue;
        const UrtqLeaf L = urtq_act_leaf(p, li);
        const uint8_t* a_row = p.a + (static_cast<int64_t>(L.su_idx) * p.m + row) * row_bytes;
        const float* sa_base = reinterpret_cast<const float*>(p.sa) + static_cast<int64_t>(L.su_idx) * groups * rows_pad + row;
        const int16_t* se_base = p.sa_exp + static_cast<int64_t>(L.su_idx) * groups * rows_pad + row;
        for (int col = threadIdx.x; col < L.n; col += kUrtqThreads)
        {
            const uint8_t* w_row = p.w + (static_cast<int64_t>(L.group_begin) * kActTile + col) * row_bytes;
            double acc = 0.0;
            for (int g = 0; g < groups; ++g)
            {
                const float mant = sa_base[static_cast<int64_t>(g) * rows_pad];
                if (mant == 0.0f) continue;
                const int eg = static_cast<int>(se_base[static_cast<int64_t>(g) * rows_pad]);
                int32_t dot = 0;
                if (i4)
                {
                    const uint8_t* ag = a_row + g * (kActGroup / 2);
                    const uint8_t* wg = w_row + g * (kActGroup / 2);
                    for (int t = 0; t < kActGroup / 2; ++t)
                    {
                        const uint32_t av = ag[t], wv = wg[t];
                        const int32_t a0 = static_cast<int32_t>(av << 28) >> 28, a1 = static_cast<int32_t>(av << 24) >> 28;
                        const int32_t w0 = static_cast<int32_t>(wv << 28) >> 28, w1 = static_cast<int32_t>(wv << 24) >> 28;
                        dot += a0 * w0 + a1 * w1;
                    }
                }
                else
                {
                    const int8_t* ag = reinterpret_cast<const int8_t*>(a_row + g * kActGroup);
                    const int8_t* wg = reinterpret_cast<const int8_t*>(w_row + g * kActGroup);
                    for (int t = 0; t < kActGroup; ++t)
                        dot += static_cast<int32_t>(ag[t]) * static_cast<int32_t>(wg[t]);
                }
                if (dot != 0) acc += ldexp(static_cast<double>(dot) * static_cast<double>(mant), eg);
            }
            const float sv = urtq_h2f(L.sv[col], L.scale_bf16);
            int ae = 0;
            const float a_norm = acc == 0.0 ? static_cast<float>(acc) : static_cast<float>(frexp(acc, &ae));
            uint32_t z = f32 ? __float_as_uint(urtq_h16_elem_f32(a_norm, sv, ae)) : urtq_h16_elem_16(a_norm, sv, ae, bf);
            const int bc = L.col_offset + col;
            if (p.bias)
            {
                const float q = f32 ? pqx_bf16_fadd(__uint_as_float(z), static_cast<const float*>(p.bias)[bc])
                                    : pqx_bf16_fadd(urtq_h2f(static_cast<uint16_t>(z), bf), urtq_h2f(static_cast<const uint16_t*>(p.bias)[bc], bf));
                z = f32 ? __float_as_uint(q) : bf ? pqx_f32_to_bf16(q) : pqx_f32_to_f16(q);
            }
            const int64_t o = static_cast<int64_t>(row) * p.n_total + bc;
            if (f32) static_cast<float*>(p.out)[o] = __uint_as_float(z);
            else static_cast<uint16_t*>(p.out)[o] = static_cast<uint16_t>(z);
        }
    }
}
