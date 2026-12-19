#pragma once

// SPDX-License-Identifier: MIT
// Fused BF16 decode helpers of pqx_ext._C: the declarations that csrc/bindings.cpp binds, the host guards of the three
// entrypoints, and the scalar math that the kernels of csrc/pqx_bf16_fused.cu run. tools/test_csrc_guards.py compiles
// this file as it is with -DPQX_BF16_HOST_TEST -DPQX_COMPAT_HOST_TEST and a TORCH_CHECK stub (no torch, no device).
//
// Contract of one row x (K bf16 values, K a multiple of 128), in fp32 unless a step names fp64:
//   bf16_rescale_to_fp16  "off"    x_fp16 = fp16(x)
//                         "clamp"  x_fp16 = fp16(clamp(x, -65504, 65504))
//                         "auto"   (caller supplies suh_max = max(max_k suh_abs[k], 1), so 0 <= suh_abs[k] <= suh_max
//                                   whenever suh_max >= 1 is finite)
//                                  peak   = max(max_k |x[k]|, 1)
//                                  norm_k = (|x[k]| / peak) * (suh_abs[k] / suh_max)
//                                  bound  = max over 128-column blocks of (sum of the block's norms) * 2^-7 * fp32(sqrt(128))
//                                  ratio  = max(suh_max * max(max_k norm_k, bound), 1) / 49152
//                                  s      = max(fp64(peak) * fp64(ratio), 1)                  (fp64)
//                                  first  = fp32(sqrt(s)), second = fp32(s / fp64(first))    (fp64, then rounded)
//                                  x_fp16 = fp16((x / first) / second), scale = (first, second)
//   fp32_unscale_to_bf16_into     out = bf16(clamp((y * first) * second, -BF16_MAX, BF16_MAX)) with a scale, else bf16(y);
//                                 with a bias, out = bf16(fp32(out) + fp32(bias)).
// Each max and clamp keeps a NaN. Each fp32 operation gives the IEEE-754 result (round to nearest even, subnormals
// kept) on every denormal mode. --use_fast_math (-ftz=true) on CUDA and -fgpu-flush-denormals-to-zero on ROCm flush
// fp32 subnormals in the hardware, so a result that a flush can change is computed again in fp64 and rounded to fp32 by
// pqx_d2f_rn, which no denormal mode changes: an fp32 subnormal is an fp64 normal, and rounding an fp64 result of +, *
// or / to fp32 is innocuous double rounding (53 >= 2 * 24 + 2). Comparisons and conversions use integer operations,
// and no product is fused into an add. The device and the host test
// sum each 128-column block in one order: 8 columns per lane, then 16 lanes. A framework reduction can add in another
// order, so its bound, and with it a scale s > 1, can differ from this one in the last bits.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>

// ---- bf16 fused guards: host only and torch-free; tools/test_csrc_guards.py compiles these lines as they are.
enum class PqxBf16Mode { kAuto, kClamp, kOff };

constexpr int64_t kPqxBf16MaxLeaves = 4;
constexpr int64_t kPqxBf16MaxGemmDevices = 16;     // MAX_DEVICES of the per-device tables of exl3_gemm (exl3_devctx.cuh)
constexpr int64_t kPqxBf16GemmTileRowsMax = 128;   // the largest TILESIZE_M of the exl3_gemm shapes (exl3_kernel_map.cuh)

// exl3_gemm indexes its per-device tables by the device ordinal and does not check it
static inline void pqx_bf16_check_gemm_device(int64_t dev, const char* who)
{
    TORCH_CHECK(dev >= 0 && dev < kPqxBf16MaxGemmDevices, who, ": exl3_gemm supports device ordinals 0 to ",
                kPqxBf16MaxGemmDevices - 1, " (got ", dev, ")");
}

// The exl3_gemm kernels read suh and svh of every leaf: they rotate the input and the output unconditionally
static inline void pqx_bf16_check_rotations(size_t i, bool has_suh, bool has_svh, const char* who)
{
    TORCH_CHECK(has_suh, who, ": suhs[", i, "] is required (exl3_gemm reads the suh of every leaf)");
    TORCH_CHECK(has_svh, who, ": svhs[", i, "] is required (exl3_gemm reads the svh of every leaf)");
}

static inline int64_t pqx_imin(int64_t a, int64_t b) { return a < b ? a : b; }

static inline PqxBf16Mode pqx_bf16_mode(const std::string& mode, const char* who)
{
    TORCH_CHECK(mode == "auto" || mode == "clamp" || mode == "off", who,
                ": mode must be \"auto\", \"clamp\" or \"off\" (got \"", mode, "\")");
    return mode == "auto" ? PqxBf16Mode::kAuto : mode == "clamp" ? PqxBf16Mode::kClamp : PqxBf16Mode::kOff;
}

// x_bf16 is (M, K). The "auto" mode reads suh_abs and suh_max, and it alone writes a scale.
static inline void pqx_bf16_check_rescale(int64_t M, int64_t K, PqxBf16Mode mode, bool has_suh_abs, bool has_suh_max,
                                          bool has_out_scale, const char* who)
{
    TORCH_CHECK(M >= 0 && K > 0 && K % 128 == 0, who, ": x_bf16 must be (M, K) with K a positive multiple of 128 (got (",
                M, ", ", K, "))");
    TORCH_CHECK(mode != PqxBf16Mode::kAuto || (has_suh_abs && has_suh_max), who, ": mode \"auto\" needs suh_abs and suh_max");
    TORCH_CHECK(mode == PqxBf16Mode::kAuto || !has_out_scale, who,
                ": only mode \"auto\" writes a scale; give no scale buffer with mode \"clamp\" or \"off\"");
}

// y (M, y_cols) to out_bf16[:, col_offset : col_offset + n], n = width or y_cols. Returns n.
static inline int64_t pqx_bf16_check_unscale(int64_t y_rows, int64_t y_cols, bool y_half, bool has_scale, int64_t out_rows,
                                             int64_t out_cols, int64_t col_offset, bool has_width, int64_t width,
                                             bool has_bias, int64_t bias_len, const char* who)
{
    TORCH_CHECK(y_rows >= 0 && y_cols >= 0 && out_cols >= 0 && out_rows == y_rows, who,
                ": y and out_bf16 must have the same number of rows (got ", y_rows, " and ", out_rows, ")");
    TORCH_CHECK(!(y_half && has_scale), who, ": a float16 y takes no scale (the auto scale needs a float32 y)");
    const int64_t n = has_width ? width : y_cols;
    TORCH_CHECK(n > 0 && n <= y_cols, who, ": width must be in [1, y.size(1) = ", y_cols, "] (got ", n, ")");
    TORCH_CHECK(col_offset >= 0 && col_offset <= out_cols - n, who, ": col_offset + width must not pass out_bf16.size(1) = ",
                out_cols, " (got col_offset ", col_offset, ", width ", n, ")");
    TORCH_CHECK(!has_bias || bias_len == n, who, ": bias must have ", n, " entries (got ", bias_len, ")");
    return n;
}

// uint16_t words of one 16x16 trellis tile that exl3_gemm takes: 16 K for K = 1..8 bits, 16 K + 8 for 1.5, 2.5 and 3.5
// bits (mul1 only)
static inline bool pqx_bf16_tile_u16_ok(int64_t tile_u16, bool mul1)
{
    return (tile_u16 >= 16 && tile_u16 <= 128 && tile_u16 % 16 == 0) ||
           (mul1 && (tile_u16 == 24 || tile_u16 == 40 || tile_u16 == 56));
}

static inline void pqx_bf16_check_lists(size_t L, size_t n_suhs, size_t n_svhs, size_t n_widths, size_t n_flags, bool mcg,
                                        bool mul1, const char* who)
{
    TORCH_CHECK(L >= 1 && static_cast<int64_t>(L) <= kPqxBf16MaxLeaves, who, ": give 1 to ", kPqxBf16MaxLeaves,
                " trellises (got ", L, ")");
    TORCH_CHECK(n_suhs == L && n_svhs == L && n_widths == L && n_flags == L, who,
                ": suhs, svhs, widths and fp32_flags need one entry per trellis (", L, ")");
    TORCH_CHECK(!(mcg && mul1), who, ": mcg and mul1 are mutually exclusive");
}

// Leaf i has trellis shape shapes[i] = (K / 16, n_pad / 16, tile_u16) and writes widths[i] <= n_pad columns; the widths
// fill out_bf16.size(1) = out_cols. Every n_pad is a multiple of 128 at most INT_MAX, so the sum of at most
// kPqxBf16MaxLeaves widths cannot overflow. The kernels of exl3_gemm compute these offsets in int: trellis words,
// e.g. (k_tile * n_tiles + tile_n) * tile_u16, below the word count of the trellis; tiles_k * tiles_n * num_slices
// for slice endpoints and slot reductions (with TILESIZE_K >= 16, TILESIZE_N >= 128 and num_slices <= max_slices);
// M * K and M * n_pad; and TILESIZE_M * K and TILESIZE_M * n_pad for every row tile of the shape table.
// Writes n_pad[i]; returns the largest n_pad.
static inline int64_t pqx_bf16_check_leaves(int64_t M, int64_t K, const int64_t (*shapes)[3], const int64_t* widths,
                                            size_t L, int64_t out_cols, bool mul1, int64_t max_slices, int64_t* n_pad,
                                            const char* who)
{
    const int64_t int_max = std::numeric_limits<int>::max();
    TORCH_CHECK(max_slices >= 1 && max_slices <= int_max, who, ": max_slices must be in [1, INT_MAX] (got ",
                max_slices, ")");
    int64_t sum = 0, max_n_pad = 0;
    for (size_t i = 0; i < L; ++i)
    {
        TORCH_CHECK(shapes[i][0] == K / 16, who, ": trellises[", i, "].size(0) must be K / 16 = ", K / 16, " (got ",
                    shapes[i][0], ")");
        TORCH_CHECK(shapes[i][1] > 0 && shapes[i][1] <= int_max / 16 && shapes[i][1] % 8 == 0, who, ": trellises[", i,
                    "].size(1) * 16 (n_pad) must be a positive multiple of 128 that fits int (got size(1) ", shapes[i][1], ")");
        TORCH_CHECK(pqx_bf16_tile_u16_ok(shapes[i][2], mul1), who, ": trellises[", i, "].size(2) = ", shapes[i][2],
                    " is not a tile of 1 to 8 bits, or of 1.5, 2.5 or 3.5 bits with mul1");
        TORCH_CHECK(shapes[i][0] <= int_max / shapes[i][2] / shapes[i][1], who, ": trellises[", i, "] of shape (",
                    shapes[i][0], ", ", shapes[i][1], ", ", shapes[i][2], ") has more than INT_MAX words, which exl3_gemm "
                    "indexes in int");
        const int64_t tiles_n_min = shapes[i][1] / 8;
        TORCH_CHECK(shapes[i][0] <= int_max / max_slices / tiles_n_min, who, ": trellises[", i, "] tile grid (",
                    shapes[i][0], ", ", tiles_n_min, ") * ", max_slices, " slices exceeds INT_MAX, which exl3_gemm "
                    "indexes in int");
        n_pad[i] = shapes[i][1] * 16;
        TORCH_CHECK(widths[i] > 0 && widths[i] <= n_pad[i], who, ": widths[", i, "] must be in [1, n_pad = ", n_pad[i],
                    "] (got ", widths[i], ")");
        sum += widths[i];
        max_n_pad = n_pad[i] > max_n_pad ? n_pad[i] : max_n_pad;
    }
    TORCH_CHECK(sum == out_cols, who, ": out_bf16.size(1) = ", out_cols, " must be the sum of the widths (", sum, ")");
    TORCH_CHECK(M >= 0 && K > 0 && K <= int_max && M <= int_max / K && M <= int_max / max_n_pad, who,
                ": M * K and M * n_pad must fit int (got M ", M, ", K ", K, ", n_pad ", max_n_pad, ")");
    TORCH_CHECK(K <= int_max / kPqxBf16GemmTileRowsMax && max_n_pad <= int_max / kPqxBf16GemmTileRowsMax, who,
                ": ", kPqxBf16GemmTileRowsMax, " * K and ", kPqxBf16GemmTileRowsMax, " * n_pad must fit int (got K ", K,
                ", n_pad ", max_n_pad, ")");
    return max_n_pad;
}

// c_buf holds the (M, n_pad) GEMM output of each leaf in turn: float32 when any leaf has an fp32 output (mode "auto", or
// an fp32 flag), else float32 or float16. M * max_n_pad <= INT_MAX after pqx_bf16_check_leaves.
static inline void pqx_bf16_check_c_buf(bool c_float, int64_t c_bytes, bool any_fp32, int64_t M, int64_t max_n_pad,
                                        const char* who)
{
    TORCH_CHECK(c_float || !any_fp32, who, ": c_buf must be float32 when a leaf has an fp32 output");
    const int64_t need = M * max_n_pad * (any_fp32 ? 4 : 2);
    TORCH_CHECK(c_bytes >= need, who, ": c_buf holds ", c_bytes, " bytes; ", need, " are needed");
}

struct PqxBf16Span { uintptr_t lo, hi; const char* name; };   // the bytes [lo, hi) of one tensor

// The bytes of numel elements of elem bytes at addr, offset elements into a storage of cap bytes: in the storage, not
// wrapping, and non-null and aligned to align when not empty
static inline PqxBf16Span pqx_bf16_bytes(uintptr_t addr, int64_t numel, int64_t elem, int64_t offset, uint64_t cap,
                                         uintptr_t align, const char* who, const char* name)
{
    TORCH_CHECK(numel >= 0 && elem > 0 && offset >= 0, who, ": ", name, " has a negative size or offset");
    const uint64_t n = static_cast<uint64_t>(numel), e = static_cast<uint64_t>(elem), off = static_cast<uint64_t>(offset);
    constexpr uint64_t u64_max = std::numeric_limits<uint64_t>::max();
    TORCH_CHECK(n <= u64_max / e && off <= u64_max / e, who, ": ", name, " byte size overflows");
    const uint64_t bytes = n * e, off_b = off * e;
    TORCH_CHECK(bytes <= cap && off_b <= cap - bytes, who, ": ", name, " exceeds its storage");
    TORCH_CHECK(bytes == 0 || (addr != 0 && addr % align == 0), who, ": ", name, " must be non-null and ", align,
                "-byte aligned");
    TORCH_CHECK(bytes <= std::numeric_limits<uintptr_t>::max() - addr, who, ": ", name, " address range wraps");
    return { addr, addr + static_cast<uintptr_t>(bytes), name };
}

// The written tensors must not overlap each other or a tensor that the call reads; an empty tensor overlaps nothing
static inline void pqx_bf16_check_disjoint(const PqxBf16Span* written, size_t n_written, const PqxBf16Span* read,
                                           size_t n_read, const char* who)
{
    const auto meet = [] (const PqxBf16Span& a, const PqxBf16Span& b)
    {
        return a.lo < a.hi && b.lo < b.hi && a.lo < b.hi && b.lo < a.hi;
    };
    for (size_t i = 0; i < n_written; ++i)
    {
        for (size_t j = i + 1; j < n_written; ++j)
            TORCH_CHECK(!meet(written[i], written[j]), who, ": ", written[i].name, " and ", written[j].name, " overlap");
        for (size_t k = 0; k < n_read; ++k)
            TORCH_CHECK(!meet(written[i], read[k]), who, ": ", written[i].name, " overlaps the input ", read[k].name);
    }
}

// ROCm: exl3_gemm takes M = 1..8 through the vendored multirow GEMV, whose rotation kernel writes one parameter block per
// device that its GEMV kernel reads (exl3_mgemm uses the same block; rdna_moe has its own). Other M use the grid barrier
// and the locks of the device. pqx_bf16_ordered runs the launches of one pqx_multi_gemv_bf16 call under the order of
// its device; the caller holds the mutex of the device. The transitions:
//   cold     needs 32-lane waves, refuses a capturing stream, and allocates and verifies slot 0 (prewarm);
//   eager    waits for the tail of the previous eager call if that call used another stream, pre-creates the tail event
//            before any kernel launches, runs prewarm (if cold) and launch, then records its tail, also when prewarm or
//            launch throws; if recording fails, the device is marked faulted and further launches are refused; a
//            completed call makes the device warm;
//   capture  (warm and unfaulted only) no external wait or record: graph replay bypasses this order, so the caller
//            orders replays (including across streams within a multistream graph).
// ops: warp_size(), capturing(stream), prewarm(stream), new_event(), wait(stream, event), record(event, stream).
template <class Stream, class Event>
struct PqxBf16DeviceOrder
{
    bool warm = false, has_event = false, has_tail = false, faulted = false;
    Stream tail_stream{};
    Event tail{};
};

template <class Stream, class Event, class Ops, class Launch>
static inline void pqx_bf16_ordered(PqxBf16DeviceOrder<Stream, Event>& s, Stream stream, Ops& ops, int64_t dev,
                                    const char* who, Launch&& launch)
{
    TORCH_CHECK(!s.faulted, who, ": a previous ROCm ordering event record failed on device ", dev,
                "; refusing further launches without a verified ordering point");
    const bool capturing = ops.capturing(stream);
    if (!s.warm)
    {
        const int warp = ops.warp_size();
        TORCH_CHECK(warp == 32, who, ": the ROCm kernels of exl3_gemm need 32-lane waves; device ", dev, " has warpSize ",
                    warp);
        TORCH_CHECK(!capturing, who, ": the first call on device ", dev, " allocates the exl3_gemm parameter block; run ",
                    "pqx_multi_gemv_bf16 once outside graph capture first");
    }
    if (capturing)
        return launch();
    if (s.has_tail && s.tail_stream != stream)
        ops.wait(stream, s.tail);
    if (!s.has_event)
    {
        s.tail = ops.new_event();
        s.has_event = true;
    }
    const auto record = [&]
    {
        s.faulted = true;
        s.has_tail = false;
        ops.record(s.tail, stream);
        s.tail_stream = stream;
        s.has_tail = true;
        s.faulted = false;
    };
    try
    {
        if (!s.warm)
            ops.prewarm(stream);
        launch();
    }
    catch (...)
    {
        record();
        throw;
    }
    record();
    s.warm = true;
}
// ---- end of bf16 fused guards

#if !defined(PQX_BF16_HOST_TEST)
#include <tuple>
#include <vector>
#include <ATen/Tensor.h>

// x_bf16 (M, K) -> (x_fp16 (M, K) float16, scale (M, 2) float32 for mode "auto", else None). The rescale and the unscale
// below never synchronize and allocate only the outputs that the caller does not give.
std::tuple<at::Tensor, c10::optional<at::Tensor>> bf16_rescale_to_fp16(
    const at::Tensor& x_bf16,
    const c10::optional<at::Tensor>& suh_abs,
    const c10::optional<at::Tensor>& suh_max,
    const std::string& mode,
    const c10::optional<at::Tensor>& out_fp16,
    const c10::optional<at::Tensor>& out_scale);

// y (M, y_cols) float32 or float16 -> out_bf16[:, col_offset : col_offset + n] with the scale and the bias
void fp32_unscale_to_bf16_into(
    const at::Tensor& y,
    const c10::optional<at::Tensor>& scale,
    at::Tensor& out_bf16,
    int64_t col_offset,
    const c10::optional<at::Tensor>& bias,
    const c10::optional<int64_t>& width);

// out_bf16 = [leaf 0 | leaf 1 | ...] (+ bias): one rescale, then exl3_gemm and the unscale of each leaf. Every leaf needs
// its suh and svh. With every scratch buffer given, the call allocates nothing and does not synchronize on the warm path
// only: the first exl3_gemm call of a device or a shape sets up the device context, tunes the shape with host
// synchronization and, on ROCm, allocates the parameter block of the device (pqx_bf16_ordered).
void pqx_multi_gemv_bf16(
    const at::Tensor& x_bf16,
    const std::vector<at::Tensor>& trellises,
    const std::vector<c10::optional<at::Tensor>>& suhs,
    const std::vector<c10::optional<at::Tensor>>& svhs,
    const std::vector<int64_t>& widths,
    const std::vector<bool>& fp32_flags,
    at::Tensor& out_bf16,
    const c10::optional<at::Tensor>& suh_abs,
    const c10::optional<at::Tensor>& suh_max,
    const std::string& mode,
    const c10::optional<at::Tensor>& bias,
    bool mcg,
    bool mul1,
    const c10::optional<at::Tensor>& x_fp16_buf,
    const c10::optional<at::Tensor>& a_had_buf,
    const c10::optional<at::Tensor>& scale_buf,
    const c10::optional<at::Tensor>& c_buf);
#endif

// ---- bf16 fused math: device code, and host code in the test
#if defined(__CUDACC__) || defined(__HIP__) || defined(__HIPCC__) || defined(PQX_BF16_HOST_TEST)
#if defined(PQX_BF16_HOST_TEST) && !defined(PQX_COMPAT_HOST_TEST)
    #error "PQX_BF16_HOST_TEST needs PQX_COMPAT_HOST_TEST (the host forms of csrc/pqx_compat.cuh)"
#endif
#include "pqx_compat.cuh"

#if defined(PQX_BF16_HOST_TEST)
    #define PQX_BF16_FN inline
    #define PQX_BF16_PTX 0
#else
    #define PQX_BF16_FN __device__ __forceinline__
    #define PQX_BF16_PTX PQX_NATIVE_PTX
#endif

// No fp32 or fp64 product below is fused into an add. CUDA: the _rn intrinsics, which nvcc never contracts and which
// stay correctly rounded under --use_fast_math. HIP and host: the operators, with contraction off (clang divides fp32
// correctly rounded by default for HIP; g++ contracts nothing in ISO C++ mode).
#if defined(__clang__) && defined(__HIP__)
#pragma clang fp contract(off)
#endif

constexpr int kPqxBf16Lanes = 16;      // lanes that sum one 128-column block of the auto bound
constexpr int kPqxBf16LaneCols = 8;    // columns that one lane sums

PQX_BF16_FN uint32_t pqx_bf16_fbits(float f)
{
#if PQX_BF16_PTX
    return __float_as_uint(f);
#else
    uint32_t u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return u;
#endif
}

PQX_BF16_FN float pqx_bf16_ffrom(uint32_t u)
{
#if PQX_BF16_PTX
    return __uint_as_float(u);
#else
    float f;
    __builtin_memcpy(&f, &u, sizeof(f));
    return f;
#endif
}

PQX_BF16_FN uint64_t pqx_bf16_dbits(double d)
{
#if PQX_BF16_PTX
    return static_cast<uint64_t>(__double_as_longlong(d));
#else
    uint64_t u;
    __builtin_memcpy(&u, &d, sizeof(u));
    return u;
#endif
}

PQX_BF16_FN double pqx_bf16_dfrom(uint64_t u)
{
#if PQX_BF16_PTX
    return __longlong_as_double(static_cast<long long>(u));
#else
    double d;
    __builtin_memcpy(&d, &u, sizeof(d));
    return d;
#endif
}

// The hardware operations, round to nearest even. The fp32 ones flush subnormals on a device that is built to.
PQX_BF16_FN float pqx_bf16_fmul_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fmul_rn(a, b);
#else
    return a * b;
#endif
}

PQX_BF16_FN float pqx_bf16_fdiv_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fdiv_rn(a, b);
#else
    return a / b;
#endif
}

PQX_BF16_FN float pqx_bf16_fadd_hw(float a, float b)
{
#if PQX_BF16_PTX
    return __fadd_rn(a, b);
#else
    return a + b;
#endif
}

PQX_BF16_FN double pqx_bf16_dmul_hw(double a, double b)
{
#if PQX_BF16_PTX
    return __dmul_rn(a, b);
#else
    return a * b;
#endif
}

PQX_BF16_FN double pqx_bf16_ddiv_hw(double a, double b)
{
#if PQX_BF16_PTX
    return __ddiv_rn(a, b);
#else
    return a / b;
#endif
}

PQX_BF16_FN double pqx_bf16_dadd_hw(double a, double b)
{
#if PQX_BF16_PTX
    return __dadd_rn(a, b);
#else
    return a + b;
#endif
}

PQX_BF16_FN double pqx_bf16_dsqrt_hw(double a)
{
#if PQX_BF16_PTX
    return __dsqrt_rn(a);
#else
    return __builtin_sqrt(a);
#endif
}

PQX_BF16_FN float pqx_bf16_d2f(double d)
{
#if defined(PQX_BF16_HOST_TEST)
    return pqx_d2f_rn_ref(d);
#else
    return pqx_d2f_rn(d);
#endif
}

PQX_BF16_FN bool pqx_bf16_fnan(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
PQX_BF16_FN bool pqx_bf16_finf(uint32_t u) { return (u & 0x7FFFFFFFu) == 0x7F800000u; }
PQX_BF16_FN bool pqx_bf16_fzero(uint32_t u) { return (u & 0x7FFFFFFFu) == 0u; }
// Zero, normal, Inf or NaN: an fp32 input that no flush of subnormals changes
PQX_BF16_FN bool pqx_bf16_flush_proof(uint32_t u) { return (u & 0x7F800000u) != 0u || (u & 0x007FFFFFu) == 0u; }
// Inf, NaN or |v| >= 2^-125: an fp32 result that no flush of subnormals made or changed
PQX_BF16_FN bool pqx_bf16_flush_clear(uint32_t u) { return (u & 0x7F800000u) >= 0x01000000u; }

// fp32 -> fp64, exact, with no fp32 operation: an fp32 subnormal m * 2^-149 is an fp64 normal
PQX_BF16_FN double pqx_bf16_f2d(float f)
{
    const uint32_t u = pqx_bf16_fbits(f), e = (u >> 23) & 0xFFu, m = u & 0x007FFFFFu;
    const uint64_t sign = static_cast<uint64_t>(u >> 31) << 63;
    if (e == 0u)
        return pqx_bf16_dfrom(sign | pqx_bf16_dbits(pqx_bf16_dmul_hw(static_cast<double>(m),
                                                                     pqx_bf16_dfrom(0x36A0000000000000ull))));   // 2^-149
    const uint64_t de = e == 0xFFu ? 0x7FFull : static_cast<uint64_t>(e) + 896u;   // Inf and NaN, or 1023 - 127 more
    return pqx_bf16_dfrom(sign | (de << 52) | (static_cast<uint64_t>(m) << 29));
}

// a * b, a / b and a + b in fp32 as IEEE-754 gives them, subnormals kept, on every denormal mode
PQX_BF16_FN float pqx_bf16_fmul(float a, float b)
{
    const float p = pqx_bf16_fmul_hw(a, b);
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_flush_proof(ua) && pqx_bf16_flush_proof(ub) &&
        (pqx_bf16_flush_clear(pqx_bf16_fbits(p)) || pqx_bf16_fzero(ua) || pqx_bf16_fzero(ub)))
        return p;
    return pqx_bf16_d2f(pqx_bf16_dmul_hw(pqx_bf16_f2d(a), pqx_bf16_f2d(b)));   // the product is exact in fp64
}

PQX_BF16_FN float pqx_bf16_fdiv(float a, float b)
{
    const float q = pqx_bf16_fdiv_hw(a, b);
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_flush_proof(ua) && pqx_bf16_flush_proof(ub) &&
        (pqx_bf16_flush_clear(pqx_bf16_fbits(q)) || pqx_bf16_fzero(ua) || pqx_bf16_finf(ub)))
        return q;
    return pqx_bf16_d2f(pqx_bf16_ddiv_hw(pqx_bf16_f2d(a), pqx_bf16_f2d(b)));
}

PQX_BF16_FN float pqx_bf16_fadd(float a, float b)
{
    const float s = pqx_bf16_fadd_hw(a, b);
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_flush_proof(ua) && pqx_bf16_flush_proof(ub) &&
        (pqx_bf16_flush_clear(pqx_bf16_fbits(s)) || (pqx_bf16_fzero(ua) && pqx_bf16_fzero(ub)) || (ua ^ ub) == 0x80000000u))
        return s;
    return pqx_bf16_d2f(pqx_bf16_dadd_hw(pqx_bf16_f2d(a), pqx_bf16_f2d(b)));
}

// a < b for fp32 bit patterns that are not NaN, with -0 == +0
PQX_BF16_FN bool pqx_bf16_flt(uint32_t a, uint32_t b)
{
    const int32_t ka = (a >> 31) ? -static_cast<int32_t>(a & 0x7FFFFFFFu) : static_cast<int32_t>(a);
    const int32_t kb = (b >> 31) ? -static_cast<int32_t>(b & 0x7FFFFFFFu) : static_cast<int32_t>(b);
    return ka < kb;
}

// The larger of a and b, or the NaN of either (torch.maximum)
PQX_BF16_FN float pqx_fmax_nan(float a, float b)
{
    const uint32_t ua = pqx_bf16_fbits(a), ub = pqx_bf16_fbits(b);
    if (pqx_bf16_fnan(ua))
        return a;
    if (pqx_bf16_fnan(ub))
        return b;
    return pqx_bf16_flt(ua, ub) ? b : a;
}

// clamp(v, lo, hi) that keeps a NaN v (torch.clamp); lo <= hi, neither NaN
PQX_BF16_FN float pqx_fclamp_nan(float v, float lo, float hi)
{
    const uint32_t u = pqx_bf16_fbits(v);
    if (pqx_bf16_fnan(u))
        return v;
    if (pqx_bf16_flt(u, pqx_bf16_fbits(lo)))
        return lo;
    return pqx_bf16_flt(pqx_bf16_fbits(hi), u) ? hi : v;
}

PQX_BF16_FN double pqx_bf16_dclamp_min_nan(double v, double lo)
{
    const bool nan = (pqx_bf16_dbits(v) & 0x7FFFFFFFFFFFFFFFull) > 0x7FF0000000000000ull;
    return nan || !(v < lo) ? v : lo;
}

PQX_BF16_FN uint32_t pqx_bf16_umax(uint32_t a, uint32_t b) { return a < b ? b : a; }

PQX_BF16_FN float pqx_bf16_to_f32(uint16_t h) { return pqx_bf16_ffrom(static_cast<uint32_t>(h) << 16); }

// fp32 -> bf16, round to nearest even; a NaN gives 0x7FC0 (as c10::BFloat16)
PQX_BF16_FN uint16_t pqx_f32_to_bf16(float f)
{
    const uint32_t u = pqx_bf16_fbits(f);
    if (pqx_bf16_fnan(u))
        return 0x7FC0u;
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

// fp32 -> fp16, round to nearest even, subnormals kept, overflow to Inf; a NaN gives sign | 0x7E00
PQX_BF16_FN uint16_t pqx_f32_to_f16(float f)
{
    const uint32_t u = pqx_bf16_fbits(f), a = u & 0x7FFFFFFFu, sign = (u >> 16) & 0x8000u;
    uint32_t h;
    if (a > 0x7F800000u)
        h = 0x7E00u;
    else if (a >= 0x477FF000u)                              // 65520 and up round to Inf
        h = 0x7C00u;
    else if (a >= 0x38800000u)                              // 2^-14 and up: an fp16 normal
    {
        const uint32_t r = a - 0x38000000u;                 // the exponent bias 127 made 15
        h = (r + 0x0FFFu + ((r >> 13) & 1u)) >> 13;
    }
    else if (a <= 0x33000000u)                              // 2^-25 and below round to 0 (2^-25 is a tie, 0 is even)
        h = 0u;
    else                                                    // an fp16 subnormal, in units of 2^-24
    {
        const uint32_t shift = 126u - (a >> 23), m = (a & 0x007FFFFFu) | 0x00800000u;   // shift 14 to 24
        const uint32_t q = m >> shift, rem = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        h = q + ((rem > half || (rem == half && (q & 1u))) ? 1u : 0u);
    }
    return static_cast<uint16_t>(sign | h);
}

// fp16 -> fp32, exact
PQX_BF16_FN float pqx_f16_to_f32(uint16_t h)
{
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
    if (e == 0x1Fu)
        return pqx_bf16_ffrom(sign | 0x7F800000u | (m << 13));
    if (e != 0u)
        return pqx_bf16_ffrom(sign | ((e + 112u) << 23) | (m << 13));
    if (m == 0u)
        return pqx_bf16_ffrom(sign);
    return pqx_bf16_ffrom(sign | (pqx_bf16_fbits(static_cast<float>(m)) - (24u << 23)));   // m * 2^-24, an fp32 normal
}

PQX_BF16_FN uint16_t pqx_bf16_to_f16_off(uint16_t x) { return pqx_f32_to_f16(pqx_bf16_to_f32(x)); }

PQX_BF16_FN uint16_t pqx_bf16_to_f16_clamp(uint16_t x)
{
    return pqx_f32_to_f16(pqx_fclamp_nan(pqx_bf16_to_f32(x), -65504.0f, 65504.0f));
}

// "auto", one row. Closed-form sufficient condition for s == 1.0 (first == 1.0f, second == 1.0f) under the "auto"
// contract (0 <= suh_abs[k] <= suh_max when suh_max >= 1 is finite):
//   peak * ratio <= max(peak, amax * suh_max * sqrt(128) * (1 + 30 * 2^-24)) / 49152.0
// With abs_bits_max < 0x7F80 (finite x), suh_max finite >= 1.0f, and amax * suh_max <= 4344.0f (0x4587C000u < 49152 /
// sqrt(128) = 4344.464...), both peak <= 4344 < 49152 and peak * ratio < 0.9999 < 1.0, so s == 1.0 is bit-exact.
PQX_BF16_FN bool pqx_bf16_auto_is_unit_scale(uint32_t abs_bits_max, float suh_max)
{
    const uint32_t us = pqx_bf16_fbits(suh_max);
    if (abs_bits_max >= 0x7F80u)
        return false;
    if ((us & 0x80000000u) != 0u || us < 0x3F800000u || us >= 0x7F800000u)
        return false;
    const float amax = pqx_bf16_ffrom(abs_bits_max << 16);
    return pqx_bf16_fbits(pqx_bf16_fmul(amax, suh_max)) <= 0x4587C000u;
}

// "auto", one row. peak from the largest |x| bits (x & 0x7FFF, NaN above Inf): max(max_k |x[k]|, 1)
PQX_BF16_FN float pqx_bf16_peak(uint32_t abs_bits_max)
{
    return pqx_fclamp_nan(pqx_bf16_ffrom(abs_bits_max << 16), 1.0f, pqx_bf16_ffrom(0x7F800000u));
}

// The kPqxBf16LaneCols norms of columns k0, k0 + 1, ...: returns their sum in column order; folds their max into top
PQX_BF16_FN float pqx_bf16_lane_sum(const uint16_t* x, const float* suh_abs, int64_t k0, float peak, float suh_max,
                                    float& top)
{
    float sum = 0.0f;
    for (int i = 0; i < kPqxBf16LaneCols; ++i)
    {
        const float ax = pqx_bf16_ffrom(static_cast<uint32_t>(x[k0 + i] & 0x7FFFu) << 16);
        const float norm = pqx_bf16_fmul(pqx_bf16_fdiv(ax, peak), pqx_bf16_fdiv(suh_abs[k0 + i], suh_max));
        top = pqx_fmax_nan(top, norm);
        sum = i ? pqx_bf16_fadd(sum, norm) : norm;
    }
    return sum;
}

// The bound of one block from its kPqxBf16Lanes lane sums: (their sum in lane order) * 2^-7 * fp32(sqrt(128))
PQX_BF16_FN float pqx_bf16_block_bound(const float* lane_sums)
{
    float sum = lane_sums[0];
    for (int j = 1; j < kPqxBf16Lanes; ++j)
        sum = pqx_bf16_fadd(sum, lane_sums[j]);
    return pqx_bf16_fmul(pqx_bf16_fmul(sum, 0.0078125f), pqx_bf16_ffrom(0x413504F3u));
}

// first and second of one row from peak, suh_max and top = max(max_k norm_k, bound)
PQX_BF16_FN void pqx_bf16_row_scale(float peak, float suh_max, float top, float& first, float& second)
{
    const float t = pqx_fclamp_nan(pqx_bf16_fmul(suh_max, top), 1.0f, pqx_bf16_ffrom(0x7F800000u));
    const float ratio = pqx_bf16_fdiv(t, 49152.0f);
    const double s = pqx_bf16_dclamp_min_nan(pqx_bf16_dmul_hw(pqx_bf16_f2d(peak), pqx_bf16_f2d(ratio)), 1.0);
    first = pqx_bf16_d2f(pqx_bf16_dsqrt_hw(s));
    second = pqx_bf16_d2f(pqx_bf16_ddiv_hw(s, pqx_bf16_f2d(first)));
}

// fp16((x / first) / second): two divisions, as first * second can pass FLT_MAX
PQX_BF16_FN uint16_t pqx_bf16_rescale_one(uint16_t x, float first, float second)
{
    return pqx_f32_to_f16(pqx_bf16_fdiv(pqx_bf16_fdiv(pqx_bf16_to_f32(x), first), second));
}

// One output: bf16(clamp((y * first) * second, -BF16_MAX, BF16_MAX)) when scaled, else bf16(y); then the bias
PQX_BF16_FN uint16_t pqx_bf16_unscale_one(float y, bool scaled, float first, float second, bool biased, uint16_t bias)
{
    const float v = scaled ? pqx_fclamp_nan(pqx_bf16_fmul(pqx_bf16_fmul(y, first), second), pqx_bf16_ffrom(0xFF7F0000u),
                                            pqx_bf16_ffrom(0x7F7F0000u))
                           : y;
    const uint16_t out = pqx_f32_to_bf16(v);
    return biased ? pqx_f32_to_bf16(pqx_bf16_fadd(pqx_bf16_to_f32(out), pqx_bf16_to_f32(bias))) : out;
}
#endif
