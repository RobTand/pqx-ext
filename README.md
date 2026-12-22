# pqx-ext

`pqx_ext` 0.3.0 is the standalone CUDA and ROCm native extension of PQX v1.0.
It has the serving kernels of UTQ1 (`utq1_cubic`, a cubic trellis codec with 14 rates
from 1 to 8 bits), the kernels of native FP8 E4M3 weights, and the UTQ1 encoder.
It also has the `mul1_ring` and n-gram sidecar kernels of PQX checkpoints and the
kernels of the legacy trellis formats. At run time it needs only PyTorch.

## Install

- **NVIDIA CUDA (`cu130`, Linux `x86_64` / `aarch64`):**
  ```bash
  pip install pqx-ext
  ```
- **AMD ROCm (RDNA 3 / 3.5 / 4, `rocm71`, Linux `x86_64`):**
  ```bash
  pip install pqx-ext --extra-index-url https://prismaquant.com/whl/rocm71
  ```

## Modules

### PQX v1.0

| Module | Contents |
|---|---|
| `pqx_ext._utq` | UTQ1 serving ABI v1: `UTQ1_ABI_VERSION`, `utq1_target`, `Utq1LinearPlan`, `Utq1MoePlan`. A prefill activation can be BF16, FP8 E4M3, INT8, NVFP4 or IU4 |
| `pqx_ext._native_fp` | Native FP8 E4M3 weights with channel or 128 x 128 block scales, used through `pqx_ext.native_fp`: `native_fp_linear`, `native_fp_dequant`, `NativeFpMoePlan`, `native_fp_capabilities`. It has no FP4 weight format |
| `pqx_ext._utq_encode` | UTQ1 encoder, imported only through `pqx_ext.encode` (vLLM does not load it). CUDA: `sm_120` and `sm_121a` only; other CUDA devices are refused |

### Ring sidecars and legacy trellis formats

| Module | Contents |
|---|---|
| `pqx_ext._C` | The `mul1_ring` and n-gram sidecars of PQX checkpoints, and the fused BF16 helpers. For the legacy trellis formats: dense GEMM and GEMV, INT8 prefill (`HAS_INT8_PREFILL`), Hadamard, reconstruct, `reconstruct_slice`, uniform-K MoE (on ROCm also `rdna_moe`) |
| `pqx_ext._optionb` | Legacy `mul1` mixed-K MoE decode: `OptionBMoePlan` (alias `MixedRateMoEPlan`) and `is_valid_k2` |
| `pqx_ext._ext_rates` | Legacy extended half rates: `ExtRatesPlan` and `is_serving_k2` (`gemv`, `mma`, `reconstruct`) |

`import pqx_ext` re-exports the public names of `_utq`, `native_fp`, `_C`, `_optionb` and `_ext_rates`. It also
adds `pqx_ext.info()`, which returns the build facts of each module, and
`pqx_ext.recommend_moe_backend(is_mixed_k)` for the legacy formats. That function returns
`"optionb"` for mixed per-expert K. For uniform K, it returns `"stock_coop"`
on CUDA and `"rdna_moe"` on ROCm. It refuses an argument that is not a `bool`.

Rules of the legacy modules:

- `ExtRatesPlan.mma` is CUDA only. It refuses on HIP.
- An `ExtRatesPlan` with `max_rows=0`, or with `k2` 3, 5 or 7, is
  reconstruct-only. It has no scratch, and `gemv` and `mma` refuse.
- The serving plans of one `(device, stream)` share one scratch buffer (the
  per-thread default stream sentinel is refused). Its size is that of the
  largest plan, and it is freed with the last plan that uses it. Before CUDA
  graph capture, construct each plan, or run `gemv` or `mma`, on the capture
  stream. Under capture, a stream with no scratch or with a smaller one is
  refused; no device buffer is allocated. A captured graph keeps the buffer
  address. Before a larger plan grows the buffer or the last plan that uses
  it is freed, wait for any in-flight replay of a graph captured on that
  stream (including on another stream) to finish, and capture the graph
  again after growth. Graphs captured on one stream share its buffer
  wherever they replay. Do not replay two of them, or one of them and eager
  calls on that stream, at the same time.
- `OptionBMoePlan` with `act="swiglu_softcap"` needs `act_limit` and
  `act_limit2` of at least `FLT_MIN` after conversion to fp32.
- On ROCm, `OptionBMoePlan` emulates MMA on wave32 RDNA (`gfx10xx` to `gfx12xx`).
- `reconstruct_slice` checks the dtype, shape, device, contiguity, storage
  bounds, alignment and overlap of its inputs. It accepts the strict rates
  `1` to `8`, and `1.5`, `2.5` and `3.5` with `mul1`.
- On ROCm only, `pqx_ext._C` also has `rdna_moe`, `rdna_moe_fits` and
  `rdna_moe_prewarm`. A CUDA build does not export them. `rdna_moe` is the
  fused MoE decode for `bsz * top_k <= 64`, with scratch that the caller
  owns. It checks the device, dtype, shape, layout, storage bounds,
  alignment and overlap of its tensors, and its rates, activation limits
  and expert range. `rdna_moe_fits(S, Hi, I, Ho, K_gu, cb_gu, K_d, cb_d,
  gated=True)` tells if a shape and rate are in the kernel bounds. The half
  rates (`K` 17 to 19, `cb` 2) need `EXL3_ROCM_HALF_GEMV` on (the default).
  With `min_expert < 0`, each `sel` value must be in `[0, E)`; the kernels
  do not check it. Like `exl3_moe_coop`, the pointer tables (`gu_*`, `d_*`,
  optional `*_bias`) hold device addresses that `rdna_moe` does not copy to
  the host so the call stays graph-capturable; the caller must keep their
  backing weight, scale and bias tensors valid, aligned, live and disjoint
  from `yh`, `gu`, `a_had`, `out` and `out_dst`.
- The first `rdna_moe` call on a device allocates a parameter block. Before
  graph capture, call `rdna_moe_prewarm(device)` (which verifies slot-1
  allocation via a zero-expert probe synchronized on the current stream) or
  run `rdna_moe` once without capture. Before that, `rdna_moe` refuses a
  capturing stream.
- The parameter block is one per device, not one per stream. Do not run
  two `rdna_moe` calls on two streams of one device at the same time.

## UTQ1 (`utq1_cubic`) kernels

The UTQ modules have no file of `csrc/vendor/` in their source closure (`-DPQX_NO_VENDOR`). They serve the 14 rates
`k2 = 2 * bits` in 2..14 and 16 (1 to 8 bits; 7.5 is not a rate) on CUDA (`sm_80`, `sm_86`, `sm_89`, `sm_90`,
`sm_120`, `sm_121a`) and ROCm (`gfx1201`, `gfx1151`, `gfx1100`). `utq1_target(device)` returns the matched native target
string or `""`; a plan refuses a device without matching native code.

UTQ1 is a trellis-coded quantizer (Marcellin and Fischer, IEEE Trans. Commun. 38(1), 1990) on a bitshift trellis (Tseng et al.,
arXiv:2406.11235). The serving kernels compute each codeword from its 16-bit state with one integer hash and one cubic
polynomial. They read no codebook table.

- Wire: `trellis` I16 `[K/16, N/16, 8*k2]`, `su` `[K]` and `sv` `[N]` (F16 or BF16, one dtype per leaf), `K` and
  `N` multiples of 16. The 16-bit window of a weight ends at ring bit `((p+1)*k2)//2` (`csrc/trellis_ring.cuh`).
- Codeword: `h = s * 0x83DCD12D`, `z` the byte sum of `h`, `t = FMA16(0x6400 + z, 0x16EE, 0xC131)`,
  `C = RN16(t * FMA16(t, t, 1))`. Each kernel decodes in packed FP16 operations (`csrc/utq/utq_codeword.cuh`).
  The serving module is IEEE FP32: no fast math and no flush to zero (a subnormal product that `sv` restores stays exact).
- `Utq1LinearPlan(trellises, su, sv, k2, act=[])`: 1 to 4 leaves of one input, each with its own scale dtype.
  - `run_into(x, out, work, bias=None)`: `M <= 8` rows use mode F32 (`q = RN32(x * su)`, FP32 sums,
    `y = RN32(acc * sv)`). More rows use mode H16 (a power-of-two row exponent, FP16 operands, m16n8k16 or gfx12
    WMMA, FP32 sums, one exact rounding to the output). Up to `info()["tile_last_m"]` rows the fused tiles of
    `csrc/utq/utq_tile.cuh` decode, multiply and store in one launch; more rows decode the weights once into a
    strip of the workspace. Both modes split K when the grid underfills the device (a stateless
    two-pass sum into the workspace, then `utq_splitk_reduce` in slice order); `info()` reports the factors
    (`ksplit_m1/m2/m4/m8`, `mma_ksplit_m16/m64/m512`). The bias is added to the rounded output and rounded again.
  - `act` gives the prefill activation format of each leaf: `bf16` (A16, the default), `fp8_e4m3`, `int8`, `nvfp4` or `iu4`.
    The trellis bytes do not change. Calls of more than 256 rows use the format; shorter calls run A16 (fused tiles).
    Leaves of one low-bit format share one weight pass, one activation pass and one GEMM. An output of an A16 leaf has the
    same bits as without `act`: a BLAS sum can depend on the operand width, so an A16 pass computes the whole span of adjacent
    leaves with one `su`, and the low-bit passes then overwrite their columns.
    `csrc/utq/utq_act.cuh` holds the arithmetic. Native tiles: `sm_121a` (E4M3, INT8 and NVFP4 MMAs) and `gfx1201` (E4M3, INT8
    and INT4 WMMAs). A device without a tile for a format runs the leaf in A16, never in fewer bits.
    `activation_formats(rows=-1)` returns the format that each leaf executes in a call of `rows` rows. An unknown name raises.
    A row with a nonfinite `x * su` gives NaN in the outputs of the low-bit leaves.
  - `columns_into(x, ids, out, work, bias=None)`: selected output columns (mode F32). An invalid id gives -inf.
  - `decode_tiles_into(tile_ids, out)`: unscaled FP16 codewords `[G, K, 16]`, bit-exact. An invalid id gives zeros.
  - `workspace_bytes(rows, selected)`, `resident_tensors()`, `info()`. One checked int64 layout gives the workspace
    query and the launch; every dimension and product is checked before a launch, and grids split at 65,535 rows.
- `Utq1MoePlan(trellises, su, sv, codec, k2, rotation, g2l, H, I, topk, activation, limit)`: routed experts. A role
  is `codec=1` (UTQ, rotation 0) or `codec=0` (legacy mul1/rtq1 on the 128-padded shape, rotation 0..3 with Had128),
  each at k2 2..14 or 16. `run_into(x, ids, weights, out, work)` routes on the device: `M <= 8` rows, and sparse
  calls of `M * topk <= 4 * E` slots for the `E` local experts, run mode F32 (`utq_moe_gu`, `utq_moe_down`); more
  rows run mode H16 (`utq_moe_rowexp`, `utq_moe_gu_mma`, `utq_moe_down_mma`;
  a legacy weight enters the FP16 MMA as `RN16(mul1)`, as in the legacy GEMM). The device table is exactly
  `48 * E * R + 4 * E` bytes; `g2l` is checked for range and uniqueness at construction.
- Every `*_into` call takes caller workspace (one written span, disjoint from every buffer, 256 B aligned; operands
  16 B aligned), allocates nothing, never synchronizes and can be captured in a CUDA graph or HIP graph. The plans
  are constructed outside capture.
- `pqx_ext.encode`: `utq_trellis_search(x, gain, k2, codes_out, values_out, work, *, prev=None, cut=0,
  affine=False, status=None)`, `utq_trellis_search_workspace_bytes(tiles, k2)`, `utq_pack(windows, k2, out, *,
  status=None)` and `utq_codeword_table(device)`. The search uses FP16 path metrics and one tie-break on CUDA and
  ROCm, built without fast math and without contraction, so both targets give the same codes. `status` (I32 `[1]`,
  zeroed by the caller) collects violation bits without a host wait: `0x1` nonfinite `x` or `gain`, `0x2` an FP16
  overflow on any candidate (as the reference encoder) or an unreachable boundary, `0x4` an invalid `prev` or ring,
  `0x8` a broken window overlap in `utq_pack`; a failed search tile has NaN values. With `status=None` the call
  waits for its own status word and raises.
- Gates: `tools/ptxas_gate.py` (CUDA) and `tools/hip_resource_gate.py` (ROCm, `gfx1201`, `gfx1151` and `gfx1100`: 0 VGPR
  and SGPR spills, 0 private segment, wave32, no `scratch_*`/`buffer_*` instructions), both against the exact per-module
  kernel roster of `tools/kernel_rosters.json`. Tests: `tests/utq_oracle.py`, `tests/utq_act_oracle.py` and
  `tests/test_utq_moe_ws21.py` (GPU), `tests/utq_v9_compare.py` and `tests/utq_ring_host.cpp`.

## Fused BF16 decode helpers

`pqx_ext._C` has three helpers for a BF16 activation, on CUDA and on ROCm.
Each helper checks the device, dtype, shape, contiguity, storage bounds,
alignment and overlap of its tensors before it starts a kernel. It runs on
the current stream of the device of its first tensor. With `M == 0` it
checks its arguments and starts no kernel. `bf16_rescale_to_fp16` and
`fp32_unscale_to_bf16_into` never synchronize. `pqx_multi_gemv_bf16`
does not synchronize on the warm path only (see the scratch item below).

- `bf16_rescale_to_fp16(x_bf16, suh_abs=None, suh_max=None, mode="auto",
  out_fp16=None, out_scale=None)` returns `(x_fp16, scale)`. `x_bf16` is
  `(M, K)` `bfloat16`, with `K` a positive multiple of 128, and `x_fp16`
  is `(M, K)` `float16`. `mode` is one of these values:
  - `"off"`: `x_fp16` is `x` in `float16`. `scale` is `None`.
  - `"clamp"`: `x` is clamped to `[-65504, 65504]` first. `scale` is
    `None`.
  - `"auto"`: needs `suh_abs` (`(K,)` `float32`) and `suh_max` (`()` or
    `(1,)` `float32`, equal to `max(max_k suh_abs[k], 1)` so
    `0 <= suh_abs[k] <= suh_max` whenever `suh_max >= 1` is finite). Each
    row gets a scale `s >= 1` (the formula is in `csrc/pqx_bf16_fused.cuh`,
    the exact `s == 1` fast path in `csrc/pqx_bf16_math.cuh`). `scale` is `(M, 2)` `float32`
    and holds `first = sqrt(s)` and `second = s / first`, and
    `x_fp16 = (x / first) / second`.

  `out_scale` is refused with `"clamp"` and `"off"`.
- `fp32_unscale_to_bf16_into(y, scale, out_bf16, col_offset=0, bias=None,
  width=None)` writes `n = width` (default `y.size(1)`) columns of `y` into
  `out_bf16[:, col_offset:col_offset + n]`. `y` is `(M, y_cols)` `float32`,
  or `float16` without a scale. With a scale, each value is
  `bfloat16(clamp((y * first) * second, -BF16_MAX, BF16_MAX))`, else
  `bfloat16(y)`. A `bias` (`(n,)` `bfloat16`) is added to that value in
  `float32`, and the sum is rounded to `bfloat16`.
- `pqx_multi_gemv_bf16(x_bf16, trellises, suhs, svhs, widths, fp32_flags,
  out_bf16, suh_abs=None, suh_max=None, mode="auto", bias=None, mcg=False,
  mul1=True, x_fp16_buf=None, a_had_buf=None, scale_buf=None, c_buf=None)`
  does one rescale, then `exl3_gemm` and the unscale of each of 1 to 4
  leaves, into adjacent column ranges of `out_bf16` (`(M, sum(widths))`).
  The trellis of leaf `i` is `(K / 16, n_pad / 16, tile)` `int16`, with
  `n_pad` a multiple of 128, `0 < widths[i] <= n_pad`, and 1 to 8 bits, or
  1.5, 2.5 or 3.5 bits with `mul1`. `suhs[i]` (`(K,)` `float16`) and
  `svhs[i]` (`(n_pad,)` `float16`) are required for each leaf, because
  the `exl3_gemm` kernels read both; `None` is refused. The GEMM output of
  a leaf is `float32` with mode `"auto"` or with `fp32_flags[i]`, else
  `float16`.
- `exl3_gemm` computes its offsets with `int`, so the call refuses a leaf
  whose trellis has more than `INT_MAX` words
  (`K / 16 * n_pad / 16 * tile > INT_MAX`), whose tile-slice product
  `(K / 16) * (n_pad / 128) * max_slices` exceeds `INT_MAX` (where
  `max_slices` bounds `gridDim.x` on the device), `M * K` or `M * n_pad`
  above `INT_MAX`, and `K` or `n_pad` above `INT_MAX / 128` (128 is the
  largest row tile of the `exl3_gemm` shapes). It also refuses a device
  ordinal outside `[0, 16)`, the size of the per-device tables of `exl3_gemm`.
- Scratch of `pqx_multi_gemv_bf16`: `x_fp16_buf` `(M, K)` `float16`,
  `scale_buf` `(M, 2)` `float32` (mode `"auto"` only), `a_had_buf`
  `(M, K)` `float16`, and `c_buf` with at least `M * max(n_pad)` elements of
  `float32` when a leaf has a `float32` output, else of `float32` or
  `float16`. The call allocates each buffer that is not given. When
  `out_fp16` and `out_scale` are given, `bf16_rescale_to_fp16` allocates
  nothing; `fp32_unscale_to_bf16_into` never allocates. With all of its
  buffers given, `pqx_multi_gemv_bf16` allocates nothing and does not
  synchronize on the warm path only. The first `exl3_gemm` call on a
  device sets up the device context; the first call of a shape can tune
  the shape with host synchronization; on ROCm, the first call on a device
  allocates the GEMV parameter block of the device. Before graph capture,
  run each shape once outside capture.
- ROCm only: `exl3_gemm` runs `M = 1..8` through the multirow GEMV, which
  keeps one parameter block per device (slot 0). Each `exl3_gemm` and
  `exl3_mgemm` call on the device uses this block (`rdna_moe` has its own
  slot 1); other `M` share the grid barrier and the locks of the device.
  `pqx_multi_gemv_bf16` calls on one device run one at a time under a lock.
  Each eager call waits for the last eager call of the device on the GPU if
  that call used another stream, pre-creates its ordering event before any
  kernel launches, and records that event for the next call (refusing
  further launches on the device if recording ever fails). On the first call
  on a device, it requires 32-lane waves, refuses graph capture, and runs a
  minimal multirow probe to verify slot 0 exists before marking the device
  warm; the call does not synchronize the host. Graph replay does
  not use this lock or event. Do not replay a captured graph on a device at
  the same time as another replay or an eager `pqx_multi_gemv_bf16`,
  `exl3_gemm` or `exl3_mgemm` call on that device, also with different
  scratch buffers. Within a multistream graph replay, serialize all streams
  that replay these calls on the same device (for example with graph events),
  and before replaying a graph on a new stream, let work on other streams
  finish. Direct `exl3_gemm` and `exl3_mgemm` calls are not ordered by this
  lock.
- The written tensors must not overlap each other or an input. Trellises,
  `suhs`, `svhs` and the scratch buffers must be 16-byte aligned.
- Each maximum and clamp keeps a NaN. Each `float32` operation gives the
  IEEE-754 result with subnormals on every denormal mode, also with
  `--use_fast_math` (CUDA) and `-fgpu-flush-denormals-to-zero` (ROCm).
  The 128-column block sums of `"auto"` are added in a fixed order: 8
  columns in each of 16 lanes, then the 16 lanes. A framework that adds in
  a different order can get a slightly different `s` when `s > 1`.

### Stacked BF16 decode (M = 1..8)

Three more helpers run the same decode in two steps, without the `float16`
input, the per-leaf input Hadamard and the `c_buf` round trip. They run on
CUDA and ROCm (ROCm: 32-lane waves only), check their tensors as the helpers
above do, and never synchronize. With `M == 0` they check the tensors and
start no kernel; the leaf layout, `ksplit`, `M <= 8` and (for the rescale)
`K <= 16384` are checked only when `M > 0`. The kernels are in
`csrc/pqx_gemv_bf16_epilogue.cu`.

- `pqx_bf16_rescale_had128(x_bf16, suhs, out_a_had, out_sa_part,
  suh_abs=None, suh_max=None, mode="auto", out_scale=None)` returns `scale`
  (`(M, 2)` `float32` for `"auto"`, else `None`). `x_bf16` is `(M, K)`
  `bfloat16` with `M <= 8` and `K` a multiple of 128 up to 16384. `suhs` is a
  list of 1 to 4 `(K,)` `float16` tensors (one for each distinct `suh` of the
  stacked leaves). For each `suh` `j`, the call writes
  `out_a_had[j] = had128(float32(x_fp16) * suh_j)` (`(len(suhs), M, K)`
  `float32`, 16-byte aligned) and the sum of each 128-column block of it
  into `out_sa_part[j]` (`(len(suhs), M, K / 128)` `float32`). `x_fp16` and
  the scale are those of `bf16_rescale_to_fp16` with the same `mode`, bit
  for bit. The call allocates only `scale` for `"auto"` when `out_scale` is
  not given, and refuses that allocation under graph capture.
- `pqx_stacked_gemv_bf16(a_had, sa_part, trellises, svhs, widths,
  col_offsets, a_had_idx, out_bf16, scale=None, biases=None,
  splitk_buf=None, ksplit=0)` writes `out_bf16` (`(M, out_cols)`
  `bfloat16`). Leaf `i` has a mul1 trellis `(K / 16, n_pad / 16, 8 * k2)`
  `int16` with `k2` in 3..12 (1.5 to 6 bits), `svhs[i]` (`(n_pad,)`
  `float16`), an optional `biases[i]` (`(widths[i],)` `bfloat16`), and reads
  `a_had[a_had_idx[i]]`. It writes `out_bf16[:, col_offsets[i] :
  col_offsets[i] + widths[i]]`; the column ranges must tile `out_bf16`.
  Give `scale` (the output of the rescale) for `"auto"`, and `None` for
  `"clamp"` and `"off"`. Each output is `pqx_bf16_unscale_one` of
  `had128(K_INV * acc + K_RESID * sum(a_had)) * svh`, as the unscale above.
- `ksplit`: `1` runs one kernel over all of `K`. `2..16` (at most `K / 16`)
  splits `K` into that many slices: a split-K kernel writes `float32`
  partial sums into `splitk_buf` and a reduce kernel adds them in slice
  order (no atomics, so the result is deterministic) and runs the same
  epilogue. `0` (auto) splits only when the blocks of one pass fill fewer
  multiprocessors than the device has, the trellises hold at least
  393216 bytes and `K >= 512`; each slice keeps at least 16 k tiles.
  This rule is a projection, not a measurement. The bits of a split
  result differ from those of `ksplit=1` within the `float32` error bound.
- `pqx_stacked_gemv_bf16_workspace_bytes(M, K, n_pads, k2s, device=0,
  ksplit=0, num_sms=0)` returns the `splitk_buf` bytes (`float32`, 16-byte
  aligned) that a call with these shapes needs, `0` when it does not split.
  `num_sms=0` reads the multiprocessor count of `device`. Under graph
  capture, a split call without `splitk_buf` is refused: give a buffer of
  this size, so the call allocates nothing.

### Fused BF16 MoE activation and reduce

Three helpers run the steps around the routed-expert GEMVs of a BF16 MoE
layer. They run on CUDA and ROCm (ROCm: 32-lane waves only), check every
tensor before a launch (device, dtype, shape, unit column stride, row stride,
storage bounds, alignment, no lazy negation, and no overlap of a written
tensor with any other operand), never synchronize and use no atomic
operation. Each output is optional: an omitted output is allocated, but under
graph capture an omitted output is refused by name, so a captured call
allocates nothing. With zero rows they check the tensors and start no kernel.
The kernels are in `csrc/pqx_moe_bf16_swiglu.cu`.

- `pqx_moe_bf16_prep(x, topk_ids, topk_weights, g2l, local_E, Hi=0,
  out_x16=None, out_sel=None, out_rw=None)` returns `(x16, sel, rw)`.
  `x16 = float16(clamp(x, -65504, 65504))` (`(M, Hi)`, zero in columns
  `[H, Hi)`; `Hi=0` takes `out_x16`, else `H` rounded up to 128).
  `sel = g2l[id]` when `0 <= id < len(g2l)` and `0 <= g2l[id] < local_E`,
  else `-1` (`int64`). `rw = float16(topk_weights)`.
- `pqx_moe_swiglu_clamp(gate, up=None, layout="separate", limit=0.0,
  slot_w=None, sel=None, down_suh=None, I_pad=0, out_dtype="", out=None)`
  returns `out` (`(rows, I_pad)`, `float16` or `bfloat16`). Columns
  `[I, I_pad)` are zero-padded before the store (and before the optional
  fused Hadamard rotation). `layout` is `"separate"` (`gate` and `up` are `(rows, I)`),
  `"concat"` (`gate` is `(rows, 2 I)` as `[gate | up]`) or `"interleave"`
  (`gate` is `(rows, 2 I)` as `g0 u0 g1 u1 ...`). With `limit > 0`:
  `g' = min(g, limit)` and `u' = clamp(u, -limit, limit)` before
  `silu(g') * u'`, a NaN kept; `limit = 0` does not clamp. `slot_w` (`(rows,)`)
  multiplies each row before the store. With `sel` (`(rows,)` local expert)
  and `down_suh` (`(local_E, I_pad)` `float16`), each row is
  `had128(v * down_suh[sel])` (the input of the down GEMV); a row whose
  `sel` is out of range is zero.
- `pqx_moe_weighted_reduce_bf16(expert_out, sel, rw=None, slot_map=None,
  pre_weighted=False, scale=None, shared=None, H=0, out=None)` returns `out`
  (`(M, H)` `bfloat16`): for each row, the `float32` sum in slot order
  `0 .. topk - 1` of `rw[k] * expert_out[slot_map[k]]` over the slots with
  `sel >= 0` (and `rw != 0` unless `pre_weighted`), then the `scale`
  unscale of the fused BF16 helpers, then `+ shared`, with one rounding to
  `bfloat16`. An active slot whose `expert_out` row is out of range gives NaN.

## Install from source

Use Python >= 3.10, `setuptools>=77`, `wheel`, `ninja` and an installed
PyTorch build for your CUDA or ROCm version. Then run:

```bash
pip install --no-build-isolation --no-deps .
python -I -c "import pqx_ext; print(pqx_ext.__version__, pqx_ext.info())"
```

`sdist`, `egg_info`, `dist_info`, `check`, `clean` and the display options
(`--version`, `--help`) do not import `torch` or run `nvcc`. Every other
command builds the extensions: it imports `torch`, and on a build that is
not ROCm it runs `bin/nvcc --version` from the `CUDA_HOME` of
`torch.utils.cpp_extension`. If that `CUDA_HOME` is unset, `setup.py` stops
and names it.

A ROCm build copies `csrc/` to `build/hip_src` and runs hipify there. It
does not change `csrc/`. In the staged copy of the vendored `ngram.cu` only,
`setup.py` replaces `std::min(n_runs, r + group)` in `build_tasks` with a
`size_t` comparison, because hipify changes `std::min` to the `int`-only
host `::min` of HIP, and it stops if that text does not occur exactly once.
Each ROCm module depends on its staged header closure. When a staged file
changes, `setup.py` removes its stale hipify output and touches every source
that includes it, because Ninja has no dependency file for ROCm objects.

Compiled objects get `-ffile-prefix-map` for the source tree (`/pqx-src`)
and for the Python, `torch` and toolkit prefixes (`/pqx-dep-N`). The link
removes `rpath` entries that point into those prefixes, for example from
`LDFLAGS` or `LDSHARED`. `import pqx_ext` still finds the `torch` libraries
through `import torch`.

## Build settings

| Variable | Effect |
|---|---|
| `PQX_EXT_MODULES` | Comma-separated subset of `C,optionb,ext_rates,utq,utq_encode,native_fp` (default: all six). A subset is allowed only with `build_ext`. |
| `TORCH_CUDA_ARCH_LIST` | CUDA targets. The default is `8.0;8.6;8.9;9.0`, plus `10.0;12.0` with nvcc >= 12.8 and `12.1a` with nvcc >= 12.9. `_utq_encode` takes `12.0` and `12.1a` only. |
| `PYTORCH_ROCM_ARCH` | ROCm targets (default `gfx1201;gfx1151`). Only wave32 RDNA targets `gfx10xx` to `gfx12xx` are accepted. |
| `PQX_FORCE_PORTABLE_BITOPS` | `1` (ROCm) uses the exact integer forms in `csrc/pqx_compat.cuh` instead of the AMD builtins. |
| `OPTB_L2_EVICT_FIRST` | `1` (CUDA) uses `cp.async` with `L2::evict_first` in the Option B stage. |
| `PQX_EXT_COMPRESS` | `0` stores device code uncompressed (default `1`). |
| `MAX_JOBS` | Parallel compile jobs (read by PyTorch `cpp_extension`). |
| `NVCC_THREADS` | Not read. `setup.py` gives nvcc no `--threads`, so nvcc compiles the arches of one file one after another. |

## Verified scope and limits

The 0.2.0 sources were built and import-tested on two targets:

- CUDA `sm_121a` on `aarch64`. The `ptxas` and SASS gate found zero register
  spills, zero stack frames and zero `LDL`/`STL` in the 14 `_optionb` kernels
  and the 17 `_ext_rates` kernels.
- ROCm `gfx1201` on `x86_64`.

`rdna_moe`, `rdna_moe_fits` and `rdna_moe_prewarm` were added after that
test. No ROCm build or GPU run covers them yet.

The fused BF16 decode helpers and stacked BF16 kernels were also added after
that test. Host tests cover their guards and math, an `nvcc` compile with the
`ptxas` and SASS gate covers their CUDA kernels, and a `hipcc` compile screen
covers their ROCm kernels (`gfx1201`, `gfx1151`, zero scratch). No GPU run
covers the stacked kernels yet. The same holds for the fused BF16 MoE
activation and reduce: host tests, the `nvcc` gate and the `hipcc` screen
only; no GPU run covers them yet.

Other CUDA and ROCm targets, and the wheels from
`.github/workflows/wheels.yml`, are built on demand. Validate them on the
target hardware before use. A private repository builds the `aarch64` CUDA
wheels only when a dispatch sets `include_arm64`.

## Repository checks

`tools/` is not part of the sdist or the wheel. `tools/audit_repo.py` checks
the manifest, the sources, the license files, the sdist and the wheels.
`tools/ptxas_gate.py` refuses a CUDA module with register spills, stack
frames, local memory instructions or an entry set other than its exact roster
in `tools/kernel_rosters.json`. `tools/test_csrc_guards.py` compiles
slices of `csrc/`, all of `csrc/pqx_bf16_fused.cuh`, `csrc/pqx_gemv_bf16_epilogue.cuh` and
`csrc/pqx_moe_bf16_swiglu.cuh` (with `tools/test_moe_bf16_swiglu.cpp`) with `g++` and tests
the guards and the host forms of the math. `tools/test_pqx_compat_ref.cpp` tests
the exact reference forms of `csrc/pqx_compat.cuh` on the host. `tools/test_packaging.py`
tests the command parsing, the ROCm staging and the host-path flags of
`setup.py` without `torch` or a GPU. `tools/test_wheels_workflow.py` tests
the rules of the two workflows.

## License

MIT (`LICENSE`). `THIRD_PARTY_NOTICES.md` and `PROVENANCE.txt` identify the
sources copied from [exllamav3](https://github.com/turboderp-org/exllamav3)
v1.7.4 (commit `813d9d3f`, MIT) and the vendored `rocm_wmma_gemm` (MIT).
