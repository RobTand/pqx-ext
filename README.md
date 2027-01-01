# pqx-ext

`pqx_ext` 0.4.1 is the clean-room, single-MIT standalone CUDA and ROCm native extension for PQX 1.0 and the opt-in PQX 1.1 rates.
It provides the serving and encoding kernels for **URTQ** (wire codec `urtq1` / `urtq1_cubic`, an unrotated cubic trellis codec with 18 rates
from 0.5 to 8 bits), native FP8 E4M3 linear and MoE kernels, pinned host row gather and ring embedding sidecar kernels
(n-gram hashing, coalesced POSIX `pread` gather, and GPU ring dequantization). At run time it requires only PyTorch.

## Install

- **NVIDIA CUDA (`cu130`, Linux `x86_64` / `aarch64`):**
  ```bash
  pip install pqx-ext
  ```
- **AMD ROCm (RDNA 3 / 3.5 / 4, `rocm714`, Linux `x86_64`):**
  ```bash
  pip install pqx-ext --extra-index-url https://prismaquant.org/whl/rocm714
  ```
- **AMD ROCm 10.2.0 (RDNA 3 / 3.5 / 4, `rocm102`, PyTorch 2.16, Python 3.11–3.14, Linux `x86_64`):**
  ```bash
  pip install pqx-ext --extra-index-url https://prismaquant.org/whl/rocm102
  ```

## Modules

| Module | Contents |
|---|---|
| `pqx_ext._urtq` | URTQ (`urtq1`) serving ABIs 1 and 2, with legacy names `URTQ1_ABI_VERSION`, `urtq1_target`, `Urtq1LinearPlan`, `Urtq1MoePlan`. Prefill activations support BF16, FP8 E4M3, INT8, NVFP4, or IU4. Also the MXL1 plans `Mxfp4LatticePlan` and `Mxfp4MoePlan` |
| `pqx_ext._native_fp` | Native FP8 E4M3 weights with channel or 128 x 128 block scales, used through `pqx_ext.native_fp`: `native_fp_linear`, `native_fp_dequant`, `NativeFpMoePlan`, `native_fp_capabilities` |
| `pqx_ext._ring` | Clean-room ring embedding sidecars: `ngram_hash_cpu`, `ngram_gather_cpu`, `ngram_gather_start_cpu`, `ngram_gather_wait_cpu`, and GPU `ngram_dequant` |
| `pqx_ext._uva_gather` | CUDA and HIP zero-copy row gather on discrete GPUs through `pqx_ext.uva_gather` |
| `pqx_ext._urtq_encode` | URTQ (`urtq1`) trellis encoder, imported on demand through `pqx_ext.encode` (not loaded by default). CUDA: `sm_120` and `sm_121a` only; ROCm: wave32 RDNA 3 / 3.5 / 4 |

`import pqx_ext` re-exports the public names of `_urtq`, `_ring`, `native_fp` and `uva_gather`, and provides `pqx_ext.info()`
returning the build facts of each loaded module (`urtq`, `native_fp`, `ring` and `uva_gather`).

## URTQ (`urtq1` / `urtq1_cubic`) kernels

All five compiled modules are built from clean-room sources under `csrc/` with `-DPQX_NO_VENDOR`. ABI 1 serves the 14
rates `k2 = 2 * bits` in `2..14` and `16` (1 to 8 bits; 7.5 is not a rate) on CUDA (`sm_80`, `sm_86`, `sm_89`, `sm_90`,
`sm_120`, `sm_121a`) and ROCm (`gfx1201`, `gfx1151`, `gfx1100`). `urtq1_target(device)` returns the matched native target
string or `""`; a plan refuses a device without matching native code.

URTQ is a trellis-coded quantizer (Marcellin and Fischer, IEEE Trans. Commun. 38(1), 1990) on a bitshift trellis
(Tseng et al., arXiv:2406.11235). The serving kernels compute each codeword from its 16-bit state with one integer hash
and one cubic polynomial without reading any codebook table.

- Wire: `trellis` I16 `[K/16, N/16, 8*k2]`, `su` `[K]` and `sv` `[N]` (F16 or BF16, one dtype per leaf), `K` and
  `N` multiples of 16. The 16-bit window of a weight ends at ring bit `((p+1)*k2)//2` (`csrc/trellis_ring.cuh`).
- Codeword: `h = s * 0x83DCD12D`, `z` the byte sum of `h`, `t = FMA16(0x6400 + z, 0x16EE, 0xC131)`,
  `C = RN16(t * FMA16(t, t, 1))`. Each kernel decodes in packed FP16 operations (`csrc/urtq/urtq_codeword.cuh`).
  The serving module uses IEEE FP32 (no fast math and no flush to zero).
- `Urtq1LinearPlan(trellises, su, sv, k2, act=[], grouped=False)`: 1 to 4 leaves of one input, each with its own scale dtype.
  - `grouped=True` requires BF16 activations and one input per leaf. Leaf `i` reads `x[:, i*K:(i+1)*K]` from `x` of shape `[M, leaves * K]`.
    Results can differ bitwise from separate single-leaf calls because split-K selection depends on the total column width across all leaves.
  - `run_into(x, out, work, bias=None)`: `M <= 8` rows use mode F32; larger batches use mode H16 (fused tiles up to
    `info()["tile_last_m"]`, then dequant-once dense/BLAS strips) or optional low-bit prefill activation formats
    (`bf16`, `fp8_e4m3`, `int8`, `nvfp4`, `iu4`) above 256 rows on native targets (`sm_121a`, `gfx1201`).
  - `columns_into(x, ids, out, work, bias=None)` selects output columns in mode F32. Invalid IDs give `-inf`.
    This call and `workspace_bytes(rows, selected)` with `selected >= 0` require one leaf and `grouped=False`.
  - `decode_tiles_into(tile_ids, out)`: unscaled FP16 codewords `[G, K, 16]`, bit-exact (invalid id yields zeros).
  - `workspace_bytes(rows, selected)`, `resident_tensors()`, `info()`.
- `Urtq1MoePlan(trellises, su, sv, codec, k2, rotation, g2l, H, I, topk, activation, limit, reference=False,
  round_expert_bf16=True)`: routed MoE experts with device-side routing, F32 decode / sparse path and H16 prefill path, and
  deterministic FP32 slot-order reduction. `out` has the dtype of `x`, or FP32 for the uncast sum.

  | `reference` | `round_expert_bf16` | Input of `down` | Term of a slot | H16 above 8 rows |
  |---|---|---|---|---|
  | `False` | `True` | `act(g, u)` | `w * y` | more than 4 slots per local expert |
  | `True` | `True` | `BF16(w * act(BF16(g), BF16(u)))` | `BF16(y)` | more than 3 slots per global expert |
  | `True` | `False` | the same | `y`; `out` must be FP32 | the same |

  `reference` needs `silu`, and `round_expert_bf16=False` needs `reference=True`. Use `BF16(y)` only where the rank holds complete
  experts. A rank with a part of the hidden width uses `round_expert_bf16=False` and reduces the FP32 sums over the ranks before the
  cast. That sum has no BF16 rounding of each expert, so it is not bit-equal to the complete-expert mode. Terms add in slot order: sort
  the route by expert id where the order must match a reference.

  With `reference=True`, the F32 test at 4 rows gave 95–99% BF16 agreement with the model surrogate (`rel_l2` 0.0003–0.0007).
  At 264 rows, the plan used H16 and agreement fell to 56–63% (`rel_l2` 0.0028–0.0030).
- Every `*_into` call takes caller-owned workspace (256 B aligned, disjoint from inputs/outputs), allocates nothing,
  never synchronizes, and is CUDA/HIP graph capturable.
- `pqx_ext.encode`: `urtq_trellis_search`, `urtq_trellis_search_workspace_bytes`, `urtq_pack`, and `urtq_codeword_table`,
  compiled without fast math and without FMA contraction (`-fmad=false` / `-ffp-contract=off`) for CUDA/ROCm parity.

### Opt in to PQX 1.1

Check that `2 in pqx_ext.URTQ1_ABI_VERSIONS`. The tuple is `(1, 2)` and `URTQ1_ABI_VERSION` stays 1.
Use `Urtq1LinearPlanV2` or `Urtq1MoePlanV2` with the same arguments except for the rate list.
Remove the positional `k2` argument and pass `k4=[...]` by keyword. Give each leaf four times its bits per weight.
The valid integers are 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28 and 32.
Each trellis has shape `[K/16, N/16, 4*k4]` in I16 elements. The six MoE role fields are
`k4, codec, rot, kp, np, scale_bf16`. ABI 1 keeps `k2` in the first field.

Use `pqx_ext.encode.urtq_trellis_search_workspace_bytes_k4(tiles, k4=q)`,
`urtq_trellis_search_k4(x, gain, codes_out, values_out, work, k4=q)` and `urtq_pack_k4(codes_out, out, k4=q)`.
The four new rates require unrotated URTQ1 and a two-pass search with `cut=0`. At 0.50 and 0.75 bits,
a zero-width slot repeats the raw state. Rotate that state left by five bits and XOR it with `0xA5C3`
only for the cubic input. Store the raw state in the trace.

### Experimental MXFP4 lattice (MXL1)

Choose MXL1 or URTQ1 separately for each matrix. MXL1 keeps the input basis, cubic hash and
circular bit stream. It has no activation transform, de-rotation or `su` / `sv` pair.
Both URTQ1 ABIs and their rate lists stay unchanged.

For exponent byte `e`, let `u = 2**(e-127)`. Use all source weights with that exponent in the
matrix to compute `S_e = max(1.1 * RMS(W_e) / RMS(book), 3.53125 * u)` in FP64. The book
contains the 65,536 canonical FP16 cubic states. Store the result in FP32. No calibration
rows are needed. The floor places both book extremes beyond the rounding thresholds
`-5*u` and `+5*u`, so both signs of `6*u` are reachable without a second weight format.
Multiply each cubic value by `S_e` in FP32. Divide by `u`, round to the nearest signed
E2M1 level (0, 0.5, 1, 1.5, 2, 3, 4, 6) and multiply by `u`. Ties select the even
significand. Zero is positive.

Store two contiguous little-endian tensors for each weight matrix of shape `[N,K]`.
N must be a multiple of 16 and K a multiple of 32.

* The I16 trellis has shape `[K/16,N/16,4*q]`. The payload rate is `q/4` bits per weight for
  `q` in 8, 10, 12, 13, 14, 15. Pack MSB first in each U32 word. Repeat these shifts in order
  for each rate, respectively, `2222`, `2323`, `3333`, `4333`, `3434`, `4443`.
* The I16 vector starts with 16 bytes. Store ASCII `MXL1`, U8 minimum exponent, U8 span
  `max - min + 1`, the two most frequent U8 E8M0 exponents in descending frequency
  (lower byte first on ties), then U32 N and K. Repeat the first exponent if it is the only one.
  Accept bytes 114 through 140 so all nonzero levels are normal and exact in FP16 and BF16.
* At byte 16 store `span` FP32 stretches in increasing exponent order. Use all-zero bits for
  an unused exponent. Both endpoints must occur. Each used entry must be finite and between
  `3.53125*u` and `6*1.1*u/RMS(book)`, inclusive after FP32 rounding.
* Enumerate the `T = N*K/512` blocks by input group of 32, then output group of 16.
  Each page covers 32 blocks. It holds a U32 count of earlier exception blocks, a U32 exception
  mask, and 32 U16 selector words. Bit c selects the exponent for output c. Zero the selector
  on an exception or if both exponents are equal. Zero unused fields in the final page.
* If any exponent in a block is outside the pair, set the block bit and append all 16 source
  bytes to the exception array after the pages. Read it at the page count plus the population
  count of lower mask bits. The same kernel handles all blocks. With R exceptions the exact
  size in bytes is `N*K*q/32 + 16 + 4*span + 72*ceil(T/32) + 16*R`, before container framing.
  The plan rejects redundant exceptions and a pair inconsistent with the decoded frequencies.

Use `plane = pqx_ext.mxfp4_plane(scales, weights)` with contiguous CPU U8 scales of shape
`[N,K/32]` and CPU I8 or U8 packed E2M1 weights of shape `[N,K/2]` (low nibble first).
For each 16 by 16 tile, supply FP32 targets and nonnegative gains in URTQ ring order
as device tensors `[tiles,256]`. Supply U8 exponent bytes `[tiles,16]` in output order.
The two input tiles in each block use the same exponents. Copy the plane to the device once.
`pqx_ext.encode.mxfp4_search(x, gain, exponents, plane_cuda, q, work, status=None)` performs
two FP32 search passes and returns I16 packed words `[tiles,4*q]` and FP32 decoded slots.
Allocate a device U8 workspace of `pqx_ext.encode.mxfp4_workspace_bytes(tiles, q)` bytes.
Check the device status word before use if supplied. A set low bit includes invalid exponents.

`mxfp4_search` needs native sm_121a. The plans below serve every native target of `urtq1_target`, on CUDA and ROCm.
Construct them outside graph capture. Each plan checks the CPU planes and keeps the only device copy.
Keep the device trellises immutable. A plan holds their memory, and a call refuses a trellis storage that was resized.
`resident_tensors()` returns views of all device tensors that a plan keeps.

* `Mxfp4LatticePlan(trellis, plane)`: one matrix. Restore tile order first.
  - `decode_into(out)` writes FP16 or BF16 weights to `[N,K]`.
  - `run_into(x, out)` is the direct matrix product with FP16 or BF16 `[M,K]` and FP32 `[M,N]`. The
    decoded pairs go to `mma.sync.m16n8k16` or a 16x16x16 WMMA. It needs no dense weights and no workspace.
  - Each output has one FP32 accumulator chain in K order. Thus the result of a row does not
    depend on the other rows of the call.
* `Mxfp4MoePlan(trellises, planes, g2l, H, I, topk, limit=10.0, round_expert_bf16=True)`: the routed SwiGLU experts of a layer.
  - `trellises` and `planes` hold `w1, w3, w2` of each local expert. `w1` and `w3` have N = I and K = H, `w2` has
    N = H and K = I, and both are multiples of 32. Each matrix has its own rate. `g2l` maps a global expert to a local one or to -1.
    It names each local expert once, and the plan copies it.
  - `run_into(x, ids, weights, terms, work)` takes `x` `[M,H]`, `ids` and `weights` `[M,topk]`. It writes row `s` of the FP32
    `terms` `[M*topk,H]` only if slot `s` has a local expert and a nonzero weight. Other rows keep their bits, so a plan of
    another format can fill them.
  - A term is `BF16(y)`, or `y` with `round_expert_bf16=False`, where `y = w2 BF16(w * silu(min(BF16(w1 x), limit)) * clamp(BF16(w3 x), -limit, limit))`.
    With `limit=0` nothing is clamped. Each product has the bits of `Mxfp4LatticePlan.run_into`, for every M and every route.
  - The table has 192 bytes for each local expert. `workspace_bytes(rows)` holds for every route and stops growing at 2048 rows.

`run_into` and `decode_into` allocate nothing, never synchronize, and work inside CUDA and HIP graphs.
Run `python -I -B tests/mxfp4_lattice.py` for the NumPy reference. With the installed wheel, add `--gpu`
for both plans, graph replays, both element types and invalid inputs. On sm_121a it also checks the encoder and the ABI 2 vectors.
In an exclusive GPU allocation, run `python -I -B tests/bench_mxfp4.py OUT --k4 12` with
an existing output directory. Each completed timing window updates `OUT/timing.json`.
Serving admission requires separate device parity, quality, memory and throughput checks.

## Ring embedding sidecars (`pqx_ext._ring`)

`pqx_ext._ring` (`csrc/ring/`) provides clean-room CPU and GPU primitives for hashed n-gram / ring embedding sidecars:

- `ngram_hash_cpu(ids, seq_len, multipliers, offsets, sizes, heads_per_ngram, eos_token, uids, inverse, heads)`:
  EOS-segmented rolling XOR-multiply hashing with PyTorch floor-modulo semantics and deterministic global `(row_id, head)`
  deduplication (with an allocation-free fast path for single-token decode over disjoint ascending head ranges).
- `ngram_gather_cpu(fd, base_offset, row_bytes, uids, uid_base, out)`:
  coalesces consecutive ascending UIDs into contiguous runs and executes exact POSIX `pread` loops across a bounded
  C++17 worker pool with the GIL released.
- `ngram_gather_start_cpu(fd, base_offset, row_bytes, uids, uid_base, num_rows, out, inline_runs=0)`
  checks UIDs against `[uid_base, uid_base + num_rows)` before it starts asynchronous reads.
  For at most `inline_runs` contiguous runs, the calling thread reads synchronously without starting or waking the pool.
  Call `ngram_gather_wait_cpu(handle)` in both cases.
- `ngram_dequant(packed, K, heads, aux, out, rotate=False)`:
  GPU kernel (`pqx_ring_dequant_kernel`) decoding circular K-bit trellis ring rows (`1 <= K <= 8`, `16 <= dim <= 256`,
  `dim % 16 == 0`) with optional shared-memory Walsh-Hadamard transform and per-head auxiliary scale/bias.

Set `PQX_RING_IO_DEPTH` to an integer in `1..256` to select the number of storage I/O workers.
The default is 64 threads. Version 0.4.0 used at most 8.
The first pooled gather starts all workers. An invalid value or a low process thread limit can prevent startup.
In that case, the gather raises an error and leaves no workers running.

Run pooled gathers only after `fork()`. A child refuses pooled gathers if it inherits a pool because the worker threads stay in the parent.

## Pinned host row tables

Bind each immutable CPU table before graph capture. The plan checks both ends of each mapping and runs a canary by default.
A discrete GPU must support host memory mapping (and unified addressing on CUDA).

| Factory on `UvaRowTablePlan` | Pinned inputs | Output |
|---|---|---|
| `from_raw16` | BF16, FP16 or int16 weights of shape `[V,D]` | Same dtype |
| `from_fp8_e8m0` | E4M3fn or byte weights and byte scales of shape `[V,D/32]` | BF16 |
| `from_fp8_rowscale` | E4M3fn or byte weights and FP32 scales of shape `[V]` | BF16 |

Pass the device index after the input tensors. Use `row_offset` for the first global ID of a shard.
Call `plan.gather_into(row_ids, out, oob_policy=0, oob_count=None)` on the current device stream.
Use contiguous device tensors with stable addresses. Supply int32 or int64 IDs and an output of shape `[*row_ids.shape,D]`.
Each invalid ID gives a zero row and adds one to the optional int32 counter.
With `OOB_SENTINEL_MINUS1`, ID `-1` gives a zero row without an increment.

Keep the plan and buffer addresses valid through the last replay. You can change ID values between replays.
Stop all replays before `plan.close()`. The default close waits for device readers before it releases the pinned owners.
Use `close(False)` only after you have fenced all readers.

## Install from source

Use Python >= 3.10, `setuptools>=77`, `wheel`, `ninja`, and an installed PyTorch build for your CUDA or ROCm version:

```bash
pip install --no-build-isolation --no-deps .
python -I -c "import pqx_ext; print(pqx_ext.__version__, pqx_ext.info())"
```

`sdist`, `egg_info`, `dist_info`, `check`, `clean`, and display options (`--version`, `--help`) do not import `torch`
or invoke `nvcc`. A ROCm build stages `csrc/` into `build/hip_src/csrc` and tracks each module's staged header closure
so `csrc/` is never modified in place.

Compiled objects get `-ffile-prefix-map` for the source tree (`/pqx-src`) and Python/torch/toolkit prefixes
(`/pqx-dep-N`), and linking strips host `rpath` entries pointing into those prefixes.

## Build settings

| Variable | Effect |
|---|---|
| `PQX_EXT_MODULES` | Comma-separated subset of `urtq,urtq_encode,native_fp,ring,uva_gather` (default: all five). Allowed only with `build_ext`. |
| `TORCH_CUDA_ARCH_LIST` | CUDA targets. Default is `8.0;8.6;8.9;9.0`, plus `10.0;12.0` (nvcc >= 12.8) and `12.1a` (nvcc >= 12.9). `_urtq_encode` builds for `12.0` and `12.1a` only. |
| `PYTORCH_ROCM_ARCH` | ROCm targets (default `gfx1201;gfx1151`). Only wave32 RDNA targets `gfx10xx` to `gfx12xx` are accepted. |
| `PQX_FORCE_PORTABLE_BITOPS` | `1` (ROCm) selects the exact integer forms in `csrc/pqx_compat.cuh` instead of AMD builtins. |
| `PQX_EXT_COMPRESS` | `0` stores device code uncompressed (default `1`). |
| `MAX_JOBS` | Parallel compile jobs (read by PyTorch `cpp_extension`). |

## Repository checks

`tools/` is not part of the sdist or wheel:

- `tools/audit_repo.py`: verifies `manifest.json`, include closures, single-asm header rule, license/hygiene rules,
  workflows, sdist, and wheels.
- `tools/ptxas_gate.py` (CUDA) and `tools/hip_resource_gate.py` (ROCm): enforce zero register spills, zero stack
  frames / private scratch, and exact kernel rosters from `tools/kernel_rosters.json` for all five modules
  (`urtq`, `urtq_encode`, `native_fp`, `ring`, `uva_gather`).
- `tools/test_pqx_compat_ref.cpp` and `tools/test_csrc_guards.py`: host C++17 verification of `pqx_compat.cuh`,
  `pqx_bf16_math.cuh`, `trellis_ring.cuh`, `urtq` / `native_fp` / `uva_gather` host guards, and `csrc/ring/ring_cpu.cpp`.
- `tests/urtq_oracle.py`, `tests/test_urtq_moe_ws21.py` and `tests/test_urtq_reference.py`: GPU tests. The last one has exact cases for
  `grouped=True` and the reference modes; with `--self-test` it runs them on a NumPy model without a GPU and must find each fault.
- `tests/test_uva_gather_gpu.py --out FILE` checks raw bits, invalid inputs and graph replays.
- `tests/bench_uva_gather_crossover.py --out FILE --power-window-s 1.5` compares UVA with CPU gather and asynchronous H2D.
  Use `--input FILE --power-samples JSONL --out ANNOTATED` to integrate trailing power samples over each measurement window.
- `tools/test_packaging.py` and `tools/test_wheels_workflow.py`: torch-free tests of `setup.py` and CI workflows.

## License

MIT (`LICENSE`). Copyright (c) 2026 PrismaQuant Contributors.
