# SPDX-License-Identifier: MIT
"""Hardware-maximal native 4-bit (nvfp4, mxfp4) and 8-bit (fp8_e4m3, mxfp8_e4m3) kernels
for CUDA (sm_80..sm_121a) and ROCm (gfx1151, gfx1201).

Matches NATIVE_FP_ABI.md (NATIVE_FP_ABI_VERSION = 1) and vllm_pqx.delegate.dequant_native_reference."""
from __future__ import annotations

from typing import Sequence

import torch

from . import _native_fp

NATIVE_FP_ABI_VERSION: int = int(_native_fp.NATIVE_FP_ABI_VERSION)

_FMT_TO_ID = {
    "nvfp4": int(_native_fp.FMT_NVFP4),
    "mxfp4": int(_native_fp.FMT_MXFP4),
    "fp8_e4m3_channel": int(_native_fp.FMT_FP8_CHANNEL),
    "fp8_e4m3_block": int(_native_fp.FMT_FP8_BLOCK),
    "mxfp8_e4m3": int(_native_fp.FMT_MXFP8),
    "bf16": int(_native_fp.FMT_BF16),
    "fp16": int(_native_fp.FMT_FP16),
}

_ACT_TO_ID = {
    "silu": int(_native_fp.ACT_SILU),
    "gelu": int(_native_fp.ACT_GELU),
    "gelu_tanh": int(_native_fp.ACT_GELU),
    "relu2": int(_native_fp.ACT_RELU2),
    "relu2_no_mul": int(_native_fp.ACT_RELU2),
    "swiglu_oai": int(_native_fp.ACT_SWIGLU_OAI),
}

_BACKEND_TO_ID = {
    "auto": int(getattr(_native_fp, "BACKEND_AUTO", 0)),
    "gemv": int(getattr(_native_fp, "BACKEND_GEMV", 1)),
    "dequant_blas": int(getattr(_native_fp, "BACKEND_DEQUANT_BLAS", 2)),
    "hw_fp8": int(getattr(_native_fp, "BACKEND_HW_FP8", 3)),
    "hw_fp4": int(getattr(_native_fp, "BACKEND_HW_FP4", 4)),
}


def resolve_native_fmt(
    fmt: str,
    weight_shape: Sequence[int] | None = None,
    scale_shape: Sequence[int] | None = None,
    scale_strategy: str | None = None,
) -> tuple[str, int]:
    """Resolve canonical format string and integer enum ID, failing closed on ambiguity."""
    if fmt == "fp8_e4m3":
        if scale_strategy == "channel":
            return "fp8_e4m3_channel", _FMT_TO_ID["fp8_e4m3_channel"]
        if scale_strategy == "block":
            return "fp8_e4m3_block", _FMT_TO_ID["fp8_e4m3_block"]
        if scale_strategy is not None:
            raise ValueError(f"fp8_e4m3: unknown scale_strategy {scale_strategy!r}")
        if weight_shape is None or scale_shape is None:
            raise ValueError("fp8_e4m3 requires scale_strategy=('channel'|'block') or weight/scale shapes")
        n, k = int(weight_shape[0]), int(weight_shape[1])
        ss = tuple(int(v) for v in scale_shape)
        bn, bk = (n + 127) // 128, (k + 127) // 128
        is_ch = ss == (n,) or ss == (n, 1)
        is_blk = ss == (bn, bk)
        if is_ch and is_blk:
            raise ValueError(
                f"fp8_e4m3: ambiguous scale shape {ss} for weight {(n, k)}; pass scale_strategy='channel' or 'block'"
            )
        if is_ch:
            return "fp8_e4m3_channel", _FMT_TO_ID["fp8_e4m3_channel"]
        if is_blk:
            return "fp8_e4m3_block", _FMT_TO_ID["fp8_e4m3_block"]
        raise ValueError(f"fp8_e4m3: scale shape {ss} matches neither channel ({n}, 1) nor block ({bn}, {bk})")
    if fmt not in _FMT_TO_ID:
        raise ValueError(f"unknown native_fp format {fmt!r}")
    if scale_strategy is not None:
        if fmt == "fp8_e4m3_channel" and scale_strategy != "channel":
            raise ValueError(f"{fmt}: incompatible scale_strategy {scale_strategy!r}")
        if fmt == "fp8_e4m3_block" and scale_strategy != "block":
            raise ValueError(f"{fmt}: incompatible scale_strategy {scale_strategy!r}")
    return fmt, _FMT_TO_ID[fmt]


def _validate_scale_values(
    fmt_name: str,
    weight_scale: torch.Tensor | None,
    weight_global_scale: torch.Tensor | None,
    input_global_scale: torch.Tensor | None = None,
) -> None:
    """Strict OCP MX / NVFP4 scale value checks (matching dequant_native_reference)."""
    if fmt_name in ("mxfp4", "mxfp8_e4m3"):
        if weight_scale is None:
            raise ValueError(f"{fmt_name} requires weight_scale")
        if bool((weight_scale == 0xFF).any().item()):
            raise ValueError(f"{fmt_name}: invalid reserved E8M0 scale byte 0xFF (NaN)")
    elif fmt_name == "nvfp4":
        if weight_global_scale is None:
            raise ValueError("nvfp4 requires weight_global_scale")
        if weight_global_scale.dim() > 1 or weight_global_scale.numel() != 1:
            raise ValueError(f"nvfp4: weight_global_scale must be scalar or shape (1,), got {tuple(weight_global_scale.shape)}")
        gs = weight_global_scale.detach().float()
        if not bool((torch.isfinite(gs) & (gs > 0)).all().item()):
            raise ValueError("nvfp4: invalid weight_global_scale (must be finite and > 0)")
        if input_global_scale is not None:
            if input_global_scale.dim() > 1 or input_global_scale.numel() != 1:
                raise ValueError(f"nvfp4: input_global_scale must be scalar or shape (1,), got {tuple(input_global_scale.shape)}")
            igs = input_global_scale.detach().float()
            if not bool((torch.isfinite(igs) & (igs > 0)).all().item()):
                raise ValueError("nvfp4: invalid input_global_scale (must be finite and > 0)")


def native_fp_capabilities(device: int = -1) -> dict:
    """Query live hardware capabilities for native 4/8-bit kernels (zero hardcoded hostnames)."""
    caps = dict(_native_fp.device_capabilities(int(device)))
    uma = bool(caps.get("is_unified_memory", caps.get("is_uma", False)))
    caps["is_unified_memory"] = uma
    caps["is_uma"] = uma
    has_fp4 = bool(caps.get("has_hw_fp4", False))
    has_mxfp4 = bool(caps.get("has_hw_mxfp4", False))
    has_fp8 = bool(caps.get("has_hw_fp8", False))
    caps["has_hw_mxfp4"] = has_mxfp4
    caps["preferred_decode_backend"] = {
        "nvfp4": "w4a16_gemv",
        "mxfp4": "w4a16_gemv",
        "fp8_e4m3": "w8a16_gemv",
        "mxfp8_e4m3": "w8a16_gemv",
    }
    caps["preferred_prefill_backend"] = {
        "nvfp4": "hw_fp4_gemm" if has_fp4 else "w4a16_dequant_blas",
        "mxfp4": "hw_fp4_gemm" if has_mxfp4 else "w4a16_dequant_blas",
        "fp8_e4m3": "hw_fp8_gemm" if has_fp8 else "w8a16_dequant_blas",
        "mxfp8_e4m3": "w8a16_dequant_blas",
    }
    return caps


def native_fp_linear_workspace_bytes(
    m: int,
    n: int,
    k: int,
    fmt: str,
    out_dtype: torch.dtype | None = None,
    *,
    scale_strategy: str | None = None,
    backend: str = "auto",
) -> int:
    """Exact upper-bound byte size of 256-B aligned uint8 workspace for allocation-free linear calls."""
    if backend not in _BACKEND_TO_ID:
        raise ValueError(f"native_fp_linear_workspace_bytes: unknown backend {backend!r}")
    if out_dtype is None:
        out_dtype = torch.float16
    if fmt == "fp8_e4m3":
        fmt_name = "fp8_e4m3_block" if scale_strategy == "block" else "fp8_e4m3_channel"
        fmt_id = _FMT_TO_ID[fmt_name]
    else:
        _, fmt_id = resolve_native_fmt(fmt, scale_strategy=scale_strategy)
    elem_bytes = 2 if out_dtype in (torch.float16, torch.bfloat16) else 4
    return int(_native_fp.linear_workspace_bytes(int(m), int(n), int(k), fmt_id, elem_bytes, _BACKEND_TO_ID[backend]))


def _alloc_aligned_workspace(nbytes: int, device: torch.device) -> torch.Tensor:
    if nbytes <= 0:
        return torch.empty((0,), dtype=torch.uint8, device=device)
    # PyTorch CUDA caching allocator aligns >= 512 B blocks to 512 B; pad small buffers to guarantee 256 B alignment.
    alloc_bytes = max(int(nbytes), 512)
    return torch.empty((alloc_bytes,), dtype=torch.uint8, device=device)


def native_fp_dequant(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    fmt: str,
    *,
    weight_global_scale: torch.Tensor | None = None,
    scale_strategy: str | None = None,
    out_dtype: torch.dtype | None = None,
    out: torch.Tensor | None = None,
    validate_scales: bool = True,
) -> torch.Tensor:
    """Bit-exact dequantization [N, K_packed] -> [N, K] matching dequant_native_reference."""
    if out_dtype is None:
        out_dtype = torch.float16
    w = weight.contiguous()
    s = weight_scale.contiguous()
    gs = weight_global_scale.contiguous() if weight_global_scale is not None else None
    fmt_name, fmt_id = resolve_native_fmt(fmt, w.shape, s.shape, scale_strategy)
    if validate_scales:
        _validate_scale_values(fmt_name, s, gs)
    n = w.size(0)
    k = w.size(1) * 2 if fmt_name in ("nvfp4", "mxfp4") else w.size(1)
    if out is None:
        out = torch.empty((n, k), dtype=out_dtype, device=w.device)
    _native_fp.dequant_into(w, s, gs, fmt_id, out)
    return out


def _native_fp_linear_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    fmt: str,
    *,
    weight_global_scale: torch.Tensor | None = None,
    input_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    scale_strategy: str | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    backend: str = "auto",
    validate_scales: bool = False,
) -> tuple[torch.Tensor, str]:
    if backend not in _BACKEND_TO_ID:
        raise ValueError(f"native_fp_linear: unknown backend {backend!r}")
    if x.dim() < 1:
        raise ValueError(f"native_fp_linear: x must have rank >= 1, got {tuple(x.shape)}")
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    w = weight.contiguous()
    s = weight_scale.contiguous()
    gs = weight_global_scale.contiguous() if weight_global_scale is not None else None
    in_gs = input_global_scale.contiguous() if input_global_scale is not None else None
    b = bias.contiguous() if bias is not None else None

    fmt_name, fmt_id = resolve_native_fmt(fmt, w.shape, s.shape, scale_strategy)
    if in_gs is not None:
        if in_gs.dim() > 1 or in_gs.numel() != 1 or in_gs.dtype != torch.float32:
            raise ValueError(
                f"native_fp_linear: input_global_scale must be float32 scalar or shape (1,), "
                f"got {in_gs.dtype} {tuple(in_gs.shape)}"
            )
    if validate_scales:
        _validate_scale_values(fmt_name, s, gs, in_gs)

    m, k = x2.size(0), x2.size(1)
    n = w.size(0)
    expected_out_shape = (*orig_shape[:-1], n)
    if out is None:
        out2 = torch.empty((m, n), dtype=x2.dtype, device=x2.device)
        out_ret = out2.view(*expected_out_shape)
    else:
        if tuple(out.shape) != expected_out_shape:
            raise ValueError(f"native_fp_linear: out shape {tuple(out.shape)} != expected {expected_out_shape}")
        if not out.is_contiguous():
            raise ValueError("native_fp_linear: caller-supplied out must be contiguous")
        out_ret = out
        out2 = out.view(m, n)

    if m == 0:
        return out_ret, "noop"

    need = int(_native_fp.linear_workspace_bytes(m, n, k, fmt_id, x2.element_size(), _BACKEND_TO_ID[backend]))
    work = _alloc_aligned_workspace(need, x2.device) if workspace is None else workspace

    if backend == "gemv":
        _native_fp.gemv_into(x2, w, s, gs, b, fmt_id, out2, work)
        return out_ret, "gemv"
    if backend == "dequant_blas":
        _native_fp.dequant_blas_into(x2, w, s, gs, b, fmt_id, out2, work)
        return out_ret, "dequant_blas"
    if backend == "hw_fp8":
        if not _native_fp.hw_fp8_gemm_into(x2, w, s, b, fmt_id, out2, work):
            raise RuntimeError(f"native_fp_linear: backend='hw_fp8' unavailable for fmt={fmt_name}, shape=({m},{n},{k})")
        return out_ret, "hw_fp8"
    if backend == "hw_fp4":
        if not _native_fp.hw_fp4_gemm_into(x2, w, s, gs, in_gs, b, fmt_id, out2, work):
            raise RuntimeError(f"native_fp_linear: backend='hw_fp4' unavailable for fmt={fmt_name}, shape=({m},{n},{k})")
        return out_ret, "hw_fp4"

    # backend == "auto": hardware-maximal dispatch
    if m <= 8:
        _native_fp.gemv_into(x2, w, s, gs, b, fmt_id, out2, work)
        return out_ret, "gemv"

    caps = _native_fp.device_capabilities(x2.device.index)
    if fmt_name == "nvfp4" and caps.get("has_hw_fp4", False) and m >= int(caps["hw_fp4_m_threshold"]):
        if _native_fp.hw_fp4_gemm_into(x2, w, s, gs, in_gs, b, fmt_id, out2, work):
            return out_ret, "hw_fp4"
    if fmt_name == "mxfp4" and caps.get("has_hw_mxfp4", False) and m >= int(caps["hw_fp4_m_threshold"]):
        if _native_fp.hw_fp4_gemm_into(x2, w, s, gs, in_gs, b, fmt_id, out2, work):
            return out_ret, "hw_fp4"
    if fmt_name == "fp8_e4m3_channel" and caps["has_hw_fp8"] and m >= int(caps["hw_fp8_m_threshold"]):
        if _native_fp.hw_fp8_gemm_into(x2, w, s, b, fmt_id, out2, work):
            return out_ret, "hw_fp8"

    _native_fp.dequant_blas_into(x2, w, s, gs, b, fmt_id, out2, work)
    return out_ret, "dequant_blas"


def native_fp_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    fmt: str,
    *,
    weight_global_scale: torch.Tensor | None = None,
    input_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    scale_strategy: str | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    backend: str = "auto",
    validate_scales: bool = False,
) -> torch.Tensor:
    """Hardware-maximal native 4-bit / 8-bit linear projection x @ W^T (+ bias)."""
    out_ret, _ = _native_fp_linear_impl(
        x,
        weight,
        weight_scale,
        fmt,
        weight_global_scale=weight_global_scale,
        input_global_scale=input_global_scale,
        bias=bias,
        scale_strategy=scale_strategy,
        out=out,
        workspace=workspace,
        backend=backend,
        validate_scales=validate_scales,
    )
    return out_ret


def native_fp_linear_with_backend(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    fmt: str,
    *,
    weight_global_scale: torch.Tensor | None = None,
    input_global_scale: torch.Tensor | None = None,
    bias: torch.Tensor | None = None,
    scale_strategy: str | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    backend: str = "auto",
    validate_scales: bool = False,
) -> tuple[torch.Tensor, str]:
    """Same as native_fp_linear, additionally returning the exact backend name that executed."""
    return _native_fp_linear_impl(
        x,
        weight,
        weight_scale,
        fmt,
        weight_global_scale=weight_global_scale,
        input_global_scale=input_global_scale,
        bias=bias,
        scale_strategy=scale_strategy,
        out=out,
        workspace=workspace,
        backend=backend,
        validate_scales=validate_scales,
    )


def _as_expert_list(obj, e_count: int, allow_none: bool = False):
    if obj is None:
        if not allow_none:
            raise ValueError("expected tensor or sequence of tensors, got None")
        return [None] * e_count
    if isinstance(obj, torch.Tensor):
        if obj.dim() == 1 and obj.size(0) == e_count:
            return [obj[i : i + 1].contiguous() for i in range(e_count)]
        if obj.dim() >= 2 and obj.size(0) == e_count:
            return [obj[i].contiguous() for i in range(e_count)]
        raise ValueError(f"stacked expert tensor shape {tuple(obj.shape)} incompatible with E={e_count}")
    seq = list(obj)
    if len(seq) != e_count:
        raise ValueError(f"expert sequence length {len(seq)} != E={e_count}")
    return [t.contiguous() if isinstance(t, torch.Tensor) else t for t in seq]


def _validate_g2l(g2l: torch.Tensor, e_count: int) -> torch.Tensor:
    if g2l.dim() != 1 or g2l.numel() <= 0:
        raise ValueError(f"NativeFpMoePlan: g2l must be non-empty 1D tensor, got {tuple(g2l.shape)}")
    if g2l.is_floating_point() or g2l.is_complex() or g2l.dtype == torch.bool:
        raise TypeError(f"NativeFpMoePlan: g2l must be an integer tensor, got {g2l.dtype}")
    # Validate in original integer width BEFORE narrowing to int32 (prevents 2^32 -> 0 wrap).
    bad = (g2l < -1) | (g2l >= e_count)
    if bool(bad.any().item()):
        raise ValueError(f"NativeFpMoePlan: g2l entries must be -1 or in [0, {e_count - 1}]")
    return g2l.to(dtype=torch.int32).contiguous()


class NativeFpMoePlan:
    """Zero-allocation, graph-capture-safe MoE plan supporting homogeneous & heterogeneous per-expert codecs."""

    def __init__(
        self,
        gate_up_weights: torch.Tensor | Sequence[torch.Tensor],
        gate_up_scales: torch.Tensor | Sequence[torch.Tensor | None] | None,
        down_weights: torch.Tensor | Sequence[torch.Tensor],
        down_scales: torch.Tensor | Sequence[torch.Tensor | None] | None,
        *,
        expert_formats: str | Sequence[str],
        gate_up_global_scales: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        down_global_scales: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
        scale_strategies: str | Sequence[str | None] | None = None,
        activation: str = "silu",
        limit: float = 0.0,
        g2l: torch.Tensor | None = None,
        validate_scales: bool = True,
    ) -> None:
        if activation not in _ACT_TO_ID:
            raise ValueError(f"NativeFpMoePlan: unknown activation {activation!r}")
        act_id = _ACT_TO_ID[activation]

        if isinstance(gate_up_weights, torch.Tensor):
            e_count = int(gate_up_weights.size(0))
            gu_w = [gate_up_weights[i].contiguous() for i in range(e_count)]
        else:
            gu_w = [t.contiguous() for t in gate_up_weights]
            e_count = len(gu_w)
        if e_count <= 0:
            raise ValueError("NativeFpMoePlan: empty expert list")

        dn_w = _as_expert_list(down_weights, e_count, allow_none=False)
        gu_s = _as_expert_list(gate_up_scales, e_count, allow_none=True)
        dn_s = _as_expert_list(down_scales, e_count, allow_none=True)
        gu_gs = _as_expert_list(gate_up_global_scales, e_count, allow_none=True)
        dn_gs = _as_expert_list(down_global_scales, e_count, allow_none=True)

        fmts_raw = [expert_formats] * e_count if isinstance(expert_formats, str) else list(expert_formats)
        if len(fmts_raw) != e_count:
            raise ValueError(f"expert_formats length {len(fmts_raw)} != E={e_count}")
        strats = (
            [scale_strategies] * e_count
            if (scale_strategies is None or isinstance(scale_strategies, str))
            else list(scale_strategies)
        )
        if len(strats) != e_count:
            raise ValueError(f"scale_strategies length {len(strats)} != E={e_count}")

        fmt_names: list[str] = []
        fmt_ids: list[int] = []
        for i in range(e_count):
            s_shape = gu_s[i].shape if gu_s[i] is not None else None
            fn, fid = resolve_native_fmt(fmts_raw[i], gu_w[i].shape, s_shape, strats[i])
            if validate_scales:
                _validate_scale_values(fn, gu_s[i], gu_gs[i])
                _validate_scale_values(fn, dn_s[i], dn_gs[i])
            fmt_names.append(fn)
            fmt_ids.append(fid)

        h = int(dn_w[0].size(0))
        i_dim = int(gu_w[0].size(0)) if act_id == int(_native_fp.ACT_RELU2) else int(gu_w[0].size(0) // 2)
        g2l_c = _validate_g2l(g2l, e_count) if g2l is not None else None

        self.expert_formats = tuple(fmt_names)
        self.activation = activation
        self.h = h
        self.i_dim = i_dim
        self.e_local = e_count
        self._plan = _native_fp.NativeFpMoeDevicePlan(
            gu_w, gu_s, gu_gs, dn_w, dn_s, dn_gs, fmt_ids, g2l_c, h, i_dim, act_id, float(limit)
        )

    def resolve_mode(self, rows: int, topk: int, backend: str = "auto") -> str:
        """Return the exact execution mode ('decode' or 'prefill') selected outside graph capture."""
        if backend in ("decode", "gemv"):
            return "decode"
        if backend in ("prefill", "dequant_blas"):
            return "prefill"
        if backend != "auto":
            raise ValueError(f"NativeFpMoePlan.resolve_mode: unknown backend {backend!r}")
        if int(rows) > 8 and (int(rows) * int(topk)) > (4 * self.e_local):
            return "prefill"
        return "decode"

    def workspace_bytes(self, rows: int, topk: int, elem_bytes: int = 2) -> int:
        return int(self._plan.workspace_bytes(int(rows), int(topk), int(elem_bytes)))

    def run_into(
        self,
        x: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        out: torch.Tensor,
        work: torch.Tensor,
        *,
        backend: str = "auto",
        accumulate: bool = False,
    ) -> None:
        mode_map = {"auto": 0, "decode": 1, "gemv": 1, "prefill": 2, "dequant_blas": 2}
        if backend not in mode_map:
            raise ValueError(f"NativeFpMoePlan.run_into: unknown backend {backend!r}")
        self._plan.run_into(
            x.contiguous(),
            topk_ids.contiguous(),
            topk_weights.contiguous(),
            out,
            work,
            mode_map[backend],
            bool(accumulate),
        )

    def resident_tensors(self) -> list[torch.Tensor]:
        return list(self._plan.resident_tensors())

    def info(self) -> dict:
        d = dict(self._plan.info())
        d["activation"] = self.activation
        d["unique_formats"] = sorted(set(self.expert_formats))
        return d


def native_fp_moe(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    gate_up_weights: torch.Tensor | Sequence[torch.Tensor],
    gate_up_scales: torch.Tensor | Sequence[torch.Tensor | None] | None,
    down_weights: torch.Tensor | Sequence[torch.Tensor],
    down_scales: torch.Tensor | Sequence[torch.Tensor | None] | None,
    *,
    expert_formats: str | Sequence[str],
    gate_up_global_scales: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    down_global_scales: torch.Tensor | Sequence[torch.Tensor | None] | None = None,
    scale_strategies: str | Sequence[str | None] | None = None,
    activation: str = "silu",
    limit: float = 0.0,
    g2l: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    workspace: torch.Tensor | None = None,
    backend: str = "auto",
    accumulate: bool = False,
    validate_scales: bool = True,
) -> torch.Tensor:
    """Functional MoE entrypoint wrapping NativeFpMoePlan (prefer caching NativeFpMoePlan in hot loops)."""
    if accumulate and out is None:
        raise ValueError("native_fp_moe: accumulate=True requires an initialized out tensor")
    plan = NativeFpMoePlan(
        gate_up_weights,
        gate_up_scales,
        down_weights,
        down_scales,
        expert_formats=expert_formats,
        gate_up_global_scales=gate_up_global_scales,
        down_global_scales=down_global_scales,
        scale_strategies=scale_strategies,
        activation=activation,
        limit=limit,
        g2l=g2l,
        validate_scales=validate_scales,
    )
    x2 = x.contiguous()
    if out is None:
        out = torch.empty_like(x2)
    need = plan.workspace_bytes(x2.size(0), topk_ids.size(1), x2.element_size())
    work = _alloc_aligned_workspace(need, x2.device) if workspace is None else workspace
    plan.run_into(x2, topk_ids, topk_weights, out, work, backend=backend, accumulate=accumulate)
    return out


__all__ = [
    "NATIVE_FP_ABI_VERSION",
    "NativeFpMoePlan",
    "native_fp_capabilities",
    "native_fp_dequant",
    "native_fp_linear",
    "native_fp_linear_with_backend",
    "native_fp_linear_workspace_bytes",
    "native_fp_moe",
    "resolve_native_fmt",
]
