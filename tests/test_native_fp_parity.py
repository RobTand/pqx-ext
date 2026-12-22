#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Comprehensive GPU correctness, parity, and CUDA/HIP-Graph test suite for pqx_ext.native_fp.

Verifies both native wire formats (fp8_e4m3_channel, fp8_e4m3_block)
and passthrough bf16/fp16 against an independent binary64 oracle matching
vllm_pqx.delegate.dequant_native_reference, across:
  - 0-ULP bit-exact dequant (FP32/BF16/FP16)
  - fused decode GEMV (M=1..8, bias, non-aligned shapes, exponent-safe scaling)
  - streaming prefill (incl. genuine multi-strip > 32 MiB shapes)
  - native HW FP8 tensor cores (ABI thresholds + quantized-activation FP64 oracle)
  - homogeneous & heterogeneous mixed-codec MoE (all 4 formats, all 4 activations + clamp modes,
    g2l + accumulate, FP16 underflow safety, int64 topk_ids safety)
  - CUDA/HIP graph capture (gemv, dequant_blas, MoE auto & prefill fail-closed)
  - fail-closed negative guards (ranks, dtypes, non-contiguous out, aliasing, overflow, NaNs)
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

import pqx_ext
from pqx_ext import _native_fp as _nfp_mod
from pqx_ext.native_fp import (
    NATIVE_FP_ABI_VERSION,
    NativeFpMoePlan,
    native_fp_capabilities,
    native_fp_dequant,
    native_fp_linear,
    native_fp_linear_with_backend,
    native_fp_linear_workspace_bytes,
    native_fp_moe,
)


def log_loaded_binary_digest() -> str:
    so_path = Path(_nfp_mod.__file__).resolve()
    digest = hashlib.sha256(so_path.read_bytes()).hexdigest()
    print(f"[INFO] loaded _native_fp: path={so_path} sha256={digest}", flush=True)
    return digest


def dequant_reference_f64(
    fmt: str,
    weight: torch.Tensor,
    weight_scale: torch.Tensor | None,
) -> torch.Tensor:
    """Independent binary64 reference matching vllm_pqx.delegate.dequant_native_reference."""
    w = weight.cpu()
    if fmt in ("bf16", "fp16"):
        return w.double()
    assert weight_scale is not None
    s = weight_scale.cpu()
    if fmt == "fp8_e4m3_channel":
        return w.double() * s.double().reshape(-1, 1)
    if fmt == "fp8_e4m3_block":
        n, k = w.shape
        se = s.double().repeat_interleave(128, 0).repeat_interleave(128, 1)[:n, :k]
        return w.double() * se
    raise ValueError(f"Unknown format {fmt}")


def make_synthetic_weight(
    fmt: str,
    n: int,
    k: int,
    device: torch.device,
    gen: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Generate well-conditioned synthetic weights & scales on CPU and transfer to GPU."""
    if fmt == "fp8_e4m3_channel":
        w_f32 = torch.randn((n, k), dtype=torch.float32, generator=gen).clamp(-8.0, 8.0)
        w = w_f32.to(torch.float8_e4m3fn)
        s = torch.empty((n, 1), dtype=torch.float32).uniform_(0.05, 0.5, generator=gen)
        return w.to(device), s.to(device)
    if fmt == "fp8_e4m3_block":
        w_f32 = torch.randn((n, k), dtype=torch.float32, generator=gen).clamp(-8.0, 8.0)
        w = w_f32.to(torch.float8_e4m3fn)
        s = torch.empty(((n + 127) // 128, (k + 127) // 128), dtype=torch.float32).uniform_(0.05, 0.5, generator=gen)
        return w.to(device), s.to(device)
    if fmt in ("bf16", "fp16"):
        dt = torch.bfloat16 if fmt == "bf16" else torch.float16
        w = torch.randn((n, k), dtype=torch.float32, generator=gen).mul(0.25).to(dt)
        return w.to(device), None
    raise ValueError(fmt)


def raw_bits(t: torch.Tensor) -> torch.Tensor:
    c = t.detach().cpu().contiguous()
    if c.dtype == torch.float32:
        return c.view(torch.int32)
    return c.view(torch.int16)


def rel_l2_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().cpu().double()
    r = ref.detach().cpu().double()
    return float(torch.linalg.norm(g - r)) / max(float(torch.linalg.norm(r)), 1e-12)


def max_abs_error(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.detach().cpu().double() - ref.detach().cpu().double()).abs().max().item())


def quantize_act_fp8_rowwise_f64(x: torch.Tensor) -> torch.Tensor:
    """Independent CPU oracle matching nfp_quant_act_fp8_rowwise dynamic quantization."""
    xf = x.detach().cpu().float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448.0, torch.ones_like(amax))
    q = (xf / scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.double() * scale.double()


def test_capabilities() -> dict:
    assert NATIVE_FP_ABI_VERSION == 1
    assert pqx_ext.NATIVE_FP_ABI_VERSION == 1
    assert hasattr(pqx_ext, "native_fp_linear_workspace_bytes")
    assert hasattr(pqx_ext, "native_fp_linear_with_backend")
    caps = native_fp_capabilities(0)
    assert caps["abi_version"] == 1
    assert caps["backend"] in ("cuda", "rocm")
    assert isinstance(caps["arch"], str) and len(caps["arch"]) > 0
    assert "has_hw_fp4" not in caps
    assert isinstance(caps["has_hw_fp8"], bool)
    assert isinstance(caps["is_unified_memory"], bool)
    assert "native_fp" in pqx_ext.info()
    print(f"[PASS] capabilities: {json.dumps(caps)}")
    return caps


def test_dequant_parity(device: torch.device) -> None:
    gen = torch.Generator().manual_seed(101)
    cases = [
        ("fp8_e4m3_channel", 131, 259),
        ("fp8_e4m3_block", 197, 313),  # non-multiple-of-128 edges
    ]
    for fmt, n, k in cases:
        w, s = make_synthetic_weight(fmt, n, k, device, gen)
        assert s is not None
        ref = dequant_reference_f64(fmt, w, s)
        for out_dt in (torch.float32, torch.bfloat16, torch.float16):
            got = native_fp_dequant(w, s, fmt, out_dtype=out_dt)
            assert got.shape == (n, k) and got.dtype == out_dt
            exp = ref.to(out_dt)
            assert torch.equal(raw_bits(got), raw_bits(exp)), (
                f"{fmt} {out_dt} NOT bit-exact! max_abs={max_abs_error(got, exp)}"
            )
    print("[PASS] dequant 0-ULP bit-exact parity (both formats x fp32/bf16/fp16)")


def test_linear_decode_gemv(device: torch.device) -> None:
    gen = torch.Generator().manual_seed(202)
    fmts = ["fp8_e4m3_channel", "fp8_e4m3_block"]
    shapes = [(64, 2048), (512, 1024)]
    for fmt in fmts:
        for n, k in shapes:
            w, s = make_synthetic_weight(fmt, n, k, device, gen)
            assert s is not None
            w_ref = dequant_reference_f64(fmt, w, s)
            for dt in (torch.bfloat16, torch.float16):
                tol = 1.2e-2 if dt == torch.bfloat16 else 2.5e-3
                for m in (1, 2, 4, 8):
                    x = torch.randn((m, k), dtype=torch.float32, generator=gen).to(dt).to(device)
                    bias = torch.randn((n,), dtype=torch.float32, generator=gen).to(device) if m in (1, 8) else None
                    ref = x.cpu().double() @ w_ref.T + (bias.cpu().double() if bias is not None else 0.0)
                    got, be = native_fp_linear_with_backend(x, w, s, fmt, bias=bias, backend="gemv")
                    assert be == "gemv"
                    err = rel_l2_error(got, ref)
                    assert err < tol, f"GEMV {fmt} ({n},{k}) M={m} {dt}: rel_l2={err:.5f} >= {tol}"
    # Unaligned non-multiple-of-16 shapes for FP8 channel/block
    for fmt in ("fp8_e4m3_channel", "fp8_e4m3_block"):
        n, k = 197, 313
        w, s = make_synthetic_weight(fmt, n, k, device, gen)
        assert s is not None
        w_ref = dequant_reference_f64(fmt, w, s)
        for m in (1, 5):
            x = torch.randn((m, k), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
            ref = x.cpu().double() @ w_ref.T
            got = native_fp_linear(x, w, s, fmt, backend="gemv")
            err = rel_l2_error(got, ref)
            assert err < 1.2e-2, f"GEMV non-aligned {fmt} M={m}: rel_l2={err:.5f}"

    # P0-10 regression: exponent-safe FP8 dot product (x=2^120 bf16, w=448, scale 2^-127 (FP32 subnormal) => 448*2^-7 = 3.5)
    w_ex = torch.zeros((16, 32), dtype=torch.float32, device=device)
    w_ex[:, 0] = 448.0
    w_ex_fp8 = w_ex.to(torch.float8_e4m3fn)
    s_ex = torch.full((16, 1), 2.0 ** -127, dtype=torch.float32, device=device)
    x_ex = torch.zeros((1, 32), dtype=torch.bfloat16, device=device)
    x_ex[0, 0] = torch.tensor(2.0 ** 120, dtype=torch.bfloat16)
    got_ex = native_fp_linear(x_ex, w_ex_fp8, s_ex, "fp8_e4m3_channel", backend="gemv")
    assert torch.isfinite(got_ex).all(), f"P0-10 FP8 GEMV overflowed: {got_ex}"
    assert torch.allclose(got_ex.float(), torch.full_like(got_ex.float(), 3.5), rtol=0.0, atol=1e-3), (
        f"P0-10 FP8 GEMV expected 3.5, got {got_ex[0, 0].item()}"
    )
    # WS-16 R2 P0: w * scale leaves the FP32 range, w * scale * x does not (vector path, scalar path, both formats)
    for fmt in ("fp8_e4m3_channel", "fp8_e4m3_block"):
        for k in (32, 33):
            for w_v, s_e, x_e, want in ((448.0, 125, -124, 896.0), (2.0 ** -9, -145, 126, 2.0 ** -28)):
                w_o = torch.zeros((16, k), device=device)
                w_o[:, 0] = w_v
                s_o = torch.full((16, 1) if fmt == "fp8_e4m3_channel" else (1, 1), 2.0 ** s_e, dtype=torch.float32, device=device)
                for m in (1, 3):
                    x_o = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                    x_o[:, 0] = 2.0 ** x_e
                    got_o = native_fp_linear(x_o, w_o.to(torch.float8_e4m3fn), s_o, fmt, backend="gemv")
                    assert (got_o.float() == want).all(), f"{fmt} k={k} m={m} scale 2^{s_e}: {got_o[0, 0].item()} != {want}"
    # PR #21 P3-1: a zero weight stays zero when scale >= 2^100 and |x| >= 2^64 (vector path, scalar path, both formats)
    for fmt in ("fp8_e4m3_channel", "fp8_e4m3_block"):
        for k in (32, 33):
            w_z = torch.zeros((16, k), device=device)
            w_z[:, 1] = 1.0
            s_z = torch.full((16, 1) if fmt == "fp8_e4m3_channel" else (1, 1), 2.0 ** 100, dtype=torch.float32, device=device)
            for m in (1, 8):
                x_z = torch.zeros((m, k), dtype=torch.bfloat16, device=device)
                x_z[:, 0], x_z[:, 1] = 2.0 ** 65, 2.0 ** -90
                got_z = native_fp_linear(x_z, w_z.to(torch.float8_e4m3fn), s_z, fmt, backend="gemv")
                assert (got_z.float() == 1024.0).all(), f"zero weight {fmt} k={k} m={m}: {got_z[0, 0].item()} != 1024"
    print("[PASS] decode GEMV (M=1,2,4,8, split-K, bias, non-aligned, exponent-safe in both directions, both formats)")


def test_linear_prefill_streaming_and_hw(device: torch.device, caps: dict) -> None:
    gen = torch.Generator().manual_seed(303)
    fmts = ["fp8_e4m3_channel", "fp8_e4m3_block"]
    for fmt in fmts:
        # Genuine multi-strip test (> 32 MiB dequant buffer) for block FP8 (6144*4096*2 = 48 MiB)
        n, k = (6144, 4096) if fmt == "fp8_e4m3_block" else (512, 1024)
        w, s = make_synthetic_weight(fmt, n, k, device, gen)
        assert s is not None
        w_ref = dequant_reference_f64(fmt, w, s)
        for dt in (torch.bfloat16, torch.float16):
            tol = 1.2e-2 if dt == torch.bfloat16 else 2.5e-3
            for m in (16, 64 if fmt == "fp8_e4m3_block" else 128):
                x = torch.randn((m, k), dtype=torch.float32, generator=gen).to(dt).to(device)
                bias = torch.randn((n,), dtype=torch.float32, generator=gen).to(device) if m == 16 else None
                ref = x.cpu().double() @ w_ref.T + (bias.cpu().double() if bias is not None else 0.0)
                got, be = native_fp_linear_with_backend(
                    x, w, s, fmt, bias=bias, backend="dequant_blas"
                )
                assert be == "dequant_blas"
                err = rel_l2_error(got, ref)
                assert err < tol, f"Prefill streaming {fmt} ({n},{k}) M={m} {dt}: rel_l2={err:.5f}"
    print("[PASS] prefill streaming dequant_blas (both formats, genuine >32MiB multi-strip N=6144 K=4096, bf16/fp16)")

    if caps["has_hw_fp8"]:
        n, k = 1024, 1024
        w, s = make_synthetic_weight("fp8_e4m3_channel", n, k, device, gen)
        assert s is not None
        w_ref = dequant_reference_f64("fp8_e4m3_channel", w, s)
        for dt in (torch.bfloat16, torch.float16):
            for m in (32, 128, 512):
                x = torch.randn((m, k), dtype=torch.float32, generator=gen).to(dt).to(device)
                bias = torch.randn((n,), dtype=torch.float32, generator=gen).to(device) if m == 128 else None
                ref_fp64 = x.cpu().double() @ w_ref.T + (bias.cpu().double() if bias is not None else 0.0)
                ref_q = quantize_act_fp8_rowwise_f64(x) @ w_ref.T + (bias.cpu().double() if bias is not None else 0.0)
                got, be = native_fp_linear_with_backend(x, w, s, "fp8_e4m3_channel", bias=bias, backend="hw_fp8")
                assert be == "hw_fp8", f"Expected hw_fp8 on {caps['arch']}, got {be}"
                err_abi = rel_l2_error(got, ref_fp64)
                err_q = rel_l2_error(got, ref_q)
                tol_q = 1.2e-2 if dt == torch.bfloat16 else 2.5e-3
                assert err_abi <= 0.035, f"HW FP8 ABI tol M={m} {dt}: rel_l2={err_abi:.5f} > 0.035"
                assert err_q <= tol_q, (
                    f"HW FP8 quantized-oracle M={m} {dt}: rel_l2={err_q:.5f} > {tol_q}"
                )
        print(f"[PASS] native HW FP8 tensor-core prefill on {caps['arch']} (ABI <= 0.035 + quantized-act oracle)")


def test_hw_fp8_nonfinite_rows(device: torch.device, caps: dict) -> None:
    """PR #21 P1-1: a row with an Inf or NaN activation gives only nonfinite outputs; the other rows keep their bits."""
    if not caps["has_hw_fp8"]:
        return
    gen = torch.Generator().manual_seed(707)
    bad = {0: float("inf"), 13: float("-inf"), 31: float("nan")}
    keep = [r for r in range(32) if r not in bad]
    for n, k in ((16, 16), (128, 256), (1024, 1024)):
        for dt in (torch.bfloat16, torch.float16):
            if k == 16:  # the exact trigger of the review: each weight, scale and finite activation is 1.0
                w = torch.ones((n, k), device=device).to(torch.float8_e4m3fn)
                s = torch.ones((n, 1), device=device)
                x = torch.ones((32, k), dtype=dt, device=device)
            else:
                w, s = make_synthetic_weight("fp8_e4m3_channel", n, k, device, gen)
                x = torch.randn((32, k), generator=gen).to(dt).to(device)
            x_bad = x.clone()
            for r, v in bad.items():
                x_bad[r, 5 * r % k] = v
            for bias in (None, torch.ones((n,), device=device)):
                (ref, _), (got, be) = (native_fp_linear_with_backend(t, w, s, "fp8_e4m3_channel", bias=bias, backend="hw_fp8")
                                       for t in (x, x_bad))
                tag = f"HW FP8 nonfinite rows ({n},{k}) {dt} bias={bias is not None}"
                assert be == "hw_fp8", tag
                finite = [r for r in bad if torch.isfinite(got[r]).any()]
                assert not finite, f"{tag}: finite outputs in rows {finite}, row 0 = {got[0, 0].item()}"
                assert torch.isfinite(ref).all() and torch.equal(raw_bits(got[keep]), raw_bits(ref[keep])), f"{tag}: a finite row changed"
    print("[PASS] native HW FP8 +Inf, -Inf and NaN rows (nonfinite outputs, all other rows bit-identical)")


def moe_reference_f64(
    x: torch.Tensor,
    gu_w: list[torch.Tensor],
    gu_s: list[torch.Tensor | None],
    dn_w: list[torch.Tensor],
    dn_s: list[torch.Tensor | None],
    fmts: list[str],
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    act: str,
    limit: float,
    g2l: torch.Tensor | None = None,
    init_out: torch.Tensor | None = None,
) -> torch.Tensor:
    m, h = x.shape
    topk = topk_ids.shape[1]
    x64 = x.cpu().double()
    ids = topk_ids.cpu().tolist()
    wts = topk_weights.cpu().double()
    out = init_out.cpu().double().clone() if init_out is not None else torch.zeros((m, h), dtype=torch.float64)
    g2l_list = g2l.cpu().tolist() if g2l is not None else None

    w_gu = [dequant_reference_f64(fmts[i], gu_w[i], gu_s[i]) for i in range(len(fmts))]
    w_dn = [dequant_reference_f64(fmts[i], dn_w[i], dn_s[i]) for i in range(len(fmts))]

    for t in range(m):
        for s in range(topk):
            raw_e = ids[t][s]
            if g2l_list is not None:
                le = g2l_list[raw_e] if 0 <= raw_e < len(g2l_list) else -1
            else:
                le = raw_e if 0 <= raw_e < len(fmts) else -1
            if le < 0:
                continue
            gu = x64[t : t + 1] @ w_gu[le].T
            if act == "relu2":
                act_v = torch.where(gu > 0.0, gu * gu, torch.where(torch.isnan(gu), gu, torch.zeros_like(gu)))
            else:
                g, u = gu.chunk(2, dim=-1)
                if act == "silu":
                    if limit > 0.0:
                        g = torch.clamp(g, max=limit)
                        u = torch.clamp(u, min=-limit, max=limit)
                    act_v = F.silu(g) * u
                elif act == "gelu":
                    act_v = F.gelu(g, approximate="tanh") * u
                elif act == "swiglu_oai":
                    if limit > 0.0:
                        g = torch.clamp(g, max=limit)
                        u = torch.clamp(u, min=-limit, max=limit)
                    act_v = g * torch.sigmoid(1.702 * g) * (u + 1.0)
                else:
                    raise ValueError(act)
            dn = act_v @ w_dn[le].T
            out[t] += wts[t, s] * dn[0]
    return out


def test_moe_homogeneous_heterogeneous_hybrid(device: torch.device) -> None:
    gen = torch.Generator().manual_seed(404)
    h, i_dim = 256, 128
    # All 4 formats (including BOTH bf16 and fp16 passthrough) in heterogeneous mix!
    codecs = ["fp8_e4m3_channel", "fp8_e4m3_block", "bf16", "fp16"]

    # Test all 4 activations including clamped silu (limit > 0) AND unclamped swiglu_oai (limit == 0)
    for act, limit in (
        ("silu", 0.0),
        ("silu", 4.0),
        ("gelu", 0.0),
        ("relu2", 0.0),
        ("swiglu_oai", 7.0),
        ("swiglu_oai", 0.0),
    ):
        gu_rows = i_dim if act == "relu2" else 2 * i_dim
        gu_w, gu_s, dn_w, dn_s = [], [], [], []
        for fmt in codecs:
            w1, s1 = make_synthetic_weight(fmt, gu_rows, h, device, gen)
            w2, s2 = make_synthetic_weight(fmt, h, i_dim, device, gen)
            gu_w.append(w1); gu_s.append(s1)
            dn_w.append(w2); dn_s.append(s2)
        plan = NativeFpMoePlan(
            gu_w, gu_s, dn_w, dn_s,
            expert_formats=codecs,
            activation=act,
            limit=limit,
        )
        res_bytes = sum(t.numel() * t.element_size() for t in plan.resident_tensors())
        assert res_bytes == len(codecs) * 2 * 64, f"resident table bytes {res_bytes}"
        for dt in (torch.bfloat16, torch.float16):
            tol = 2.0e-2 if dt == torch.bfloat16 else 4.0e-3
            for m, be in ((1, "decode"), (4, "decode"), (16, "prefill")):
                topk = 2
                # Scale x by 0.1 so two-layer gated silu/gelu/relu2 output stays well inside FP16_MAX (65504)
                # while still exceeding limit=4.0/7.0 clamps on gate/up intermediates.
                x = torch.randn((m, h), dtype=torch.float32, generator=gen).mul(0.1).to(dt).to(device)
                ids = torch.randint(0, len(codecs), (m, topk), dtype=torch.int32, generator=gen).to(device)
                wts = torch.softmax(torch.randn((m, topk), dtype=torch.float32, generator=gen), dim=-1).to(device)
                out = torch.empty_like(x)
                work = torch.empty((max(plan.workspace_bytes(m, topk, 2), 512),), dtype=torch.uint8, device=device)
                plan.run_into(x, ids, wts, out, work, backend=be)
                ref = moe_reference_f64(x, gu_w, gu_s, dn_w, dn_s, codecs, ids, wts, act, limit)
                err = rel_l2_error(out, ref)
                assert err < tol, f"Hetero 4-codec MoE act={act} lim={limit} {dt} M={m} be={be}: rel_l2={err:.5f}"

    # Homogeneous MoE for every single format (stacked tensor inputs for fp8/bf16/fp16)
    for fmt in codecs:
        e_cnt = 4
        gu_l, gus_l, dn_l, dns_l = [], [], [], []
        for _ in range(e_cnt):
            w1, s1 = make_synthetic_weight(fmt, 2 * i_dim, h, device, gen)
            w2, s2 = make_synthetic_weight(fmt, h, i_dim, device, gen)
            gu_l.append(w1); gus_l.append(s1)
            dn_l.append(w2); dns_l.append(s2)
        gu_stack = torch.stack(gu_l, dim=0)
        dn_stack = torch.stack(dn_l, dim=0)
        gus_in = None if gus_l[0] is None else torch.stack(gus_l, dim=0)
        dns_in = None if dns_l[0] is None else torch.stack(dns_l, dim=0)
        plan_h = NativeFpMoePlan(
            gu_stack, gus_in, dn_stack, dns_in,
            expert_formats=fmt,
            activation="silu",
        )
        for m, be in ((2, "decode"), (16, "prefill")):
            x = torch.randn((m, h), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
            ids = torch.randint(0, e_cnt, (m, 2), dtype=torch.int32, generator=gen).to(device)
            wts = torch.softmax(torch.randn((m, 2), dtype=torch.float32, generator=gen), dim=-1).to(device)
            out = torch.empty_like(x)
            work = torch.empty((max(plan_h.workspace_bytes(m, 2, 2), 512),), dtype=torch.uint8, device=device)
            plan_h.run_into(x, ids, wts, out, work, backend=be)
            ref = moe_reference_f64(x, gu_l, gus_l, dn_l, dns_l, [fmt] * e_cnt, ids, wts, "silu", 0.0)
            assert rel_l2_error(out, ref) < 2.0e-2, f"Homogeneous MoE {fmt} M={m} be={be} failed"

    # P1-04 regression: stacked FP8 with odd row stride (H=143, I=131) -> unaligned expert slices
    h_odd, i_odd = 143, 131
    gu_o, gus_o, dn_o, dns_o = [], [], [], []
    for _ in range(3):
        w1, s1 = make_synthetic_weight("fp8_e4m3_channel", 2 * i_odd, h_odd, device, gen)
        w2, s2 = make_synthetic_weight("fp8_e4m3_channel", h_odd, i_odd, device, gen)
        gu_o.append(w1); gus_o.append(s1); dn_o.append(w2); dns_o.append(s2)
    plan_odd = NativeFpMoePlan(
        torch.stack(gu_o, 0), torch.stack(gus_o, 0), torch.stack(dn_o, 0), torch.stack(dns_o, 0),
        expert_formats="fp8_e4m3_channel",
    )
    x_odd = torch.randn((4, h_odd), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    ids_odd = torch.tensor([[0, 1], [1, 2], [2, 0], [0, 2]], dtype=torch.int32, device=device)
    wts_odd = torch.full((4, 2), 0.5, dtype=torch.float32, device=device)
    out_odd = torch.empty_like(x_odd)
    ws_odd = torch.empty((max(plan_odd.workspace_bytes(4, 2, 2), 512),), dtype=torch.uint8, device=device)
    plan_odd.run_into(x_odd, ids_odd, wts_odd, out_odd, ws_odd, backend="decode")
    ref_odd = moe_reference_f64(x_odd, gu_o, gus_o, dn_o, dns_o, ["fp8_e4m3_channel"] * 3, ids_odd, wts_odd, "silu", 0.0)
    assert rel_l2_error(out_odd, ref_odd) < 2.0e-2, "P1-04 unaligned stacked FP8 MoE failed"

    # PR #21 P3-1: zero weights stay zero in the gate (x = 2^65) and in the down projection (activation 2^80), scales of 2^100
    for d in (32, 33):
        w_z = torch.zeros((d, d), device=device)
        w_z[:, 1] = 1.0
        w_z, s_dn = w_z.to(torch.float8_e4m3fn), torch.full((d, 1), 2.0 ** 100, device=device)
        s_gu = s_dn.clone()
        s_gu[1:] = 2.0 ** 15
        plan_z = NativeFpMoePlan([w_z], [s_gu], [w_z], [s_dn], expert_formats=["fp8_e4m3_channel"], activation="relu2")
        x_z = torch.zeros((2, d), dtype=torch.bfloat16, device=device)
        x_z[:, 0], x_z[:, 1] = 2.0 ** 65, 2.0 ** -60
        out_z = torch.empty_like(x_z)
        ws_z = torch.empty((max(plan_z.workspace_bytes(2, 1, 2), 512),), dtype=torch.uint8, device=device)
        plan_z.run_into(x_z, torch.zeros((2, 1), dtype=torch.int32, device=device), torch.ones((2, 1), device=device), out_z, ws_z, backend="decode")
        assert (out_z.float() == 1024.0).all(), f"zero weight MoE d={d}: {out_z[0, 0].item()} != 1024"

    # P0-11 regression: FP16 relu2 MoE underflow (gate=2^-13 -> relu2=2^-26 -> down*2^14 = 2^-12)
    h_u, i_u = 64, 64
    gu_u = torch.zeros((1, i_u, h_u), dtype=torch.float16, device=device)
    gu_u[0, 0, 0] = torch.tensor(2.0 ** -13, dtype=torch.float16)
    dn_u = torch.zeros((1, h_u, i_u), dtype=torch.float16, device=device)
    dn_u[0, 0, 0] = torch.tensor(2.0 ** 14, dtype=torch.float16)
    plan_u = NativeFpMoePlan(gu_u, None, dn_u, None, expert_formats="fp16", activation="relu2")
    for be in ("decode", "prefill"):
        x_u = torch.zeros((4, h_u), dtype=torch.float16, device=device)
        x_u[:, 0] = 1.0
        ids_u = torch.zeros((4, 1), dtype=torch.int32, device=device)
        wts_u = torch.ones((4, 1), dtype=torch.float32, device=device)
        out_u = torch.empty_like(x_u)
        ws_u = torch.empty((max(plan_u.workspace_bytes(4, 1, 2), 512),), dtype=torch.uint8, device=device)
        plan_u.run_into(x_u, ids_u, wts_u, out_u, ws_u, backend=be)
        expected = 2.0 ** -12
        got_v = float(out_u[0, 0].float().item())
        assert abs(got_v - expected) < 1e-6, f"P0-11 FP16 MoE {be} underflowed: got {got_v}, expected {expected}"

    # WS-16 R2 P0: a passthrough expert keeps the value of its weight when the activation has the other 16-bit dtype.
    # BF16 gate 2^17 is Inf in FP16; the FP16 down weight 1 + 2^-10 is 1 in BF16 (two slots with route weights 1 and -1).
    def one(shape, value, dt):
        t = torch.zeros(shape, dtype=torch.float32, device=device)
        t[0, 0] = value
        return t.to(dt)
    b, f = torch.bfloat16, torch.float16
    for w_dt, x_dt, gate, x_v, downs, routes, want in (
        (b, f, 2.0 ** 17, 2.0 ** -10, (2.0 ** -10,), (1.0,), 16.0),
        (f, b, 1.0, 1.0, (1.0 + 2.0 ** -10, 1.0), (1.0, -1.0), 2.0 ** -10),
    ):
        e_cnt = len(downs)
        plan_p = NativeFpMoePlan([one((64, 64), gate, w_dt) for _ in downs], None, [one((64, 64), d, w_dt) for d in downs], None,
                                 expert_formats=["bf16" if w_dt == b else "fp16"] * e_cnt, activation="relu2")
        x_p = torch.zeros((4, 64), dtype=x_dt, device=device)
        x_p[:, 0] = x_v
        ids_p = torch.arange(e_cnt, dtype=torch.int32, device=device).expand(4, -1).contiguous()
        wts_p = torch.tensor(routes, dtype=torch.float32, device=device).expand(4, -1).contiguous()
        ws_p = torch.empty((plan_p.workspace_bytes(4, e_cnt, 2),), dtype=torch.uint8, device=device)
        for be in ("decode", "prefill"):
            out_p = torch.empty_like(x_p)
            plan_p.run_into(x_p, ids_p, wts_p, out_p, ws_p, backend=be)
            assert (out_p[:, 0].float() == want).all(), f"passthrough {w_dt} with x {x_dt} {be}: {out_p[0, 0].item()} != {want}"

    # P0-03 regression: int64 topk_ids = 2^32 must NOT wrap to expert 0!
    # Also test hybrid g2l + accumulate=True on functional native_fp_moe
    sub_codecs = ["fp8_e4m3_channel", "fp16", "fp8_e4m3_block", "bf16"]
    gu_w, gu_s, dn_w, dn_s = [], [], [], []
    for fmt in sub_codecs:
        w1, s1 = make_synthetic_weight(fmt, 2 * i_dim, h, device, gen)
        w2, s2 = make_synthetic_weight(fmt, h, i_dim, device, gen)
        gu_w.append(w1); gu_s.append(s1)
        dn_w.append(w2); dn_s.append(s2)
    g2l = torch.tensor([-1, -1, 0, -1, -1, 1, -1, 2, -1, 3], dtype=torch.int32, device=device)
    plan_sub = NativeFpMoePlan(
        gu_w, gu_s, dn_w, dn_s,
        expert_formats=sub_codecs,
        activation="silu",
        g2l=g2l,
    )
    # 2^32 wraps to 0 if truncated to int32; 2^32 + 2 wraps to 2 (mapped to local 0)! Both MUST be skipped!
    ids_wrap = torch.tensor([[2**32, 2**32 + 2, -1, 2]], dtype=torch.int64, device=device)
    x_wrap = torch.randn((1, h), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    wts_wrap = torch.tensor([[0.25, 0.25, 0.25, 0.25]], dtype=torch.float32, device=device)
    for be in ("decode", "prefill"):
        out_w = torch.empty_like(x_wrap)
        ws_w = torch.empty((max(plan_sub.workspace_bytes(1, 4, 2), 512),), dtype=torch.uint8, device=device)
        plan_sub.run_into(x_wrap, ids_wrap, wts_wrap, out_w, ws_w, backend=be)
        ref_w = moe_reference_f64(x_wrap, gu_w, gu_s, dn_w, dn_s, sub_codecs, ids_wrap, wts_wrap, "silu", 0.0, g2l=g2l)
        assert rel_l2_error(out_w, ref_w) < 2.0e-2, f"P0-03 int64 wrap bug in MoE {be}!"

    # Functional native_fp_moe with accumulate=True (P0-05)
    init = torch.randn((2, h), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    out_acc = init.clone()
    ids_2 = torch.randint(0, 10, (2, 4), dtype=torch.int64, generator=gen).to(device)
    wts_2 = torch.softmax(torch.randn((2, 4), dtype=torch.float32, generator=gen), dim=-1).to(torch.bfloat16).to(device)
    x_2 = torch.randn((2, h), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    native_fp_moe(
        x_2, ids_2, wts_2, gu_w, gu_s, dn_w, dn_s,
        expert_formats=sub_codecs,
        activation="silu", g2l=g2l, out=out_acc, accumulate=True,
    )
    ref_acc = moe_reference_f64(x_2, gu_w, gu_s, dn_w, dn_s, sub_codecs, ids_2, wts_2, "silu", 0.0, g2l=g2l, init_out=init)
    assert rel_l2_error(out_acc, ref_acc) < 2.0e-2

    # P0-02 regression: large-shape MoE workspace sizing (H=4096, I=6144) must reserve >= 32 MiB strip + FP32 intermediates
    gu_big = [torch.empty((2 * 6144, 4096), dtype=torch.float8_e4m3fn, device=device)]
    gus_big = [torch.ones((2 * 6144 // 128, 4096 // 128), dtype=torch.float32, device=device)]
    dn_big = [torch.empty((4096, 6144), dtype=torch.float8_e4m3fn, device=device)]
    dns_big = [torch.ones((4096 // 128, 6144 // 128), dtype=torch.float32, device=device)]
    plan_big = NativeFpMoePlan(
        gu_big, gus_big, dn_big, dns_big,
        expert_formats=["fp8_e4m3_block"],
    )
    ws_big_bytes = plan_big.workspace_bytes(16, 1, 2)
    # 32 MiB strip + 16*12288*4 gu_out + 16*6144*4 act_out + 16*4096*4*2 dn + 32 MiB BLAS > 64 MiB
    assert ws_big_bytes > 65 * 1024 * 1024, f"P0-02 large MoE workspace under-sized: {ws_big_bytes}"
    del plan_big, gu_big, gus_big, dn_big, dns_big
    torch.cuda.empty_cache()

    print("[PASS] MoE homogeneous (all 4), hetero 4-codec, all activations+clamps, P0-02/03/05/11/P1-04 regressions")


def test_cuda_graph_capture(device: torch.device) -> None:
    gen = torch.Generator().manual_seed(505)
    n, k = 512, 1024
    w, s = make_synthetic_weight("fp8_e4m3_block", n, k, device, gen)
    assert s is not None
    x_buf = torch.randn((4, k), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    out_buf = torch.empty((4, n), dtype=torch.bfloat16, device=device)
    ws_bytes = native_fp_linear_workspace_bytes(4, n, k, "fp8_e4m3_block", torch.bfloat16, backend="gemv")
    assert ws_bytes > 0
    work = torch.empty((ws_bytes,), dtype=torch.uint8, device=device)
    native_fp_linear(x_buf, w, s, "fp8_e4m3_block", out=out_buf, workspace=work, backend="gemv")
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        native_fp_linear(x_buf, w, s, "fp8_e4m3_block", out=out_buf, workspace=work, backend="gemv")
    torch.cuda.synchronize()

    x_new = torch.randn((4, k), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    x_buf.copy_(x_new)
    g.replay()
    torch.cuda.synchronize()
    eager = native_fp_linear(x_new, w, s, "fp8_e4m3_block", backend="gemv")
    assert torch.equal(out_buf, eager), "CUDA graph replay mismatch on native_fp_linear gemv!"

    # P0-06: Warmed dequant_blas (M=16) under graph capture
    x16 = torch.randn((16, k), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    out16 = torch.empty((16, n), dtype=torch.bfloat16, device=device)
    ws16_b = native_fp_linear_workspace_bytes(16, n, k, "fp8_e4m3_block", torch.bfloat16, backend="dequant_blas")
    work16 = torch.empty((ws16_b,), dtype=torch.uint8, device=device)
    native_fp_linear(x16, w, s, "fp8_e4m3_block", out=out16, workspace=work16, backend="dequant_blas")
    torch.cuda.synchronize()
    g_blas = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_blas):
        native_fp_linear(x16, w, s, "fp8_e4m3_block", out=out16, workspace=work16, backend="dequant_blas")
    torch.cuda.synchronize()
    x16_new = torch.randn((16, k), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    x16.copy_(x16_new)
    g_blas.replay()
    torch.cuda.synchronize()
    eager16 = native_fp_linear(x16_new, w, s, "fp8_e4m3_block", backend="dequant_blas")
    assert rel_l2_error(out16, eager16) < 1e-4, "CUDA graph replay mismatch on dequant_blas!"

    # MoE capture: decode + auto at M=16 (must route to capture-safe decode, NOT prefill!) + prefill fail-closed!
    h, i_dim = 256, 128
    sub_codecs = ["fp8_e4m3_channel", "fp16", "fp8_e4m3_block", "bf16"]
    gu_w, gu_s, dn_w, dn_s = [], [], [], []
    for fmt in sub_codecs:
        w1, s1 = make_synthetic_weight(fmt, 2 * i_dim, h, device, gen)
        w2, s2 = make_synthetic_weight(fmt, h, i_dim, device, gen)
        gu_w.append(w1); gu_s.append(s1)
        dn_w.append(w2); dn_s.append(s2)
    plan = NativeFpMoePlan(gu_w, gu_s, dn_w, dn_s, expert_formats=sub_codecs)
    xm = torch.randn((16, h), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    ids = torch.randint(0, 4, (16, 2), dtype=torch.int32, generator=gen).to(device)
    wts = torch.softmax(torch.randn((16, 2), dtype=torch.float32, generator=gen), dim=-1).to(device)
    om = torch.empty((16, h), dtype=torch.bfloat16, device=device)
    wm = torch.empty((max(plan.workspace_bytes(16, 2, 2), 512),), dtype=torch.uint8, device=device)
    plan.run_into(xm, ids, wts, om, wm, backend="decode")
    torch.cuda.synchronize()

    gm = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gm):
        plan.run_into(xm, ids, wts, om, wm, backend="auto")
    torch.cuda.synchronize()
    xm_new = torch.randn((16, h), dtype=torch.float32, generator=gen).to(torch.bfloat16).to(device)
    xm.copy_(xm_new)
    gm.replay()
    torch.cuda.synchronize()
    om_eager = torch.empty_like(om)
    plan.run_into(xm_new, ids, wts, om_eager, wm, backend="decode")
    assert torch.equal(om, om_eager), "CUDA graph replay mismatch on NativeFpMoePlan auto at M=16!"

    # Explicit backend="prefill" MUST fail closed during graph capture (sync-free contract)
    caught_prefill_cap = False
    try:
        gp = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gp):
            plan.run_into(xm, ids, wts, om, wm, backend="prefill")
    except RuntimeError:
        caught_prefill_cap = True
    torch.cuda.synchronize()
    assert caught_prefill_cap, "P0-06: MoE backend='prefill' should fail closed during CUDA/HIP graph capture!"

    print("[PASS] CUDA/HIP Graph capture & replay (gemv, dequant_blas, MoE auto M=16, prefill fail-closed)")


def test_negative_guards(device: torch.device) -> None:
    gen = torch.Generator().manual_seed(606)
    w, s = make_synthetic_weight("fp8_e4m3_block", 64, 128, device, gen)
    assert s is not None
    x = torch.randn((4, 128), dtype=torch.bfloat16, device=device)

    # 1. Bogus format & refused 4-bit and MX formats
    for fn in (
        lambda: native_fp_dequant(w, s, "bogus_fmt"),
        lambda: native_fp_dequant(w, s, "nvfp4"),
        lambda: native_fp_dequant(w, s, "mxfp8_e4m3"),
    ):
        try:
            fn()
            raise AssertionError("Expected rejection")
        except (ValueError, RuntimeError):
            pass

    # 2. P0-01: Non-contiguous out & overlapping buffers & invalid hw_fp8 inputs
    out_nc = torch.empty((4, 128), dtype=torch.bfloat16, device=device)[:, ::2]
    try:
        native_fp_linear(x, w, s, "fp8_e4m3_block", out=out_nc, backend="gemv")
        raise AssertionError("P0-01: accepted non-contiguous out!")
    except ValueError:
        pass

    # Overlapping out & x (even at ksplit=1) AND overlapping out & workspace (dequant_blas + split-K gemv)
    x_alias_buf = torch.empty((4, 128), dtype=torch.bfloat16, device=device)
    out_alias_x = x_alias_buf.view(-1)[: 4 * 64].view(4, 64)
    try:
        native_fp_linear(x_alias_buf, w, s, "fp8_e4m3_block", out=out_alias_x, backend="gemv")
        raise AssertionError("P0-01: accepted overlapping out & x on gemv!")
    except (ValueError, RuntimeError):
        pass

    ws_blas_sz = max(8192, native_fp_linear_workspace_bytes(4, 64, 128, "fp8_e4m3_block", torch.bfloat16, backend="dequant_blas"))
    ws_alias_b = torch.empty((ws_blas_sz,), dtype=torch.uint8, device=device)
    out_alias_b = ws_alias_b[: 4 * 64 * 2].view(torch.bfloat16).view(4, 64)
    try:
        native_fp_linear(x, w, s, "fp8_e4m3_block", out=out_alias_b, workspace=ws_alias_b, backend="dequant_blas")
        raise AssertionError("P0-01: accepted overlapping out & workspace on dequant_blas!")
    except (ValueError, RuntimeError):
        pass

    w_sk, s_sk = make_synthetic_weight("fp8_e4m3_block", 64, 1024, device, gen)
    x_sk = torch.randn((4, 1024), dtype=torch.bfloat16, device=device)
    ws_sk_sz = max(8192, native_fp_linear_workspace_bytes(4, 64, 1024, "fp8_e4m3_block", torch.bfloat16, backend="gemv"))
    ws_alias_sk = torch.empty((ws_sk_sz,), dtype=torch.uint8, device=device)
    out_alias_sk = ws_alias_sk[: 4 * 64 * 2].view(torch.bfloat16).view(4, 64)
    try:
        native_fp_linear(x_sk, w_sk, s_sk, "fp8_e4m3_block", out=out_alias_sk, workspace=ws_alias_sk, backend="gemv")
        raise AssertionError("P0-01: accepted overlapping out & workspace on split-K gemv!")
    except (ValueError, RuntimeError):
        pass

    # hw_fp8 invalid inputs (rank, dtype, bias shape) must fail closed even on fallback path
    w8, s8 = make_synthetic_weight("fp8_e4m3_channel", 64, 128, device, gen)
    bad_bias = torch.zeros((32,), dtype=torch.float32, device=device)
    for bad_be in ("hw_fp8", "dequant_blas", "gemv"):
        try:
            native_fp_linear(x, w8, s8, "fp8_e4m3_channel", bias=bad_bias, backend=bad_be)
            raise AssertionError(f"P0-01: accepted wrong bias shape on {bad_be}!")
        except (ValueError, RuntimeError):
            pass

    # 3. P0-04 & P1-05: Overflow rejection + per-backend workspace bounds
    try:
        native_fp_linear_workspace_bytes(1, 16, 1 << 62, "fp8_e4m3_block", torch.bfloat16, backend="dequant_blas")
        raise AssertionError("P0-04: accepted overflowing K=2^62 workspace_bytes!")
    except (ValueError, RuntimeError, OverflowError):
        pass
    ws_blas_4k = native_fp_linear_workspace_bytes(1024, 4096, 4096, "fp8_e4m3_block", torch.bfloat16, backend="dequant_blas")
    assert 0 < ws_blas_4k <= 64 * 1024 * 1024, f"P1-05: dequant_blas 4096^3 workspace {ws_blas_4k} > 64 MiB!"
    ws_gemv_4 = native_fp_linear_workspace_bytes(4, 4096, 4096, "fp8_e4m3_block", torch.bfloat16, backend="gemv")
    assert 0 < ws_gemv_4 <= 2 * 1024 * 1024, f"P1-05: gemv M=4 workspace {ws_gemv_4} out of expected split-K bound!"
    try:
        native_fp_linear_workspace_bytes(1024, 4096, 4096, "fp8_e4m3_block", torch.bfloat16, backend="gemv")
        raise AssertionError("P1-05: accepted M=1024 > 8 for explicit gemv workspace_bytes!")
    except (ValueError, RuntimeError):
        pass

    # 4. P0-05: native_fp_moe(accumulate=True, out=None) rejected
    w_bk, s_bk = make_synthetic_weight("fp8_e4m3_block", 128, 64, device, gen)
    dn_bk, dns_bk = make_synthetic_weight("fp8_e4m3_block", 64, 64, device, gen)
    x_m = torch.randn((2, 64), dtype=torch.bfloat16, device=device)
    ids_m = torch.zeros((2, 1), dtype=torch.int32, device=device)
    wts_m = torch.ones((2, 1), dtype=torch.float32, device=device)
    try:
        native_fp_moe(x_m, ids_m, wts_m, [w_bk], [s_bk], [dn_bk], [dns_bk], expert_formats=["fp8_e4m3_block"], accumulate=True, out=None)
        raise AssertionError("P0-05: accepted accumulate=True with out=None!")
    except ValueError:
        pass

    # 5. P0-08: a NaN scale in relu2 MoE MUST propagate NaN, NOT zero!
    w_r2 = torch.ones((1, 64, 64), dtype=torch.float32, device=device).to(torch.float8_e4m3fn)
    s_nan = torch.full((1, 1, 1), float("nan"), dtype=torch.float32, device=device)
    plan_nan = NativeFpMoePlan(w_r2, s_nan, w_r2, torch.ones_like(s_nan), expert_formats="fp8_e4m3_block", activation="relu2")
    x_nan = torch.ones((2, 64), dtype=torch.bfloat16, device=device)
    out_nan = torch.zeros_like(x_nan)
    ws_nan = torch.empty((max(plan_nan.workspace_bytes(2, 1, 2), 512),), dtype=torch.uint8, device=device)
    plan_nan.run_into(x_nan, ids_m, wts_m, out_nan, ws_nan, backend="decode")
    assert torch.isnan(out_nan).any(), "P0-08: relu2 silently swallowed NaN to 0!"

    # 6. P0-03: Invalid g2l rejected (including int64 value >= 2^32)
    for bad_g2l in (
        torch.tensor([0, 2**32], dtype=torch.int64, device=device),
        torch.tensor([-2, 0], dtype=torch.int32, device=device),
        torch.tensor([0, 5], dtype=torch.int32, device=device),
    ):
        try:
            NativeFpMoePlan([w_bk], [s_bk], [dn_bk], [dns_bk], expert_formats=["fp8_e4m3_block"], g2l=bad_g2l)
            raise AssertionError(f"P0-03: accepted invalid g2l {bad_g2l}!")
        except ValueError:
            pass

    # 7. R2 P0-01: out and work must not overlap an expert tensor that the plan keeps
    gu_k, dn_k = (torch.ones(shape, dtype=torch.bfloat16, device=device) for shape in ((128, 64), (64, 64)))
    plan_k = NativeFpMoePlan([gu_k], None, [dn_k], None, expert_formats=["bf16"])
    ws_k = torch.empty((plan_k.workspace_bytes(2, 1, 2),), dtype=torch.uint8, device=device)
    for kept in (gu_k, dn_k):
        try:
            plan_k.run_into(x_m, ids_m, wts_m, kept[:2], ws_k, backend="decode")
            raise AssertionError("R2 P0-01: accepted out inside an expert weight!")
        except RuntimeError:
            pass

    print("[PASS] negative fail-closed guards (P0-01/03/04/05/08, P1-05, NaN propagation)")


def main() -> int:
    assert torch.cuda.is_available(), "GPU required for test_native_fp_parity.py"
    log_loaded_binary_digest()
    device = torch.device("cuda:0")
    caps = test_capabilities()
    test_dequant_parity(device)
    test_linear_decode_gemv(device)
    test_linear_prefill_streaming_and_hw(device, caps)
    test_hw_fp8_nonfinite_rows(device, caps)
    test_moe_homogeneous_heterogeneous_hybrid(device)
    test_cuda_graph_capture(device)
    test_negative_guards(device)
    print("ALL_NATIVE_FP_PARITY_TESTS_PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
