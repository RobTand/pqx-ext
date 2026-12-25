#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU test of the WS-21 branches of Utq1MoePlan that tests/utq_oracle.py does not reach: passes of 513 to 4,096 rows,
uneven passes, shared_su_mode 1 and 2 with more than one expert, the route histogram and the M = 1 path.

Usage: python tests/test_utq_moe_ws21.py [--out RESULT.json] [--gelu-dump FILE.pt], or pytest tests/test_utq_moe_ws21.py.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch
from pqx_ext import _utq


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def align256(n: int) -> int:
    return ((n + 255) // 256) * 256


def exact_layout_bytes(E: int, H: int, I: int, topk: int, M: int, max_pass: int, *, R: int = 3, shared_su_mode: int = 0) -> int:
    """The bytes of one pass of min(M, max_pass) rows: the gate/up operands start at y, the down operands follow y."""
    pass_rows = min(M, max_pass)
    S, Ia, hp = pass_rows * topk, (I + 127) // 128 * 128, (H + 127) // 128 * 128
    y = align256((E + 1) * 4) + align256(S * 4) + align256(S * 8) + align256(S * Ia * 4)
    a16 = y + align256(S * H * 4)
    if M <= 8 or M * topk <= 4 * E:
        return a16
    gu_a16 = pass_rows * hp * 2 if shared_su_mode == 2 else S * hp * 2 if shared_su_mode == 1 else S * (R - 1) * hp * 2
    return max(y + align256(gu_a16), a16 + align256(S * Ia * 2))


def observe_moe_launches(plan, x, ids, w, ws_bytes: int) -> dict:
    """Observable oracle: count kernel launches and extract Chrome-trace grid shapes for a single plan.run_into call."""
    M, H = x.shape
    work = torch.empty(max(ws_bytes, 256), dtype=torch.uint8, device="cuda")
    out = torch.empty(M, H, dtype=x.dtype, device="cuda")
    plan.run_into(x, ids, w, out, work)
    torch.cuda.synchronize()
    with tempfile.TemporaryDirectory() as td:
        trace_path = Path(td) / "trace.json"
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize()
            plan.run_into(x, ids, w, out, work)
            torch.cuda.synchronize()
            # ROCm 10.1 librocprofiler-sdk/Kineto filters GPU events against CPU session_end_us with ~1 ms
            # clock-domain skew; after explicit GPU sync, keep the profiler window open 5 ms so short traces
            # are never clipped at profiler_stop.
            if getattr(torch.version, "hip", None) is not None:
                time.sleep(0.005)
        prof.export_chrome_trace(str(trace_path))
        trace = json.loads(trace_path.read_text())
    counts: dict[str, int] = {}
    rowexp_timed: list[tuple[float, tuple[int, int]]] = []
    for evt in trace.get("traceEvents", []):
        if evt.get("cat") not in ("kernel", "gpu_kernel"):
            continue
        name = str(evt.get("name", ""))
        for tag in ("utq_moe_route", "utq_moe_rowexp", "utq_moe_gu_lo_r1", "utq_moe_down_lo_r1",
                    "utq_moe_down_reduce_lo_r1", "utq_moe_reduce"):
            if tag in name:
                counts[tag] = counts.get(tag, 0) + 1
        if "utq_moe_rowexp" in name:
            grid = (evt.get("args") or {}).get("grid")
            if isinstance(grid, (list, tuple)) and len(grid) >= 2:
                rowexp_timed.append((float(evt.get("ts", 0.0)), (int(grid[0]), int(grid[1]))))
    rowexp_timed.sort(key=lambda item: item[0])
    rowexp_grids = [g for _, g in rowexp_timed]
    return {"counts": counts, "rowexp_grids": rowexp_grids}


def count_route_launches(plan, x, ids, w, ws_bytes: int) -> int:
    """Observable oracle: count utq_moe_route kernel launches for a single plan.run_into call."""
    return observe_moe_launches(plan, x, ids, w, ws_bytes)["counts"].get("utq_moe_route", 0)


def tensor_sha256(t: torch.Tensor) -> str:
    return hashlib.sha256(t.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()


def bit_diff_count(a: torch.Tensor, b: torch.Tensor) -> int:
    assert a.shape == b.shape and a.dtype == b.dtype, f"mismatch {a.shape}/{a.dtype} vs {b.shape}/{b.dtype}"
    ua = a.detach().cpu().contiguous().view(torch.uint8)
    ub = b.detach().cpu().contiguous().view(torch.uint8)
    return int((ua != ub).sum().item())


def make_plan(E: int, H: int, I: int, topk: int, *, act: str = "silu", limit: float = 0.0,
              k2: int = 8, su_mode: str = "distinct", alias_su: bool = False,
              dtype=torch.bfloat16, seed: int = 12345, extra_distinct_expert: bool = False,
              codecs=None, rots=None, sdts=None):
    """Build deterministic Utq1MoePlan; extra_distinct_expert adds 1 unrouted expert to force shared_su_mode=0."""
    R = 2 if act == "relu2_no_mul" else 3
    gen = torch.Generator(device="cpu").manual_seed(seed)

    # Draw RNG strictly for experts 0..E-1 first so extra_distinct_expert=True preserves identical weights on 0..E-1!
    base_su_h = (torch.randn(H, generator=gen, dtype=torch.float32) * 0.25 + 1.0).to(dtype).cuda()
    su_h_all = (torch.randn((E, 2, H), generator=gen, dtype=torch.float32) * 0.2 + 1.0).to(dtype).cuda()
    su_i_all = (torch.randn((E, I), generator=gen, dtype=torch.float32) * 0.2 + 1.0).to(dtype).cuda()
    sv_i_all = (torch.randn((E, 2, I), generator=gen, dtype=torch.float32) * 0.03).to(dtype).cuda()
    sv_h_all = (torch.randn((E, H), generator=gen, dtype=torch.float32) * 0.03).to(dtype).cuda()

    tr_l, su_l, sv_l, cod_l, k2_l, rot_l = [], [], [], [], [], []
    shared_layer_alias = None
    for e in range(E):
        e_gu_alias = None
        for r in range(R):
            idx = e * R + r
            down = (r == R - 1)
            codec = 1 if codecs is None else codecs[idx % len(codecs)]
            rot = 0 if rots is None else rots[idx % len(rots)]
            sdt = dtype if sdts is None else sdts[idx % len(sdts)]
            K, N = (I, H) if down else (H, I)
            Kp = K if codec == 1 else ((K + 127) // 128) * 128
            Np = N if codec == 1 else ((N + 127) // 128) * 128
            t = torch.randint(-32768, 32767, (Kp // 16, Np // 16, 8 * k2), generator=gen, dtype=torch.int16).cuda()

            if down:
                su_vals = su_i_all[e].to(sdt)
                if Kp > K:
                    su_vals = torch.cat([su_vals, torch.ones(Kp - K, dtype=sdt, device="cuda")])
                su_t = su_vals.contiguous()
            elif su_mode == "shared_layer":
                if alias_su:
                    if shared_layer_alias is None:
                        shared_layer_alias = base_su_h.to(sdt).contiguous()
                    su_t = shared_layer_alias
                else:
                    su_t = base_su_h.to(sdt).clone().contiguous()
            elif su_mode == "shared_gu":
                if alias_su:
                    if r == 0:
                        e_gu_alias = su_h_all[e, 0].to(sdt).contiguous()
                    su_t = e_gu_alias
                else:
                    su_t = su_h_all[e, 0].to(sdt).clone().contiguous()
            else:
                su_vals = su_h_all[e, r].to(sdt)
                if Kp > K:
                    su_vals = torch.cat([su_vals, torch.ones(Kp - K, dtype=sdt, device="cuda")])
                su_t = su_vals.contiguous()

            sv_vals = (sv_h_all[e] if down else sv_i_all[e, r]).to(sdt)
            if Np > N:
                sv_vals = torch.cat([sv_vals, torch.zeros(Np - N, dtype=sdt, device="cuda")])
            sv_t = sv_vals.contiguous()

            tr_l.append(t); su_l.append(su_t); sv_l.append(sv_t)
            cod_l.append(codec); k2_l.append(k2); rot_l.append(rot)

    E_tot = E
    if extra_distinct_expert:
        E_tot = E + 1
        for r in range(R):
            down = (r == R - 1)
            K, N = (I, H) if down else (H, I)
            t = torch.zeros((K // 16, N // 16, 8 * k2), dtype=torch.int16, device="cuda")
            # Distinct gate vs up vs layer su on the unrouted extra expert forces shared_su_mode=0
            su_t = (torch.ones(K, dtype=dtype, device="cuda") * (1.5 + 0.5 * r)).contiguous()
            sv_t = torch.zeros(N, dtype=dtype, device="cuda").contiguous()
            tr_l.append(t); su_l.append(su_t); sv_l.append(sv_t)
            cod_l.append(1); k2_l.append(k2); rot_l.append(0)

    g2l = torch.arange(E_tot, dtype=torch.int64, device="cuda")
    plan = _utq.Utq1MoePlan(tr_l, su_l, sv_l, cod_l, k2_l, rot_l, g2l, H, I, topk, act, limit)
    return plan, (tr_l, su_l, sv_l, g2l)


def run_plan(plan, x, ids, w, ws_bytes=None):
    M, H = x.shape
    need = plan.workspace_bytes(M)
    work = torch.empty(max(ws_bytes or need, 256), dtype=torch.uint8, device="cuda")
    out = torch.empty(M, H, dtype=x.dtype, device="cuda")
    plan.run_into(x, ids, w, out, work)
    torch.cuda.synchronize()
    return out, need


def check_dynamic_pass_rows():
    """The output does not depend on the pass size, and a buffer gives the number of passes that its bytes allow (one utq_moe_route
    launch per pass). One byte less than a pass of min(M, 512) rows is refused."""
    gen = torch.Generator(device="cpu").manual_seed(102)
    results = []
    shapes = dict(distinct=(0, dict(E=64, H=512, I=256, topk=4)),
                  f16_shared_layer=(2, dict(E=32, H=512, I=256, topk=4, su_mode="shared_layer", dtype=torch.float16)),
                  shared_gu=(1, dict(E=32, H=512, I=256, topk=4, su_mode="shared_gu")),
                  relu2=(0, dict(E=32, H=256, I=512, topk=4, act="relu2_no_mul")),
                  unaligned_HI=(0, dict(E=32, H=192, I=192, topk=4)),
                  tiny_16=(0, dict(E=16, H=16, I=16, topk=4)),
                  rotated_legacy=(0, dict(E=16, H=256, I=256, topk=4, codecs=[0, 1, 1], rots=[1, 0, 0])),
                  one_hot_expert=(0, dict(E=16, H=256, I=256, topk=4)))
    for tag, (mode, kw) in shapes.items():
        plan, _keep = make_plan(seed=101, **kw)
        E, H, I, topk, dt = kw["E"], kw["H"], kw["I"], kw["topk"], kw.get("dtype", torch.bfloat16)
        nbytes = lambda M, p: exact_layout_bytes(E, H, I, topk, M, p, R=2 if tag == "relu2" else 3, shared_su_mode=mode)
        ms = (512, 513, 1025, 2048, 2049, 4095, 4096, 4097, 8192, 8193) if tag == "distinct" else (1025,)
        for M in ms:
            x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.5).to(dt).cuda()
            ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
            if tag == "one_hot_expert":
                ids[:, 0] = 3                                   # many chunks of one expert, the last one with few slots
            w = torch.softmax(torch.randn((M, topk), generator=gen, dtype=torch.float32), dim=-1).cuda()
            assert plan.workspace_bytes(M) == nbytes(M, 2048), f"{tag} M={M}: {plan.workspace_bytes(M)} != {nbytes(M, 2048)}"
            ref, _ = run_plan(plan, x, ids, w, ws_bytes=nbytes(M, 512))
            launches = {}
            for p in (512, 700, 1024, 2048, 4096):
                out, _ = run_plan(plan, x, ids, w, ws_bytes=nbytes(M, p))
                d = bit_diff_count(ref, out)
                assert d == 0, f"{tag} M={M} pass {p}: {d} bytes differ"
                launches[p] = count_route_launches(plan, x, ids, w, nbytes(M, p))
                assert launches[p] == -(-M // min(M, p)), f"{tag} M={M} pass {p}: {launches[p]} passes"
            min_bytes = nbytes(M, 512)
            # Exact min_bytes - 1 shortage on a 256-byte-aligned base pointer must be refused
            short_buf = torch.empty(min_bytes, dtype=torch.uint8, device="cuda")[:min_bytes - 1]
            out_short = torch.empty(M, H, dtype=dt, device="cuda")
            try:
                plan.run_into(x, ids, w, out_short, short_buf)
            except RuntimeError as exc:
                assert "the call needs" in str(exc)
            else:
                raise AssertionError(f"{tag} M={M}: a buffer of min_bytes - 1 was accepted")
            results.append({"case": tag, "M": M, "workspace": plan.workspace_bytes(M), "launches": launches, "diff": 0})
    return results


def check_route_histogram_edge_cases():
    """Test E=1, E=1024, duplicates, inactive/remote/zero-weight slots, F32+H16 M=513, determinism."""
    results = []
    gen = torch.Generator(device="cpu").manual_seed(201)

    # 1. E=1024 (max allowed E in utq_moe_route shared memory!)
    E, H, I, topk, M = 1024, 128, 128, 4, 600
    # Fast plan construction for E=1024
    tr_base = torch.randint(-32768, 32767, (H // 16, I // 16, 64), generator=gen, dtype=torch.int16).cuda()
    su_base = torch.ones(H, dtype=torch.bfloat16, device="cuda")
    sv_base = (torch.ones(I, dtype=torch.bfloat16, device="cuda") * 0.05)
    tr_l = [tr_base] * (E * 3)
    su_l = [su_base] * (E * 3)
    sv_l = [sv_base] * (E * 3)
    g2l = torch.arange(E, dtype=torch.int64, device="cuda")
    plan1024 = _utq.Utq1MoePlan(tr_l, su_l, sv_l, [1] * (E * 3), [8] * (E * 3), [0] * (E * 3), g2l, H, I, topk, "silu", 0.0)
    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
    # Inject edge slots: expert 0, expert 1023, negative id, out-of-range id, duplicates
    ids[0] = torch.tensor([0, 1023, 1023, 0], dtype=torch.int32, device="cuda")
    ids[1] = torch.tensor([-1, 1024, 512, 512], dtype=torch.int32, device="cuda")
    w = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda()
    w[2, :] = 0.0  # all zero weights -> output must be exact 0
    out1, _ = run_plan(plan1024, x, ids, w)
    out2, _ = run_plan(plan1024, x, ids, w)
    assert bit_diff_count(out1, out2) == 0, "E=1024 nondeterministic"
    assert (out1[2] == 0).all().item(), "E=1024 zero-weight token not zero"
    # F32 mode at M=513 (513*4 = 2052 <= 4*1024): two passes from the smallest buffer
    out_513, _ = run_plan(plan1024, x[:513], ids[:513], w[:513], ws_bytes=exact_layout_bytes(E, H, I, topk, 513, 512))
    out_513_b, _ = run_plan(plan1024, x[:513], ids[:513], w[:513])
    assert bit_diff_count(out_513, out_513_b) == 0
    # Row 512 of M=513 must bit-match standalone M=1 on row 512
    out_row512, _ = run_plan(plan1024, x[512:513], ids[512:513], w[512:513])
    d_rem = bit_diff_count(out_513[512:513], out_row512)
    assert d_rem == 0, f"M=513 F32 row 512 != M=1: {d_rem}"
    results.append({"case": "E1024_M600_M513_f32_rem", "diff": d_rem, "ok": True})

    # 2. E=1, E=33, E=65 (edge block partitioning for 32-block parallel route histogram)
    for E_edge in (1, 33, 65):
        topk_e = 2 if E_edge == 1 else 4
        M_edge = max(16, (4 * E_edge) // topk_e + 16)
        p_e, _ke = make_plan(E_edge, 256, 128, topk_e, seed=202 + E_edge)
        x_e = (torch.randn((M_edge, 256), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
        ids_e = torch.randint(0, E_edge, (M_edge, topk_e), generator=gen, dtype=torch.int32).cuda()
        ids_e[0] = torch.tensor(([0, 0] if topk_e == 2 else [0, E_edge - 1, E_edge - 1, 0]), dtype=torch.int32, device="cuda")
        ids_e[3, 1] = -1
        w_e = torch.rand((M_edge, topk_e), generator=gen, dtype=torch.float32).cuda()
        o1a, _ = run_plan(p_e, x_e, ids_e, w_e)
        o1b, _ = run_plan(p_e, x_e, ids_e, w_e)
        assert bit_diff_count(o1a, o1b) == 0, f"E={E_edge} nondeterministic"
        # Compare row 0 of routed F32 (4*M_routed*topk > E and M_routed*topk <= 4*E) against standalone direct M=1!
        M_routed = max(2, E_edge // (4 * topk_e) + 1)
        o_mr, ws_mr = run_plan(p_e, x_e[:M_routed], ids_e[:M_routed], w_e[:M_routed])
        o_m1, ws_m1 = run_plan(p_e, x_e[:1], ids_e[:1], w_e[:1])
        assert bit_diff_count(o_mr[:1], o_m1) == 0, f"E={E_edge} routed F32 M={M_routed} != direct M=1"
        obs_mr = observe_moe_launches(p_e, x_e[:M_routed], ids_e[:M_routed], w_e[:M_routed], ws_mr)["counts"]
        obs_m1 = observe_moe_launches(p_e, x_e[:1], ids_e[:1], w_e[:1], ws_m1)["counts"]
        is_hip = bool(getattr(torch.version, "hip", None))
        assert obs_mr.get("utq_moe_route", 0) == 1, f"E={E_edge} M={M_routed} expected routed F32, got {obs_mr}"
        if is_hip:
            assert obs_m1.get("utq_moe_route", 0) == 0 and obs_m1.get("utq_moe_down_reduce_lo_r1", 0) == 1, (
                f"E={E_edge} M=1 expected direct+fused down_reduce on HIP, got {obs_m1}"
            )
        else:
            assert obs_m1.get("utq_moe_route", 0) == 0 and obs_m1.get("utq_moe_down_lo_r1", 0) == 1 and obs_m1.get("utq_moe_reduce", 0) == 1, (
                f"E={E_edge} M=1 expected direct unfused down_lo_r1+reduce on CUDA, got {obs_m1}"
            )
        results.append({"case": f"E{E_edge}_M{M_edge}_route_partition", "M_routed": M_routed, "ok": True})

    # 3. Sparse small-M (M=1,2,4,8 on E=256, topk=8): direct decode + fused down_reduce bit-matches routed F32 M=9!
    E_q, H_q, I_q, topk_q = 256, 512, 256, 8
    p_q, _kq = make_plan(E_q, H_q, I_q, topk_q, seed=256)
    x_q = (torch.randn((9, H_q), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    ids_q = torch.randint(0, E_q, (9, topk_q), generator=gen, dtype=torch.int32).cuda()
    ids_q[0] = torch.tensor([7, 7, -1, 300, 0, 255, 42, 42], dtype=torch.int32, device="cuda")
    ids_q[1] = torch.tensor([-1, -1, -1, -1, -1, -1, -1, -1], dtype=torch.int32, device="cuda")
    w_q = torch.rand((9, topk_q), generator=gen, dtype=torch.float32).cuda()
    o_m9, ws_m9 = run_plan(p_q, x_q, ids_q, w_q)
    obs_m9 = observe_moe_launches(p_q, x_q, ids_q, w_q, ws_m9)["counts"]
    assert obs_m9.get("utq_moe_route", 0) == 1 and obs_m9.get("utq_moe_reduce", 0) == 1, f"M=9 expected routed F32: {obs_m9}"
    is_hip = bool(getattr(torch.version, "hip", None))
    for m_dec in (1, 2, 4, 8):
        o_md, ws_md = run_plan(p_q, x_q[:m_dec], ids_q[:m_dec], w_q[:m_dec])
        d_md = bit_diff_count(o_md, o_m9[:m_dec])
        assert d_md == 0, f"E=256 sparse direct M={m_dec} != routed F32 M=9: {d_md} bytes"
        obs_md = observe_moe_launches(p_q, x_q[:m_dec], ids_q[:m_dec], w_q[:m_dec], ws_md)["counts"]
        expect_direct = (m_dec == 1) or (4 * m_dec * topk_q < E_q if is_hip else 4 * m_dec * topk_q <= E_q)
        expect_fused = expect_direct and (is_hip or m_dec >= 2)
        if expect_fused:
            assert obs_md.get("utq_moe_route", 0) == 0 and obs_md.get("utq_moe_reduce", 0) == 0 and obs_md.get("utq_moe_down_reduce_lo_r1", 0) == 1, (
                f"E=256 M={m_dec} expected direct+fused down_reduce, got {obs_md}"
            )
        elif expect_direct:
            assert obs_md.get("utq_moe_route", 0) == 0 and obs_md.get("utq_moe_down_lo_r1", 0) == 1 and obs_md.get("utq_moe_reduce", 0) == 1, (
                f"E=256 M={m_dec} expected direct unfused down_lo_r1+reduce, got {obs_md}"
            )
        else:
            assert obs_md.get("utq_moe_route", 0) == 1 and obs_md.get("utq_moe_reduce", 0) == 1 and obs_md.get("utq_moe_down_reduce_lo_r1", 0) == 0, (
                f"E=256 M={m_dec} expected routed F32 on HIP M=8, got {obs_md}"
            )
    results.append({"case": "E256_sparse_direct_fused_M1_2_4_8_vs_routed_M9", "diff": 0, "ok": True})
    return results


def check_m1_direct_vs_m2_oracle():
    """Prove M=1 direct route (and fused down+reduce if enabled) bit-matches row 0 of M=2 across all edge cases."""
    gen = torch.Generator(device="cpu").manual_seed(301)
    results = []
    for act in ("silu", "gelu_tanh", "relu2_no_mul"):
        for dt in (torch.bfloat16, torch.float16):
            E, H, I, topk = 16, 512, 256, 6
            plan, _keep = make_plan(E, H, I, topk, act=act, dtype=dt, seed=302)
            x2 = (torch.randn((2, H), generator=gen, dtype=torch.float32) * 0.5).to(dt).cuda()
            w2 = torch.rand((2, topk), generator=gen, dtype=torch.float32).cuda()
            scenarios = {
                "distinct": torch.tensor([[3, 7, 1, 15, 0, 9], [2, 4, 6, 8, 10, 12]], dtype=torch.int32, device="cuda"),
                "all_dup": torch.tensor([[5, 5, 5, 5, 5, 5], [1, 2, 3, 4, 5, 6]], dtype=torch.int32, device="cuda"),
                "partial_inactive": torch.tensor([[-1, 4, 99, 4, 11, -1], [0, 1, 2, 3, 4, 5]], dtype=torch.int32, device="cuda"),
                "all_inactive": torch.tensor([[-1, -1, 99, 99, -1, 100], [0, 1, 2, 3, 4, 5]], dtype=torch.int32, device="cuda"),
            }
            for sc_name, ids2 in scenarios.items():
                w_sc = w2.clone()
                if sc_name == "partial_inactive":
                    w_sc[0, 4] = 0.0
                out_m2, _ = run_plan(plan, x2, ids2, w_sc)
                out_m1, _ = run_plan(plan, x2[:1], ids2[:1], w_sc[:1])
                d = bit_diff_count(out_m1, out_m2[:1])
                assert d == 0, f"M=1 vs M=2 mismatch for {act}/{dt}/{sc_name}: {d} bytes differ"
                if sc_name == "all_inactive":
                    assert (out_m1 == 0).all().item(), f"all_inactive not zero for {act}/{dt}"
            results.append({"act": act, "dtype": str(dt), "scenarios": len(scenarios), "diff": 0})
    return results


def check_shared_su_modes():
    """Prove shared_su_mode=1 (gate/up) & mode=2 (layer) bit-match forced-distinct mode=0 (aliased & value-copied)."""
    gen = torch.Generator(device="cpu").manual_seed(401)
    results = []
    for act in ("silu", "gelu_tanh", "relu2_no_mul"):
        E, H, I, topk, M = 16, 512, 256, 4, 128  # S=512 > 4*16 -> H16 mode!
        x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
        ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
        ids[0] = torch.tensor([-1, -1, -1, -1], dtype=torch.int32, device="cuda")  # all-inactive token
        ids[1] = torch.tensor([0, -1, 5, 5], dtype=torch.int32, device="cuda")     # partial-inactive + dup
        w = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda()
        for su_mode in (("shared_layer",) if act == "relu2_no_mul" else ("shared_gu", "shared_layer")):
            # Reference plan: identical experts 0..E-1 plus 1 unrouted distinct expert E -> forces shared_su_mode=0!
            ref_plan, ref_keep = make_plan(E, H, I, topk, act=act, su_mode=su_mode, alias_su=False, seed=410, extra_distinct_expert=True)
            out_ref, ws_ref = run_plan(ref_plan, x, ids, w)
            R = 2 if act == "relu2_no_mul" else 3
            for alias_su in (False, True):
                plan, sh_keep = make_plan(E, H, I, topk, act=act, su_mode=su_mode, alias_su=alias_su, seed=410, extra_distinct_expert=False)
                for idx in range(E * R):
                    assert torch.equal(ref_keep[0][idx], sh_keep[0][idx]), f"trellis drift at {idx}"
                    assert torch.equal(ref_keep[1][idx].view(torch.int16), sh_keep[1][idx].view(torch.int16)), f"su drift at {idx}"
                    assert torch.equal(ref_keep[2][idx].view(torch.int16), sh_keep[2][idx].view(torch.int16)), f"sv drift at {idx}"
                out_sh, ws_sh = run_plan(plan, x, ids, w)
                d = bit_diff_count(out_ref, out_sh)
                assert d == 0, f"shared_su parity fail act={act} mode={su_mode} alias={alias_su}: {d} bytes"
                want = exact_layout_bytes(E, H, I, topk, M, 2048, R=R, shared_su_mode=1 if su_mode == "shared_gu" else 2)
                assert ws_sh == want <= ws_ref, f"act={act} {su_mode}: workspace {ws_sh}, the shared mode needs {want}, mode 0 {ws_ref}"
                obs_sh = observe_moe_launches(plan, x, ids, w, ws_sh)
                assert obs_sh["counts"].get("utq_moe_rowexp", 0) == 2, f"expected 2 rowexp launches, got {obs_sh}"
                want_g0 = (M, 1) if su_mode == "shared_layer" else (M * topk, 1)
                if obs_sh["rowexp_grids"]:
                    assert obs_sh["rowexp_grids"][0] == want_g0, f"act={act} {su_mode}: rowexp grid {obs_sh['rowexp_grids'][0]} != {want_g0}"
                results.append({"act": act, "su_mode": su_mode, "alias_su": alias_su, "ws_ref": ws_ref, "ws_sh": ws_sh,
                                "rowexp_grids": obs_sh["rowexp_grids"], "diff": d})

    # Negative guards: identical raw su int16 bits with mismatched scale dtype OR mismatched input rotation (rot&1)
    # must NOT share gate/up su (must remain shared_su_mode=0 with rowexp grid (S, 2)) and must bit-match mode=0 ref!
    E, H, I, topk, M = 4, 256, 256, 2, 32  # S=64 > 4*4 -> H16 mode
    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
    w = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda()
    exp_distinct_ws = exact_layout_bytes(E, H, I, topk, M, 2048)

    # Construct explicit identical raw int16 bit pattern (valid normal values in BOTH bf16 and fp16!) for mixed_sdt_guard
    raw_su_bits = torch.randint(0x3E00, 0x4100, (H,), generator=gen, dtype=torch.int16).cuda()
    su_bf16 = raw_su_bits.view(torch.bfloat16).contiguous()
    su_fp16 = raw_su_bits.view(torch.float16).contiguous()
    assert torch.equal(su_bf16.view(torch.int16), su_fp16.view(torch.int16))
    for tag, extra_kw in (
        ("mixed_sdt_guard", dict(sdts=[torch.bfloat16, torch.float16, torch.bfloat16])),
        ("mixed_rot_guard", dict(codecs=[0, 0, 1], rots=[1, 0, 0])),
    ):
        p_ref, k_ref = make_plan(E, H, I, topk, act="silu", su_mode="shared_layer", seed=420,
                                 extra_distinct_expert=True, **extra_kw)
        p_test, k_test = make_plan(E, H, I, topk, act="silu", su_mode="shared_layer", seed=420,
                                   extra_distinct_expert=False, **extra_kw)
        if tag == "mixed_sdt_guard":
            # Overwrite gate/up su with bit-identical int16 patterns in bf16 vs fp16 and rebuild both plans
            for e_i in range(E):
                k_ref[1][e_i * 3 + 0] = su_bf16.clone()
                k_ref[1][e_i * 3 + 1] = su_fp16.clone()
                k_test[1][e_i * 3 + 0] = su_bf16.clone()
                k_test[1][e_i * 3 + 1] = su_fp16.clone()
            p_ref = _utq.Utq1MoePlan(k_ref[0], k_ref[1], k_ref[2], [1] * ((E + 1) * 3), [8] * ((E + 1) * 3), [0] * ((E + 1) * 3),
                                     k_ref[3], H, I, topk, "silu", 0.0)
            p_test = _utq.Utq1MoePlan(k_test[0], k_test[1], k_test[2], [1] * (E * 3), [8] * (E * 3), [0] * (E * 3),
                                      k_test[3], H, I, topk, "silu", 0.0)
            assert torch.equal(k_test[1][0].view(torch.int16), k_test[1][1].view(torch.int16))
        for idx in range(E * 3):
            assert torch.equal(k_ref[0][idx], k_test[0][idx]), f"{tag} trellis drift at {idx}"
            assert torch.equal(k_ref[1][idx].view(torch.int16), k_test[1][idx].view(torch.int16)), f"{tag} su drift at {idx}"
            assert torch.equal(k_ref[2][idx].view(torch.int16), k_test[2][idx].view(torch.int16)), f"{tag} sv drift at {idx}"
        o_ref, _ = run_plan(p_ref, x, ids, w)
        o_test, ws_test = run_plan(p_test, x, ids, w)
        d = bit_diff_count(o_ref, o_test)
        assert ws_test == exp_distinct_ws, f"{tag}: expected shared_su_mode=0 ws {exp_distinct_ws}, got {ws_test}"
        assert d == 0, f"{tag}: mismatch vs forced-distinct reference: {d} bytes"
        obs_neg = observe_moe_launches(p_test, x, ids, w, ws_test)
        assert obs_neg["counts"].get("utq_moe_rowexp", 0) == 2, f"{tag}: expected 2 rowexp launches"
        if obs_neg["rowexp_grids"]:
            assert obs_neg["rowexp_grids"][0] == (M * topk, 2), f"{tag}: rowexp grid {obs_neg['rowexp_grids'][0]} != {(M * topk, 2)}"
        results.append({"case": tag, "ws": ws_test, "expected_distinct_ws": exp_distinct_ws,
                        "rowexp_grids": obs_neg["rowexp_grids"], "diff_vs_distinct_ref": d, "ok": True})
    return results


def check_gelu_tanh_cross_silicon(dump_path: str | None = None):
    """Deterministic gelu_tanh outputs across F32 decode and H16 prefill (F16 & BF16) for cross-silicon parity."""
    gen = torch.Generator(device="cpu").manual_seed(501)
    payload = {}
    summary = []
    for dt_name, dt in (("bf16", torch.bfloat16), ("f16", torch.float16)):
        E, H, I, topk = 8, 256, 256, 4
        plan, _keep = make_plan(E, H, I, topk, act="gelu_tanh", dtype=dt, seed=502)
        for M in (1, 4, 64):
            x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 1.5).to(dt).cuda()
            ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
            w = torch.softmax(torch.randn((M, topk), generator=gen, dtype=torch.float32), dim=-1).cuda()
            out, _ = run_plan(plan, x, ids, w)
            key = f"gelu_tanh_{dt_name}_M{M}"
            sha = tensor_sha256(out)
            payload[key] = out.detach().cpu()
            summary.append({"case": key, "sha256": sha, "shape": list(out.shape), "dtype": dt_name})
    if dump_path:
        torch.save(payload, dump_path)
    return summary


CHECKS = {f.__name__: f for f in (check_dynamic_pass_rows, check_route_histogram_edge_cases, check_m1_direct_vs_m2_oracle,
                                  check_shared_su_modes, check_gelu_tanh_cross_silicon)}


def pytest_generate_tests(metafunc):
    metafunc.parametrize("name", CHECKS)


def test_utq_moe_ws21(name):
    CHECKS[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--gelu-dump")
    args = ap.parse_args()
    out = {"device": torch.cuda.get_device_name(0), "is_hip": bool(torch.version.hip),
           "utq_so_path": _utq.__file__, "utq_so_sha256": file_sha256(_utq.__file__), "script_sha256": file_sha256(__file__)}
    for name, check in CHECKS.items():
        out[name] = check(args.gelu_dump) if check is check_gelu_tanh_cross_silicon else check()
        print(f"[PASS] {name}: {len(out[name])} records", flush=True)
    for row in out["check_gelu_tanh_cross_silicon"]:
        print(f"  {row['case']:24s} sha256={row['sha256']}")
    if args.out:
        Path(args.out).write_text(json.dumps({**out, "status": "PASS"}, indent=2))
    print(f"UTQ_MOE_WS21_PASS utq_so_sha256={out['utq_so_sha256']}")


if __name__ == "__main__":
    main()
