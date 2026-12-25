#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU test of the WS-21 branches of Urtq1MoePlan that tests/urtq_oracle.py does not reach: passes of 513 to 4,096 rows,
uneven passes, shared_su_mode 1 and 2 with more than one expert, the route histogram and the M = 1 path.

Usage: python tests/test_urtq_moe_ws21.py [--out RESULT.json] [--gelu-dump FILE.pt], or pytest tests/test_urtq_moe_ws21.py.
"""
import argparse
import hashlib
import json
import tempfile
import time
from pathlib import Path

import torch
from pqx_ext import _urtq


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
        for tag in ("urtq_moe_route", "urtq_moe_rowexp", "urtq_moe_gu_lo_r1", "urtq_moe_down_lo_r1",
                    "urtq_moe_down_reduce_lo_r1", "urtq_moe_reduce"):
            if tag in name:
                counts[tag] = counts.get(tag, 0) + 1
        if "urtq_moe_rowexp" in name:
            grid = (evt.get("args") or {}).get("grid")
            if isinstance(grid, (list, tuple)) and len(grid) >= 2:
                rowexp_timed.append((float(evt.get("ts", 0.0)), (int(grid[0]), int(grid[1]))))
    rowexp_timed.sort(key=lambda item: item[0])
    rowexp_grids = [g for _, g in rowexp_timed]
    return {"counts": counts, "rowexp_grids": rowexp_grids}


def count_route_launches(plan, x, ids, w, ws_bytes: int) -> int:
    """Observable oracle: count urtq_moe_route kernel launches for a single plan.run_into call."""
    return observe_moe_launches(plan, x, ids, w, ws_bytes)["counts"].get("urtq_moe_route", 0)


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
    """Build deterministic Urtq1MoePlan; extra_distinct_expert adds 1 unrouted expert to force shared_su_mode=0."""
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
    plan = _urtq.Urtq1MoePlan(tr_l, su_l, sv_l, cod_l, k2_l, rot_l, g2l, H, I, topk, act, limit)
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
    """The output does not depend on the pass size, and a buffer gives the number of passes that its bytes allow (one urtq_moe_route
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

    # 1. E=1024 (max allowed E in urtq_moe_route shared memory!)
    E, H, I, topk, M = 1024, 128, 128, 4, 600
    # Fast plan construction for E=1024
    tr_base = torch.randint(-32768, 32767, (H // 16, I // 16, 64), generator=gen, dtype=torch.int16).cuda()
    su_base = torch.ones(H, dtype=torch.bfloat16, device="cuda")
    sv_base = (torch.ones(I, dtype=torch.bfloat16, device="cuda") * 0.05)
    tr_l = [tr_base] * (E * 3)
    su_l = [su_base] * (E * 3)
    sv_l = [sv_base] * (E * 3)
    g2l = torch.arange(E, dtype=torch.int64, device="cuda")
    plan1024 = _urtq.Urtq1MoePlan(tr_l, su_l, sv_l, [1] * (E * 3), [8] * (E * 3), [0] * (E * 3), g2l, H, I, topk, "silu", 0.0)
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
        assert obs_mr.get("urtq_moe_route", 0) == 1, f"E={E_edge} M={M_routed} expected routed F32, got {obs_mr}"
        if is_hip:
            assert obs_m1.get("urtq_moe_route", 0) == 0 and obs_m1.get("urtq_moe_down_reduce_lo_r1", 0) == 1, (
                f"E={E_edge} M=1 expected direct+fused down_reduce on HIP, got {obs_m1}"
            )
        else:
            assert obs_m1.get("urtq_moe_route", 0) == 0 and obs_m1.get("urtq_moe_down_lo_r1", 0) == 1 and obs_m1.get("urtq_moe_reduce", 0) == 1, (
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
    assert obs_m9.get("urtq_moe_route", 0) == 1 and obs_m9.get("urtq_moe_reduce", 0) == 1, f"M=9 expected routed F32: {obs_m9}"
    is_hip = bool(getattr(torch.version, "hip", None))
    for m_dec in (1, 2, 4, 8):
        o_md, ws_md = run_plan(p_q, x_q[:m_dec], ids_q[:m_dec], w_q[:m_dec])
        d_md = bit_diff_count(o_md, o_m9[:m_dec])
        assert d_md == 0, f"E=256 sparse direct M={m_dec} != routed F32 M=9: {d_md} bytes"
        obs_md = observe_moe_launches(p_q, x_q[:m_dec], ids_q[:m_dec], w_q[:m_dec], ws_md)["counts"]
        expect_direct = (m_dec == 1) or (4 * m_dec * topk_q < E_q if is_hip else 4 * m_dec * topk_q <= E_q)
        expect_fused = expect_direct and (is_hip or m_dec >= 2)
        if expect_fused:
            assert obs_md.get("urtq_moe_route", 0) == 0 and obs_md.get("urtq_moe_reduce", 0) == 0 and obs_md.get("urtq_moe_down_reduce_lo_r1", 0) == 1, (
                f"E=256 M={m_dec} expected direct+fused down_reduce, got {obs_md}"
            )
        elif expect_direct:
            assert obs_md.get("urtq_moe_route", 0) == 0 and obs_md.get("urtq_moe_down_lo_r1", 0) == 1 and obs_md.get("urtq_moe_reduce", 0) == 1, (
                f"E=256 M={m_dec} expected direct unfused down_lo_r1+reduce, got {obs_md}"
            )
        else:
            assert obs_md.get("urtq_moe_route", 0) == 1 and obs_md.get("urtq_moe_reduce", 0) == 1 and obs_md.get("urtq_moe_down_reduce_lo_r1", 0) == 0, (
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
                assert obs_sh["counts"].get("urtq_moe_rowexp", 0) == 2, f"expected 2 rowexp launches, got {obs_sh}"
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
            p_ref = _urtq.Urtq1MoePlan(k_ref[0], k_ref[1], k_ref[2], [1] * ((E + 1) * 3), [8] * ((E + 1) * 3), [0] * ((E + 1) * 3),
                                     k_ref[3], H, I, topk, "silu", 0.0)
            p_test = _urtq.Urtq1MoePlan(k_test[0], k_test[1], k_test[2], [1] * (E * 3), [8] * (E * 3), [0] * (E * 3),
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
        assert obs_neg["counts"].get("urtq_moe_rowexp", 0) == 2, f"{tag}: expected 2 rowexp launches"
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


def moe_y_offset(E: int, S: int, I: int) -> int:
    Ia = ((I + 127) // 128) * 128
    return align256((E + 1) * 4) + align256(S * 4) + align256(S * 8) + align256(S * Ia * 4)


def run_plan_poisoned(plan, x, ids, w, E: int, H: int, I: int, topk: int):
    """Run plan with a 0xFF-poisoned (NaN FP32) workspace and return (out, y_f32_view [S, H], ws_bytes)."""
    M = x.shape[0]
    S = M * topk
    need = plan.workspace_bytes(M)
    work = torch.full((max(need, 256),), 0xFF, dtype=torch.uint8, device="cuda")
    out = torch.empty(M, H, dtype=x.dtype, device="cuda")
    plan.run_into(x, ids, w, out, work)
    torch.cuda.synchronize()
    y_off = moe_y_offset(E, S, I)
    y_f32 = work[y_off:y_off + S * H * 4].view(torch.float32).view(S, H)
    return out, y_f32, need


def active_slot_mask(ids: torch.Tensor, w: torch.Tensor, E: int) -> torch.Tensor:
    g = ids.reshape(-1)
    return (g >= 0) & (g < E) & (w.reshape(-1) != 0.0)


def check_fused_down_reduce_contracts():
    """Verify fused urtq_moe_down_reduce_lo_r1 FP32 y (bitwise uint32 on active slots) + out parity across
    k2 in 2..8, H=I=16 at M=1,2, topk=32, non-multiple-of-4 topk=5, fused graph capture/replay, and
    concurrent two-stream execution of a single Urtq1MoePlan with separate workspaces."""
    gen = torch.Generator(device="cpu").manual_seed(601)
    is_hip = bool(getattr(torch.version, "hip", None))
    results = []

    # 1. All k2 in {2, 3, 4, 5, 6, 7, 8}: fused M=2 (4*S=16 < E=32) vs routed unfused F32 M=9 (S=18 <= 4*E=128)
    for k2 in (2, 3, 4, 5, 6, 7, 8):
        E, H, I, topk = 32, 128, 128, 2
        plan, _keep = make_plan(E, H, I, topk, k2=k2, seed=610 + k2)
        x9 = (torch.randn((9, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
        ids9 = torch.randint(0, E, (9, topk), generator=gen, dtype=torch.int32).cuda()
        ids9[0] = torch.tensor([5, 5], dtype=torch.int32, device="cuda")        # duplicate expert
        ids9[1] = torch.tensor([-1, 17], dtype=torch.int32, device="cuda")      # inactive + active
        w9 = torch.rand((9, topk), generator=gen, dtype=torch.float32).cuda() + 0.05
        out9, y9, ws9 = run_plan_poisoned(plan, x9, ids9, w9, E, H, I, topk)
        out2, y2, ws2 = run_plan_poisoned(plan, x9[:2].contiguous(), ids9[:2].contiguous(), w9[:2].contiguous(), E, H, I, topk)
        act2 = active_slot_mask(ids9[:2], w9[:2], E)
        assert bool(act2.any()) and bool(torch.isfinite(y2[act2]).all().item()), f"k2={k2}: non-finite active y"
        assert torch.equal(y2[act2].view(torch.int32), y9[:2 * topk][act2].view(torch.int32)), f"k2={k2}: active FP32 y bits differ"
        assert bit_diff_count(out2, out9[:2]) == 0, f"k2={k2}: out bits differ"
        obs2 = observe_moe_launches(plan, x9[:2].contiguous(), ids9[:2].contiguous(), w9[:2].contiguous(), ws2)["counts"]
        obs9 = observe_moe_launches(plan, x9, ids9, w9, ws9)["counts"]
        assert obs2.get("urtq_moe_down_reduce_lo_r1", 0) == 1 and obs2.get("urtq_moe_reduce", 0) == 0, f"k2={k2}: expected fused launch, got {obs2}"
        assert obs9.get("urtq_moe_route", 0) == 1 and obs9.get("urtq_moe_reduce", 0) == 1, f"k2={k2}: expected routed F32 ref, got {obs9}"
        results.append({"case": f"fused_k2_{k2}_M2_vs_M9", "active_slots": int(act2.sum().item()), "diff": 0})

    # 2. Tiny H=16, I=16 at decode M=1 and M=2 vs routed F32 M=9
    E, H, I, topk = 32, 16, 16, 2
    p_tiny, _kt = make_plan(E, H, I, topk, k2=6, seed=620)
    x9 = (torch.randn((9, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    ids9 = torch.randint(0, E, (9, topk), generator=gen, dtype=torch.int32).cuda()
    ids9[0] = torch.tensor([3, 3], dtype=torch.int32, device="cuda")
    ids9[1] = torch.tensor([11, -1], dtype=torch.int32, device="cuda")
    w9 = torch.rand((9, topk), generator=gen, dtype=torch.float32).cuda() + 0.05
    out9, y9, ws9 = run_plan_poisoned(p_tiny, x9, ids9, w9, E, H, I, topk)
    obs9 = observe_moe_launches(p_tiny, x9, ids9, w9, ws9)["counts"]
    assert obs9.get("urtq_moe_route", 0) == 1 and obs9.get("urtq_moe_reduce", 0) == 1
    for m_dec in (1, 2):
        xm, im, wm = x9[:m_dec].contiguous(), ids9[:m_dec].contiguous(), w9[:m_dec].contiguous()
        outm, ym, wsm = run_plan_poisoned(p_tiny, xm, im, wm, E, H, I, topk)
        actm = active_slot_mask(im, wm, E)
        assert bool(actm.any()) and bool(torch.isfinite(ym[actm]).all().item())
        assert torch.equal(ym[actm].view(torch.int32), y9[:m_dec * topk][actm].view(torch.int32)), f"H=I=16 M={m_dec}: y bits differ"
        assert bit_diff_count(outm, out9[:m_dec]) == 0, f"H=I=16 M={m_dec}: out bits differ"
        obsm = observe_moe_launches(p_tiny, xm, im, wm, wsm)["counts"]
        if is_hip or m_dec >= 2:
            assert obsm.get("urtq_moe_down_reduce_lo_r1", 0) == 1 and obsm.get("urtq_moe_reduce", 0) == 0, f"H=I=16 M={m_dec}: {obsm}"
        else:
            assert obsm.get("urtq_moe_down_lo_r1", 0) == 1 and obsm.get("urtq_moe_reduce", 0) == 1, f"H=I=16 M={m_dec}: {obsm}"
        results.append({"case": f"tiny_H16_I16_M{m_dec}", "active_slots": int(actm.sum().item()), "diff": 0})

    # 3. Max topk=32 (8 rounds of 4 slots) and non-multiple-of-4 topk=5 (1 full + 1 partial round)
    for tag, E, H, I, topk, k2 in (
        ("fused_topk32", 260, 64, 64, 32, 6),
        ("fused_topk5", 48, 128, 128, 5, 5),
    ):
        p_tk, _ktk = make_plan(E, H, I, topk, k2=k2, seed=630 + topk)
        x9 = (torch.randn((9, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
        ids9 = torch.randint(0, E, (9, topk), generator=gen, dtype=torch.int32).cuda()
        ids9[0, 0] = -1
        ids9[0, 1] = E + 5
        ids9[0, 2] = ids9[0, 3]
        ids9[1, -1] = ids9[1, 0]
        w9 = torch.rand((9, topk), generator=gen, dtype=torch.float32).cuda() + 0.05
        w9[1, 1] = 0.0
        out9, y9, ws9 = run_plan_poisoned(p_tk, x9, ids9, w9, E, H, I, topk)
        x2, i2, w2 = x9[:2].contiguous(), ids9[:2].contiguous(), w9[:2].contiguous()
        out2, y2, ws2 = run_plan_poisoned(p_tk, x2, i2, w2, E, H, I, topk)
        act2 = active_slot_mask(i2, w2, E)
        assert bool(act2.any()) and bool(torch.isfinite(y2[act2]).all().item())
        assert torch.equal(y2[act2].view(torch.int32), y9[:2 * topk][act2].view(torch.int32)), f"{tag}: y bits differ"
        assert bit_diff_count(out2, out9[:2]) == 0, f"{tag}: out bits differ"
        obs2 = observe_moe_launches(p_tk, x2, i2, w2, ws2)["counts"]
        obs9 = observe_moe_launches(p_tk, x9, ids9, w9, ws9)["counts"]
        assert obs2.get("urtq_moe_down_reduce_lo_r1", 0) == 1 and obs2.get("urtq_moe_reduce", 0) == 0, f"{tag}: expected fused, got {obs2}"
        assert obs9.get("urtq_moe_route", 0) == 1 and obs9.get("urtq_moe_reduce", 0) == 1, f"{tag}: expected routed ref, got {obs9}"
        results.append({"case": tag, "topk": topk, "active_slots": int(act2.sum().item()), "diff": 0})

    # 4. Fused CUDA/HIP graph capture + replay (uniform staged k2 <= 8, verifying both out and active FP32 y)
    E, H, I, topk, M = 64, 256, 256, 4, 2
    p_gr, _kgr = make_plan(E, H, I, topk, k2=6, seed=640)
    xg = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    idsg = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
    wg = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda() + 0.05
    ws_g = p_gr.workspace_bytes(M)
    obs_g = observe_moe_launches(p_gr, xg, idsg, wg, ws_g)["counts"]
    assert obs_g.get("urtq_moe_down_reduce_lo_r1", 0) == 1 and obs_g.get("urtq_moe_reduce", 0) == 0, f"graph setup not fused: {obs_g}"
    work_g = torch.full((max(ws_g, 256),), 0xFF, dtype=torch.uint8, device="cuda")
    out_g = torch.empty(M, H, dtype=torch.bfloat16, device="cuda")
    y_off_g = moe_y_offset(E, M * topk, I)
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        p_gr.run_into(xg, idsg, wg, out_g, work_g)
    torch.cuda.current_stream().wait_stream(s_cap)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        p_gr.run_into(xg, idsg, wg, out_g, work_g)
    for rep in range(3):
        ids_new = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32)
        if rep == 0:
            ids_new[0] = torch.tensor([9, 9, -1, E + 3], dtype=torch.int32)
        elif rep == 1:
            ids_new[0] = torch.tensor([-1, -1, -1, -1], dtype=torch.int32)
        w_new = torch.rand((M, topk), generator=gen, dtype=torch.float32) + 0.05
        if rep == 2:
            w_new[1, 2] = 0.0
        xg.copy_((torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16))
        idsg.copy_(ids_new)
        wg.copy_(w_new)
        work_g.fill_(0xFF)
        g.replay()
        torch.cuda.synchronize()
        yg_rep = work_g[y_off_g:y_off_g + M * topk * H * 4].view(torch.int32).view(M * topk, H).clone()
        out_rep = out_g.clone()
        out_ref, y_ref, _ = run_plan_poisoned(p_gr, xg, idsg, wg, E, H, I, topk)
        act_g = active_slot_mask(idsg, wg, E)
        assert bit_diff_count(out_rep, out_ref) == 0, f"fused graph replay rep={rep}: out differs"
        if bool(act_g.any()):
            assert torch.equal(yg_rep[act_g], y_ref[act_g].view(torch.int32)), f"fused graph replay rep={rep}: active y differs"
    results.append({"case": "fused_graph_capture_replay_M2", "replays": 3, "diff": 0})

    # 5. Concurrent execution of ONE Urtq1MoePlan on two streams with separate poisoned workspaces (16 rounds)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    e_start, e1, e2 = torch.cuda.Event(), torch.cuda.Event(), torch.cuda.Event()
    work1 = torch.empty(max(ws_g, 256), dtype=torch.uint8, device="cuda")
    work2 = torch.empty(max(ws_g, 256), dtype=torch.uint8, device="cuda")
    out1 = torch.empty(M, H, dtype=torch.bfloat16, device="cuda")
    out2 = torch.empty(M, H, dtype=torch.bfloat16, device="cuda")
    for rd in range(16):
        x1 = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
        x2 = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
        i1 = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
        i2 = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
        i1[0, 1] = -1
        i2[1, 2] = i2[1, 0]
        w1 = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda() + 0.05
        w2 = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda() + 0.05
        ref_o1, ref_y1, _ = run_plan_poisoned(p_gr, x1, i1, w1, E, H, I, topk)
        ref_o2, ref_y2, _ = run_plan_poisoned(p_gr, x2, i2, w2, E, H, I, topk)
        work1.fill_(0xFF)
        work2.fill_(0xFF)
        e_start.record(torch.cuda.current_stream())
        s1.wait_event(e_start)
        s2.wait_event(e_start)
        with torch.cuda.stream(s1):
            p_gr.run_into(x1, i1, w1, out1, work1)
            e1.record(s1)
        with torch.cuda.stream(s2):
            p_gr.run_into(x2, i2, w2, out2, work2)
            e2.record(s2)
        e1.synchronize()
        e2.synchronize()
        y1_c = work1[y_off_g:y_off_g + M * topk * H * 4].view(torch.int32).view(M * topk, H)
        y2_c = work2[y_off_g:y_off_g + M * topk * H * 4].view(torch.int32).view(M * topk, H)
        act1, act2 = active_slot_mask(i1, w1, E), active_slot_mask(i2, w2, E)
        assert bit_diff_count(out1, ref_o1) == 0 and bit_diff_count(out2, ref_o2) == 0, f"2-stream round={rd}: out differs"
        assert torch.equal(y1_c[act1], ref_y1[act1].view(torch.int32)), f"2-stream round={rd}: s1 y differs"
        assert torch.equal(y2_c[act2], ref_y2[act2].view(torch.int32)), f"2-stream round={rd}: s2 y differs"
    results.append({"case": "fused_concurrent_two_streams", "rounds": 16, "diff": 0})
    return results


CHECKS = {f.__name__: f for f in (check_dynamic_pass_rows, check_route_histogram_edge_cases, check_m1_direct_vs_m2_oracle,
                                  check_shared_su_modes, check_fused_down_reduce_contracts, check_gelu_tanh_cross_silicon)}


def pytest_generate_tests(metafunc):
    metafunc.parametrize("name", CHECKS)


def test_urtq_moe_ws21(name):
    CHECKS[name]()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out")
    ap.add_argument("--gelu-dump")
    args = ap.parse_args()
    out = {"device": torch.cuda.get_device_name(0), "is_hip": bool(torch.version.hip),
           "urtq_so_path": _urtq.__file__, "urtq_so_sha256": file_sha256(_urtq.__file__), "script_sha256": file_sha256(__file__)}
    for name, check in CHECKS.items():
        out[name] = check(args.gelu_dump) if check is check_gelu_tanh_cross_silicon else check()
        print(f"[PASS] {name}: {len(out[name])} records", flush=True)
    for row in out["check_gelu_tanh_cross_silicon"]:
        print(f"  {row['case']:24s} sha256={row['sha256']}")
    if args.out:
        Path(args.out).write_text(json.dumps({**out, "status": "PASS"}, indent=2))
    print(f"URTQ_MOE_WS21_PASS urtq_so_sha256={out['urtq_so_sha256']}")


if __name__ == "__main__":
    main()
