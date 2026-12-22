#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU test of the WS-21 branches of Utq1MoePlan that tests/utq_oracle.py does not reach: passes of 1,024 and 2,048 rows,
the live-A mode (no_a16), shared_su_mode 1 and 2 with more than one expert, the route histogram and the M = 1 path.

Usage: python tests/test_utq_moe_ws21.py [--out RESULT.json] [--gelu-dump FILE.pt], or pytest tests/test_utq_moe_ws21.py.
"""
import argparse
import hashlib
import json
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


def exact_layout_bytes(E: int, H: int, I: int, topk: int, M: int, max_pass: int, *,
                       R: int = 3, shared_su_mode: int = 0, no_a16: bool = False) -> int:
    pass_rows = min(M, max_pass)
    S = pass_rows * topk
    Ia = ((I + 127) // 128) * 128
    hp = ((H + 127) // 128) * 128
    h16 = (M * topk > 4 * E)
    base = (align256((E + 1) * 4) + align256(S * 4) + align256(S * 8)
            + align256(S * Ia * 4) + align256(S * H * 4))
    if not h16 or no_a16:
        return base
    gu_a16 = (pass_rows * hp * 2 if shared_su_mode == 2
              else S * hp * 2 if shared_su_mode == 1
              else S * (R - 1) * hp * 2)
    dn_a16 = S * Ia * 2
    return base + align256(max(gu_a16, dn_a16))


def count_route_launches(plan, x, ids, w, ws_bytes: int) -> int:
    """Observable oracle: count utq_moe_route kernel launches for a single plan.run_into call."""
    M, H = x.shape
    work = torch.empty(max(ws_bytes, plan.workspace_bytes(M), 256), dtype=torch.uint8, device="cuda")
    out = torch.empty(M, H, dtype=x.dtype, device="cuda")
    plan.run_into(x, ids, w, out, work)
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        plan.run_into(x, ids, w, out, work)
        torch.cuda.synchronize()
    total = 0
    for evt in prof.key_averages():
        if "utq_moe_route" in evt.key:
            total += int(evt.count)
    return total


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
    nb = max(need, ws_bytes or need, 256)
    work = torch.empty(nb, dtype=torch.uint8, device="cuda")
    out = torch.empty(M, H, dtype=x.dtype, device="cuda")
    plan.run_into(x, ids, w, out, work)
    torch.cuda.synchronize()
    return out, need


def check_dynamic_pass_rows():
    """Verify exact 0-bit parity across pass_rows=512, 1024, 2048, tight-pool dynamic no_a16, and guards,
    with profiler-observed utq_moe_route pass-count verification."""
    E, H, I, topk = 64, 512, 256, 4
    plan, _keep = make_plan(E, H, I, topk, seed=101)
    gen = torch.Generator(device="cpu").manual_seed(102)
    results = []
    for M in (513, 1024, 1025, 2048):
        x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.5).to(torch.bfloat16).cuda()
        ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
        w = torch.softmax(torch.randn((M, topk), generator=gen, dtype=torch.float32), dim=-1).cuda()
        ws512 = plan.workspace_bytes(M)
        need_1024_noa16 = exact_layout_bytes(E, H, I, topk, M, 1024, shared_su_mode=0, no_a16=True)
        need_1024_buf = exact_layout_bytes(E, H, I, topk, M, 1024, shared_su_mode=0, no_a16=False)
        ws_tight = align256((need_1024_noa16 + need_1024_buf) // 2) if M >= 1024 else ws512
        if M >= 1024:
            assert need_1024_noa16 <= ws_tight < need_1024_buf, f"bad tight window for M={M}"
        out_512, _ = run_plan(plan, x, ids, w, ws_bytes=ws512)
        out_tight, _ = run_plan(plan, x, ids, w, ws_bytes=ws_tight)
        out_1024, _ = run_plan(plan, x, ids, w, ws_bytes=need_1024_buf)
        out_2048, _ = run_plan(plan, x, ids, w, ws_bytes=exact_layout_bytes(E, H, I, topk, M, 2048, shared_su_mode=0, no_a16=False))
        d0 = bit_diff_count(out_512, out_tight)
        d1 = bit_diff_count(out_512, out_1024)
        d2 = bit_diff_count(out_512, out_2048)
        assert d0 == 0 and d1 == 0 and d2 == 0, f"M={M} pass parity failed: tight={d0}, d1024={d1}, d2048={d2}"
        route_rec = {}
        if M == 1024:
            r512 = count_route_launches(plan, x, ids, w, ws512)
            rtight = count_route_launches(plan, x, ids, w, ws_tight)
            assert r512 == 2 and rtight == 1, f"BF16 M=1024 expected route launches 2->1 (no_a16), got {r512}->{rtight}"
            route_rec = {"route_launches_512": r512, "route_launches_tight_noa16": rtight}
        if M == 2048:
            need_2048_noa16 = exact_layout_bytes(E, H, I, topk, M, 2048, no_a16=True)
            need_2048_buf = exact_layout_bytes(E, H, I, topk, M, 2048)
            assert need_1024_buf < need_2048_noa16 < need_2048_buf
            out_live, _ = run_plan(plan, x, ids, w, ws_bytes=need_2048_noa16)
            d3 = bit_diff_count(out_512, out_live)
            assert d3 == 0, f"M=2048 live-A 2,048-row pass: {d3} bytes differ"
            launches = [count_route_launches(plan, x, ids, w, b) for b in (ws512, need_1024_buf, need_2048_noa16, need_2048_buf)]
            assert launches == [4, 2, 1, 1], f"M=2048 route launches (512, 1024, 2048 live-A, 2048): {launches}"
            route_rec = {"route_launches_512_1024_2048live_2048": launches, "diff_2048_noa16": d3}
        results.append({"M": M, "ws512": ws512, "ws_tight": ws_tight, "diff_tight_noa16": d0,
                        "diff_1024": d1, "diff_2048": d2, **route_rec})

    # Explicitly test tight-pool dynamic no_a16 on F16 shared_layer (between live-A and buffered 1024-row bytes!)
    # AND negative guards (non-128 H/I, rot=1 legacy) confirming route launch counts independently!
    for tag, su_expected, expect_noa16, kw in (
        ("f16_shared_layer_noa16", 2, True, dict(E=32, H=512, I=256, topk=4, su_mode="shared_layer", dtype=torch.float16)),
        ("unaligned_HI_guard", 0, False, dict(E=32, H=192, I=192, topk=4, dtype=torch.bfloat16)),
        ("rotated_legacy_guard", 0, False, dict(E=16, H=256, I=256, topk=4, codecs=[0, 1, 1], rots=[1, 0, 0], dtype=torch.bfloat16)),
    ):
        p_g, _kg = make_plan(seed=109, **kw)
        M = 1024
        x = (torch.randn((M, kw["H"]), generator=gen, dtype=torch.float32) * 0.4).to(kw["dtype"]).cuda()
        ids = torch.randint(0, kw["E"], (M, kw["topk"]), generator=gen, dtype=torch.int32).cuda()
        w = torch.softmax(torch.randn((M, kw["topk"]), generator=gen, dtype=torch.float32), dim=-1).cuda()
        ws512 = p_g.workspace_bytes(M)
        exp512 = exact_layout_bytes(kw["E"], kw["H"], kw["I"], kw["topk"], M, 512, shared_su_mode=su_expected, no_a16=False)
        assert ws512 == exp512, f"{tag}: ws512={ws512} != expected {exp512}"
        need_1024_noa16 = exact_layout_bytes(kw["E"], kw["H"], kw["I"], kw["topk"], M, 1024, shared_su_mode=su_expected, no_a16=True)
        need_1024_buf = exact_layout_bytes(kw["E"], kw["H"], kw["I"], kw["topk"], M, 1024, shared_su_mode=su_expected, no_a16=False)
        ws_tight = align256((need_1024_noa16 + need_1024_buf) // 2)
        assert need_1024_noa16 <= ws_tight < need_1024_buf, f"{tag}: invalid tight window {ws_tight}"
        o_512, _ = run_plan(p_g, x, ids, w, ws_bytes=ws512)
        o_tight, _ = run_plan(p_g, x, ids, w, ws_bytes=ws_tight)
        o_full, _ = run_plan(p_g, x, ids, w, ws_bytes=need_1024_buf)
        dt1, dt2 = bit_diff_count(o_512, o_tight), bit_diff_count(o_512, o_full)
        assert dt1 == 0 and dt2 == 0, f"{tag} failed: tight={dt1}, full={dt2}"
        r_512 = count_route_launches(p_g, x, ids, w, ws512)
        r_tight = count_route_launches(p_g, x, ids, w, ws_tight)
        r_full = count_route_launches(p_g, x, ids, w, need_1024_buf)
        exp_tight = 1 if expect_noa16 else 2
        assert r_512 == 2 and r_tight == exp_tight and r_full == 1, (
            f"{tag} route launches mismatch: 512={r_512} (exp 2), tight={r_tight} (exp {exp_tight}), full={r_full} (exp 1)"
        )
        results.append({
            "case": tag, "M": M, "ws512": ws512, "ws_tight": ws_tight,
            "need_1024_noa16": need_1024_noa16, "need_1024_buf": need_1024_buf,
            "route_launches_512": r_512, "route_launches_tight": r_tight, "route_launches_full": r_full,
            "no_a16_engaged": expect_noa16, "diff_tight": dt1, "diff_full": dt2,
        })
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
    # Verify F32 mode M=513 (since 513*4 = 2052 <= 4*1024 = 4096 -> F32 mode with 1-row remainder pass!)
    out_513, _ = run_plan(plan1024, x[:513], ids[:513], w[:513])
    out_513_b, _ = run_plan(plan1024, x[:513], ids[:513], w[:513])
    assert bit_diff_count(out_513, out_513_b) == 0
    # Row 512 of M=513 (remainder pass rows=1, direct_m1!) must bit-match standalone M=1 on row 512!
    out_row512, _ = run_plan(plan1024, x[512:513], ids[512:513], w[512:513])
    d_rem = bit_diff_count(out_513[512:513], out_row512)
    assert d_rem == 0, f"M=513 F32 remainder pass != M=1: {d_rem}"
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
        # Compare row 0 of F32 M=2 (2*topk_e <= 4*E_edge) against standalone M=1 (independent direct_m1 oracle!)
        o_m2, _ = run_plan(p_e, x_e[:2], ids_e[:2], w_e[:2])
        o_m1, _ = run_plan(p_e, x_e[:1], ids_e[:1], w_e[:1])
        assert bit_diff_count(o_m2[:1], o_m1) == 0, f"E={E_edge} multi-block route != direct_m1"
        results.append({"case": f"E{E_edge}_M{M_edge}_route_partition", "ok": True})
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
                want = exact_layout_bytes(E, H, I, topk, M, 512, R=R, shared_su_mode=1 if su_mode == "shared_gu" else 2)
                assert ws_sh == want < ws_ref, f"act={act} {su_mode}: workspace {ws_sh}, the shared mode needs {want}, mode 0 {ws_ref}"
                results.append({"act": act, "su_mode": su_mode, "alias_su": alias_su, "ws_ref": ws_ref, "ws_sh": ws_sh, "diff": d})

    # Negative guards: identical su values with mismatched scale dtype OR mismatched input rotation (rot&1)
    # must NOT share gate/up su (must remain shared_su_mode=0) and must bit-match a forced-distinct reference plan!
    E, H, I, topk, M = 4, 256, 256, 2, 32  # S=64 > 4*4 -> H16 mode
    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
    w = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda()
    exp_distinct_ws = exact_layout_bytes(E, H, I, topk, M, 512, shared_su_mode=0, no_a16=False)
    for tag, extra_kw in (
        ("mixed_sdt_guard", dict(sdts=[torch.bfloat16, torch.float16, torch.bfloat16])),
        ("mixed_rot_guard", dict(codecs=[0, 0, 1], rots=[1, 0, 0])),
    ):
        p_ref, k_ref = make_plan(E, H, I, topk, act="silu", su_mode="shared_layer", seed=420,
                                 extra_distinct_expert=True, **extra_kw)
        p_test, k_test = make_plan(E, H, I, topk, act="silu", su_mode="shared_layer", seed=420,
                                   extra_distinct_expert=False, **extra_kw)
        for idx in range(E * 3):
            assert torch.equal(k_ref[0][idx], k_test[0][idx]), f"{tag} trellis drift at {idx}"
            assert torch.equal(k_ref[1][idx].view(torch.int16), k_test[1][idx].view(torch.int16)), f"{tag} su drift at {idx}"
            assert torch.equal(k_ref[2][idx].view(torch.int16), k_test[2][idx].view(torch.int16)), f"{tag} sv drift at {idx}"
        o_ref, _ = run_plan(p_ref, x, ids, w)
        o_test, ws_test = run_plan(p_test, x, ids, w)
        d = bit_diff_count(o_ref, o_test)
        assert ws_test == exp_distinct_ws, f"{tag}: expected shared_su_mode=0 ws {exp_distinct_ws}, got {ws_test}"
        assert d == 0, f"{tag}: mismatch vs forced-distinct reference: {d} bytes"
        results.append({"case": tag, "ws": ws_test, "expected_distinct_ws": exp_distinct_ws, "diff_vs_distinct_ref": d, "ok": True})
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
