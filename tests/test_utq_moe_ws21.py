#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""GPU test of the WS-21 branches of Utq1MoePlan that tests/utq_oracle.py does not reach: passes of 513 to 4,096 rows,
uneven passes, shared_su_mode 1 and 2 with more than one expert, the route histogram and the M = 1 path.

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


def count_route_launches(plan, x, ids, w, ws_bytes: int) -> int:
    """Observable oracle: count utq_moe_route kernel launches for a single plan.run_into call."""
    M, H = x.shape
    work = torch.empty(ws_bytes, dtype=torch.uint8, device="cuda")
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
                  rotated_legacy=(0, dict(E=16, H=256, I=256, topk=4, codecs=[0, 1, 1], rots=[1, 0, 0])),
                  one_hot_expert=(0, dict(E=16, H=256, I=256, topk=4)))
    for tag, (mode, kw) in shapes.items():
        plan, _keep = make_plan(seed=101, **kw)
        E, H, I, topk, dt = kw["E"], kw["H"], kw["I"], kw["topk"], kw.get("dtype", torch.bfloat16)
        nbytes = lambda M, p: exact_layout_bytes(E, H, I, topk, M, p, R=2 if tag == "relu2" else 3, shared_su_mode=mode)
        for M in (512, 513, 1025, 2048, 5000) if tag == "distinct" else (1025,):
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
            try:
                run_plan(plan, x, ids, w, ws_bytes=nbytes(M, 512) - 256)
            except RuntimeError as exc:
                assert "the call needs" in str(exc)
            else:
                raise AssertionError(f"{tag} M={M}: a buffer below the smallest pass was accepted")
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
                want = exact_layout_bytes(E, H, I, topk, M, 2048, R=R, shared_su_mode=1 if su_mode == "shared_gu" else 2)
                assert ws_sh == want <= ws_ref, f"act={act} {su_mode}: workspace {ws_sh}, the shared mode needs {want}, mode 0 {ws_ref}"
                results.append({"act": act, "su_mode": su_mode, "alias_su": alias_su, "ws_ref": ws_ref, "ws_sh": ws_sh, "diff": d})

    # Negative guards: identical su values with mismatched scale dtype OR mismatched input rotation (rot&1)
    # must NOT share gate/up su (must remain shared_su_mode=0) and must bit-match a forced-distinct reference plan!
    E, H, I, topk, M = 4, 256, 256, 2, 32  # S=64 > 4*4 -> H16 mode
    x = (torch.randn((M, H), generator=gen, dtype=torch.float32) * 0.4).to(torch.bfloat16).cuda()
    ids = torch.randint(0, E, (M, topk), generator=gen, dtype=torch.int32).cuda()
    w = torch.rand((M, topk), generator=gen, dtype=torch.float32).cuda()
    exp_distinct_ws = exact_layout_bytes(E, H, I, topk, M, 2048)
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
