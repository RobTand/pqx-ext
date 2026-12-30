"""URTQ oracle suite of pqx_ext (V0-V11 of the WS3 kernel spec and the R1 checks), on one supported GPU target.
Usage: python -I tests/urtq_oracle.py --reference URTQ_REFERENCE_PY --fixtures FIXTURE_DIR --out RESULT.json [--only V1,V2]
The reference is the NumPy encoder-contract module (unpack, values, pack, decode, encode_ring); the fixture directory holds
one K<rate>/ directory per rate (model.safetensors, expected.npz). Exit 0 when every selected test passes."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import runpy
import struct
import sys
import time
import traceback
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np

try:
    import torch
except ModuleNotFoundError:
    torch = None

try:
    import pqx_ext
except ModuleNotFoundError:
    pqx_ext = None

RATES = (1, 1.5, 2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)
BOOK_SHA = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
DEV = torch.device("cuda", 0) if torch is not None else None
TESTS = {}


def test(name):
    def deco(fn):
        TESTS[name] = fn
        return fn
    return deco


def bits16(t: torch.Tensor) -> np.ndarray:
    return t.detach().contiguous().view(torch.int16).cpu().numpy().view(np.uint16)


def load_safetensors(path: Path) -> dict:
    raw = path.read_bytes()
    n = struct.unpack("<Q", raw[:8])[0]
    head = json.loads(raw[8:8 + n])
    dt = {"I16": "<i2", "I32": "<i4", "F16": "<f2", "BF16": "<u2", "F32": "<f4"}
    out = {}
    for k, v in head.items():
        if k == "__metadata__":
            continue
        a, b = v["data_offsets"]
        out[k] = np.frombuffer(raw[8 + n + a:8 + n + b], dtype=dt[v["dtype"]]).reshape(v["shape"])
    return out


def slot_map():
    """slot[r, c]: the stream position of weight (k = r, n = c) of a tile (encoder contract)."""
    r, c = np.indices((16, 16))
    return 32 * (c % 8) + 8 * ((r % 8) // 2) + 4 * (c // 8) + 2 * (r // 8) + r % 2


def ref_tiles(ref, trellis: np.ndarray, k2: int) -> np.ndarray:
    """C of every tile of an I16 [Kt, Nt, 8 k2] trellis as [Nt, 16 Kt, 16] FP16 (decode_tiles_into of every id)."""
    if ref is None:
        c = urtq_values(unpack_any(trellis, k2))
    else:
        c = ref.values(ref.unpack(np.ascontiguousarray(trellis), k2 / 2))
    kt, nt = trellis.shape[:2]
    t = c[:, :, slot_map()]                                           # [Kt, Nt, 16, 16]
    return np.ascontiguousarray(t.transpose(1, 0, 2, 3).reshape(nt, 16 * kt, 16))


def plan_of(trellis, su, sv, k2):
    return pqx_ext.Urtq1LinearPlan([trellis], [su], [sv], [k2])


def rand_leaf(rng, K, N, k2, sdt=None):
    if sdt is None:
        sdt = torch.float16
    tr = torch.from_numpy(rng.integers(-32768, 32768, (K // 16, N // 16, 8 * k2), dtype=np.int16)).to(DEV)
    su = torch.from_numpy(rng.uniform(0.5, 2.0, K).astype(np.float32)).to(DEV, sdt)
    sv = torch.from_numpy(rng.uniform(0.5, 2.0, N).astype(np.float32)).to(DEV, sdt)
    return tr, su, sv


def refused(fn, match: str) -> bool:
    """True when fn raises and the message names the intended rule (match), so a call refused for another reason fails."""
    try:
        fn()
    except (RuntimeError, ValueError, TypeError) as e:
        return match in str(e)
    return False


def quiet_call(fn) -> dict:
    """Launches and device allocations of one call: CUDA kernel events (torch.profiler) and the allocator's counter."""
    torch.cuda.synchronize()
    a0 = torch.cuda.memory_stats().get("allocation.all.allocated", 0)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        fn()
        torch.cuda.synchronize()
    a1 = torch.cuda.memory_stats().get("allocation.all.allocated", 0)
    kernels = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    return {"kernels": kernels, "allocations": a1 - a0, "quiet": not kernels and a1 == a0}


def launches(fn, kernel: str) -> int:
    """Launches of one kernel in a call."""
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
        torch.cuda.synchronize()
        fn()
        torch.cuda.synchronize()
        time.sleep(0.005)                                              # the ROCm profiler needs time to flush
    return sum(bool(re.search(rf"\b{kernel}\b", e.name)) for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA)


# ---------------------------------------------------------------- V0: IEEE FP32 (no flush to zero) on every route (R1 P0-1)
def ftz_leaf(K, N, su0, sv0, sdt=None):
    """R1's leaf: k2 = 4, first U32 of tile (0, 0) = 0x40000000 (slot 0 holds s = 1), all other words 0; su[0], sv[0]."""
    if sdt is None:
        sdt = torch.bfloat16
    tr = torch.zeros(K // 16, N // 16, 32, dtype=torch.int16)
    tr[0, 0, 1] = 0x4000
    su = torch.ones(K)
    sv = torch.ones(N)
    su[0], sv[0] = su0, sv0
    return tr.to(DEV), su.to(DEV, sdt), sv.to(DEV, sdt)


def exact_match(got, y64, zero_sum, odt) -> bool:
    """Every output exact: bit for bit (sign included) where the sum is not zero, a zero of either sign where the exact
    sum is zero, and NaN / inf by class and sign."""
    want = rn_out(y64.astype(np.float32), odt)
    fin = np.isfinite(want)
    nz = fin & ~zero_sum
    return bool(classes_ok(got, want) and np.array_equal(got[nz], want[nz]) and np.array_equal(np.signbit(got[nz]), np.signbit(want[nz]))
                and np.all(got[fin & zero_sum] == 0))


@test("V0")
def v0(ref, fixtures):
    """Products that are FP32 subnormals and that sv restores exactly: every output is an exact FP32 value, so each route
    (GEMV, split-K, MMA small / c2, selected columns, a routed role) must give it bit for bit. A flush-to-zero build
    returns 0. K 5120 splits K on every backend, and each reducer launch must agree with info().
    Rows: x[r, 0] in {1, 0.5 (q subnormal, e = -140), -1, 0.25, -0, 0, 2^-3, inf, -inf, NaN}, all else 0."""
    res = {}
    xrows = [1.0, 0.5, -1.0, 0.25, -0.0, 0.0, 2.0 ** -3, np.inf, -np.inf, np.nan]
    variants = {"su 2^-126, sv 2^126": (2.0 ** -126, 2.0 ** 126, False), "su 1, subnormal sv 2^-130": (1.0, 2.0 ** -130, False),
                "su 2^-126, sv 2^126, sv[1] = -0, sv[2] = +0": (2.0 ** -126, 2.0 ** 126, True)}
    for name, (su0, sv0, zeros) in variants.items():
        for K in (16, 1024, 5120):                                     # the split of K 1024 is a choice of each backend's cost model
            tr, su, sv = ftz_leaf(K, 16, su0, sv0)
            if zeros:
                sv[1], sv[2] = -0.0, 0.0
            plan = pqx_ext.Urtq1LinearPlan([tr], [su], [sv], [4])
            C = c_matrix(ref, tr, 4)
            for M in (1, 5, 9, 64):
                xs = np.zeros((M, K), np.float32)
                xs[:, 0] = [xrows[i % len(xrows)] for i in range(M)]
                x = torch.from_numpy(xs).to(DEV, torch.bfloat16)
                with np.errstate(invalid="ignore"):
                    s64 = (f64(x) * f64(su)[None, :]) @ C
                    y64 = s64 * f64(sv)[None, :]
                zero_sum = s64 == 0
                for odt in ("f32", "bf16"):
                    out = torch.empty(M, 16, dtype=TDT[odt], device=DEV)
                    work = torch.empty(max(plan.workspace_bytes(M, -1), 1), dtype=torch.uint8, device=DEV)
                    plan.run_into(x, out, work, None)
                    torch.cuda.synchronize()
                    res[f"{name}, K={K}, M={M}, {odt}"] = exact_match(f64(out), y64, zero_sum, odt)
                    if M <= 9:                                         # selected columns (mode F32), shared ids
                        ids = torch.arange(16, dtype=torch.int32, device=DEV)
                        outc = torch.empty(M, 16, dtype=TDT[odt], device=DEV)
                        plan.columns_into(x, ids, outc, torch.empty(0, dtype=torch.uint8, device=DEV), None)
                        torch.cuda.synchronize()
                        res[f"{name}, K={K}, M={M}, {odt}, columns"] = exact_match(f64(outc), y64, zero_sum, odt)
            for M, key in ((1, "ksplit_m1"), (64, "mma_ksplit_m64")):
                x, out = torch.zeros(M, K, dtype=torch.bfloat16, device=DEV), torch.empty(M, 16, device=DEV)
                work = torch.empty(max(plan.workspace_bytes(M, -1), 1), dtype=torch.uint8, device=DEV)
                split, launched = plan.info()[key], launches(lambda: plan.run_into(x, out, work, None), "urtq_splitk_reduce")
                res[f"{name}, K={K}, M={M}: split {split}, reducers {launched}"] = launched == (split > 1) and (K < 5120 or split > 1)
    rng = np.random.default_rng(60)                                     # a routed gate role (relu2), modes F32 and H16
    for M in (1, 4, 9, 40):
        leaves = [ftz_leaf(16, 16, 2.0 ** -126, 2.0 ** 126), rand_leaf(rng, 16, 16, 6)]     # BF16 su, sv: 2^-126 and 2^126
                                                                                             # are not FP16 values
        case = MoeCase(ref, rng, E=1, Eg=1, H=16, I=16, topk=1, act="relu2_no_mul", limit=0.0, codecs=[1], rots=[0], k2s=[4, 6], leaves=leaves)
        xs = np.zeros((M, 16), np.float32)
        xs[:, 0] = [[1.0, 0.5, 2.0 ** -3, 0.25][i % 4] for i in range(M)]
        x = torch.from_numpy(xs).to(DEV, torch.float16)
        ids = torch.zeros(M, 1, dtype=torch.int32, device=DEV)
        w = torch.ones(M, 1, dtype=torch.float32, device=DEV)
        out, work = case.run(x, ids, w)
        r = case.check(x, ids, w, out, work)
        a_off, _ = moe_layout(1, M, case.Ia)
        act0 = work[a_off:a_off + M * case.Ia * 4].view(torch.float32).view(M, case.Ia)[:, 0].cpu().numpy()
        res[f"routed role M={M}"] = r["act"] <= 1 and r["y"] <= 1 and r["out"] <= 1 and bool((act0 > 0).all())
        res[f"routed role M={M}: ratios"] = {k: r[k] for k in ("act", "y", "out", "pad_zero", "cast_class")} | {"act0_min": float(act0.min())}
    return {"cases": res, "pass": all(v for k, v in res.items() if not k.endswith(": ratios"))}


# ---------------------------------------------------------------- V8s: split-K launches under capture and replay (R1 P1-5)
@test("V8s")
def v8s(ref, fixtures):
    """An underfilled projection splits K: info() reports the factor, the workspace is nonzero, the replay of the captured
    graph launches the route kernel and urtq_splitk_reduce, and replays equal eager runs bit for bit (one fixed reduction
    order). The wide control neither splits nor needs workspace nor launches the reducer."""
    rng = np.random.default_rng(88)
    res, ok = {}, True
    slots = plan_of(*rand_leaf(rng, 256, 64, 8), 8).info()["slots_gemv_r1"]
    wide = 64 * 2 * slots                                              # 2 x slots groups: two full waves, no split
    for name, K, ns, k2s, M, split in (("narrow 5120x48 M=1 k2=12", 5120, [48], [12], 1, True),
                                       ("narrow 5120x48 M=1 k2=6 (lo)", 5120, [48], [6], 1, True),
                                       ("narrow 5120x48 M=4", 5120, [48], [16], 4, True),
                                       ("narrow 5120x48 M=8", 5120, [48], [6], 8, True), ("narrow 5120x48 MMA M=16", 5120, [48], [9], 16, True),
                                       ("wave tail 2560x9728 M=1", 2560, [9728], [6], 1, None),
                                       (f"control 256x{wide} M=1 (two waves)", 256, [wide], [8], 1, False)):
        lin = Linear(ref, rng, K, ns, k2s, torch.bfloat16)
        info = lin.plan.info()
        ks = info[f"ksplit_m{M}"] if M <= 8 else info["mma_ksplit_m16"]
        need = lin.plan.workspace_bytes(M, -1)
        x = rand_x(rng, M, K, "bf16")
        out = torch.empty(M, lin.N, dtype=torch.bfloat16, device=DEV)
        work = torch.empty(max(need, 1), dtype=torch.uint8, device=DEV)
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            lin.plan.run_into(x, out, work, None)
        torch.cuda.current_stream().wait_stream(s)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            lin.plan.run_into(x, out, work, None)
        same = True
        for _ in range(3):
            x.copy_(rand_x(rng, M, K, "bf16"))
            g.replay()
            torch.cuda.synchronize()
            a = out.clone()
            lin.plan.run_into(x, out, work, None)
            torch.cuda.synchronize()
            same = same and torch.equal(a.view(torch.int16), out.view(torch.int16))
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize()
            g.replay()
            torch.cuda.synchronize()
            if getattr(torch.version, "hip", None) is not None:
                time.sleep(0.005)
        names = [e.name for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        want_kernel = (f"urtq_gemv_lo_r{M}" if max(k2s) <= 8 else f"urtq_gemv_r{M}") if M <= 8 else "urtq_mma_small"
        pat = re.compile(rf"\b{re.escape(want_kernel)}\b")
        reducer = sum(bool(re.search(r"\burtq_splitk_reduce\b", n)) for n in names)
        route = sum(bool(pat.search(n)) for n in names)
        y64, S, sv, A = lin.reference(x)
        mx = bound_check(f64(out), y64, S, sv, A, K, "bf16", "F32" if M <= 8 else "H16", depth_f32(K) if M <= 8 else K)[0]
        row = {"ksplit": ks, "workspace": need, "want_kernel": want_kernel, "replay_reducer_launches": reducer,
               "replay_route_launches": route, "replay_equals_eager": same, "ratio_max": round(mx, 4)}
        want_split = ks > 1 if split is None else split
        row["pass"] = bool(same and mx <= 1.0 and route == 1 and ((ks > 1 and need > 0 and reducer == 1) if want_split else
                                                                  (ks == 1 and need == 0 and reducer == 0)) and (split is None or (ks > 1) == split))
        ok = ok and row["pass"]
        res[name] = row
    return {"cases": res, "pass": bool(ok)}


# ---------------------------------------------------------------- V1: the codeword, every state
def urtq_codebook() -> np.ndarray:
    """Compute the 1,021 FP16 entries with exact FP64 intermediates."""
    g, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype(np.float64)
    t = ((1024 + np.arange(1021, dtype=np.float64)) * g + b).astype("<f2").astype(np.float64)
    return (t * (1 + t * t).astype("<f2")).astype("<f2")


def urtq_indices(states):
    h = (np.asarray(states, dtype=np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    return sum((h >> s) & 255 for s in (0, 8, 16, 24)).astype(np.int64)


def urtq_values(states: np.ndarray) -> np.ndarray:
    return urtq_codebook()[urtq_indices(states)]


@test("V1")
def v1(ref, fixtures):
    out = torch.empty(65536, dtype=torch.float16, device=DEV)
    pqx_ext._urtq._codeword_into(out)
    torch.cuda.synchronize()
    dev = bits16(out)
    want = ref.values(np.arange(65536)).view(np.uint16)
    book = urtq_codebook()
    sha = hashlib.sha256(book.tobytes()).hexdigest()
    z = urtq_indices(np.arange(65536))
    via_z = book.view(np.uint16)[z]
    res = {"states": 65536, "mismatch_vs_reference": int((dev != want).sum()), "mismatch_vs_book": int((dev != via_z).sum()),
           "book_sha256": sha, "book_sha_ok": sha == BOOK_SHA, "reachable_z": int(len(np.unique(z)))}
    res["pass"] = res["mismatch_vs_reference"] == 0 and res["mismatch_vs_book"] == 0 and res["book_sha_ok"]
    return res


# ---------------------------------------------------------------- V2: WS0 fixtures, every rate
@test("V2")
def v2(ref, fixtures):
    rows = {}
    for k in RATES:
        d = Path(fixtures) / f"K{k}".replace(".", "p")
        st = load_safetensors(d / "model.safetensors")
        z = np.load(d / "expected.npz")["z"]                          # [16, 32] f2
        tr = torch.from_numpy(st["proj.ext.trellis"].copy()).to(DEV)
        su = torch.from_numpy(st["proj.su"].copy()).to(DEV)
        sv = torch.from_numpy(st["proj.sv"].copy()).to(DEV)
        k2 = int(2 * k)
        plan = plan_of(tr, su, sv, k2)
        ids = torch.tensor([0, 1, -1, 2, 1, 1 << 30], dtype=torch.int32, device=DEV)
        out = torch.full((6, 16, 16), float("nan"), dtype=torch.float16, device=DEV)
        plan.decode_tiles_into(ids, out)
        o = bits16(out)
        zb = z.view(np.uint16)
        ok = (np.array_equal(o[0], zb[:, :16]) and np.array_equal(o[1], zb[:, 16:]) and np.array_equal(o[4], zb[:, 16:])
              and not o[2].any() and not o[3].any() and not o[5].any())
        marker_ok = st["proj.urtq1"].tobytes() == struct.pack("<I", 0x31515455)
        rows[f"k2={k2}"] = {"bit_exact": bool(ok), "marker": marker_ok, "payload_bytes": int(sum(a.nbytes for a in st.values()))}
    return {"rates": rows, "pass": all(r["bit_exact"] and r["marker"] for r in rows.values())}


# ---------------------------------------------------------------- V2b: decode_tiles_into on 100,000 random tiles per rate
@test("V2b")
def v2b(ref, fixtures):
    rng = np.random.default_rng(20261220)
    rows = {}
    for k in RATES:
        k2 = int(2 * k)
        K, N = 16 * 100, 16 * 1000
        tr, su, sv = rand_leaf(rng, K, N, k2)
        plan = plan_of(tr, su, sv, k2)
        ids = torch.arange(N // 16, dtype=torch.int32, device=DEV)
        out = torch.empty((N // 16, K, 16), dtype=torch.float16, device=DEV)
        plan.decode_tiles_into(ids, out)
        want = ref_tiles(ref, tr.cpu().numpy(), k2).view(np.uint16)
        got = bits16(out)
        rows[f"k2={k2}"] = {"tiles": (K // 16) * (N // 16), "mismatch": int((got != want).sum())}
    return {"rates": rows, "pass": all(r["mismatch"] == 0 for r in rows.values())}


# ---------------------------------------------------------------- V7 (S1 part): plan and decode_tiles_into refusals
@test("V7")
def v7(ref, fixtures):
    """Each refusal must name its rule (an aligned, contiguous, correctly shaped operand except for the one defect)."""
    rng = np.random.default_rng(7)
    tr, su, sv = rand_leaf(rng, 64, 48, 6)
    P = pqx_ext.Urtq1LinearPlan
    wide = torch.from_numpy(rng.integers(-32768, 32768, (4, 3, 96), dtype=np.int16)).to(DEV)
    cases = {
        "k2 15": (lambda: P([tr], [su], [sv], [15]), "k2 must be in 2..14 or 16"),
        "k2 1": (lambda: P([tr], [su], [sv], [1]), "k2 must be in 2..14 or 16"),
        "trellis shape vs k2": (lambda: P([tr], [su], [sv], [7]), "trellis dim 2 is 48, want 56"),
        "N not 16-aligned": (lambda: P([tr], [su], [sv[:40].clone()], [6]), "every N must be a positive multiple of 16"),
        "su and sv dtypes differ within a leaf": (lambda: P([tr], [su], [sv.to(torch.bfloat16)], [6]), "sv has dtype"),
        "trellis dtype": (lambda: P([tr.to(torch.int32)], [su], [sv], [6]), "trellis has dtype"),
        "no leaves": (lambda: P([], [], [], []), "give 1 to 4"),
        "5 leaves": (lambda: P([tr] * 5, [su] * 5, [sv] * 5, [6] * 5), "give 1 to 4"),
        "noncontiguous trellis": (lambda: P([wide[:, :, :48]], [su], [sv], [6]), "must be a contiguous plain tensor"),
        "cpu trellis": (lambda: P([tr.cpu()], [su], [sv], [6]), "trellis must be a device tensor"),
    }
    plan = P([tr], [su], [sv], [6])
    two = P([tr, tr], [su, su], [sv, sv], [6, 6])
    mixed = P([tr, tr], [su, su.to(torch.bfloat16)], [sv, sv.to(torch.bfloat16)], [6, 6])     # per-leaf dtype (R1 P1-2)
    trb, sub, svb = rand_leaf(rng, 64, 256, 16)
    plan_b = P([trb], [sub], [svb], [16])
    ids = torch.zeros(2, dtype=torch.int32, device=DEV)
    h = lambda *shape: torch.empty(*shape, dtype=torch.float16, device=DEV)
    cases.update({
        "tiles: multi-leaf plan": (lambda: two.decode_tiles_into(ids, h(2, 64, 16)), "needs a single-leaf plan"),
        "tiles: out shape": (lambda: plan.decode_tiles_into(ids, h(2, 48, 16)), "out dim 1 is 48, want 64"),
        "tiles: out dtype": (lambda: plan.decode_tiles_into(ids, torch.empty(2, 64, 16, device=DEV)), "out has dtype"),
        "tiles: ids dtype": (lambda: plan.decode_tiles_into(ids.long(), h(2, 64, 16)), "tile_ids has dtype"),
        "tiles: out aliases trellis": (lambda: plan_b.decode_tiles_into(ids, trb.view(torch.float16).reshape(-1)[:2048].view(2, 64, 16)),
                                       "a written buffer overlaps an input"),
        "workspace: negative rows": (lambda: plan.workspace_bytes(-1, -1), "rows must be in [0, 2^31)"),
        "workspace: selected on multi-leaf": (lambda: two.workspace_bytes(4, 3), "selected columns need a single-leaf plan"),
    })
    res = {name: refused(fn, m) for name, (fn, m) in cases.items()}
    res["G=0: no launch, no allocation"] = quiet_call(lambda: plan.decode_tiles_into(torch.empty(0, dtype=torch.int32, device=DEV),
                                                                                    h(0, 64, 16)))["quiet"]
    target_codes = {
        "sm_121a": 1, "gfx1201": 2,
        "sm_80": 3, "sm_86": 4, "sm_89": 5, "sm_90": 6, "sm_120": 7,
        "gfx1151": 8, "gfx1100": 9,
    }
    cur_target = pqx_ext.urtq1_target(0)
    info = plan.info()
    res["info"] = (info["abi"] == 1 and info["target"] == target_codes.get(cur_target, -1) and info["m_gemv"] == 8
                   and all(f"ksplit_m{m}" in info for m in (1, 2, 4, 8)) and (mixed.info()["scale_bf16_0"], mixed.info()["scale_bf16_1"]) == (0, 1))
    res["per-leaf dtype: two su rows"] = mixed.info()["num_su"] == 2
    res["resident"] = [t.data_ptr() for t in plan.resident_tensors()] == [tr.data_ptr(), su.data_ptr(), sv.data_ptr()]
    res["target"] = cur_target in target_codes and pqx_ext.urtq1_target(-1) == "" and pqx_ext.urtq1_target(99) == ""
    res["abi_version"] = pqx_ext.URTQ1_ABI_VERSION == 1
    return {"cases": res, "pass": all(res.values())}


# ---------------------------------------------------------------- V8 / V11 (S1 part): decode tiles under a graph, 10 runs
@test("V8")
def v8(ref, fixtures):
    rng = np.random.default_rng(8)
    tr, su, sv = rand_leaf(rng, 256, 512, 14)
    plan = plan_of(tr, su, sv, 14)
    ids = torch.zeros(9, dtype=torch.int32, device=DEV)
    out = torch.empty(9, 256, 16, dtype=torch.float16, device=DEV)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        plan.decode_tiles_into(ids, out)
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        plan.decode_tiles_into(ids, out)
    ok = True
    for rep in range(5):
        ids.copy_(torch.from_numpy(rng.integers(-3, 40, 9).astype(np.int32)))
        g.replay()
        torch.cuda.synchronize()
        replay = bits16(out).copy()
        eager = torch.empty_like(out)
        plan.decode_tiles_into(ids, eager)
        ok = ok and np.array_equal(replay, bits16(eager))
    return {"replays": 5, "pass": bool(ok)}


@test("V11")
def v11(ref, fixtures):
    rng = np.random.default_rng(11)
    tr, su, sv = rand_leaf(rng, 512, 256, 9)
    plan = plan_of(tr, su, sv, 9)
    ids = torch.arange(16, dtype=torch.int32, device=DEV)
    first = None
    ok = True
    for _ in range(10):
        out = torch.empty(16, 512, 16, dtype=torch.float16, device=DEV)
        plan.decode_tiles_into(ids, out)
        b = bits16(out)
        first = b if first is None else first
        ok = ok and np.array_equal(b, first)
    return {"runs": 10, "pass": bool(ok)}


# ---------------------------------------------------------------- shared FP64 oracle of the dense routes
U = 2.0 ** -24
TDT = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32} if torch is not None else {}


def ulp(y: np.ndarray, fmt: str) -> np.ndarray:
    """One unit in the last place of |y| in the output format (the subnormal spacing at the bottom)."""
    p, emin = {"f16": (10, -14), "bf16": (7, -126), "f32": (23, -126)}[fmt]
    e = np.floor(np.log2(np.maximum(np.abs(y), 1e-300)))
    return np.exp2(np.maximum(e, emin) - p)


def urtq_matrix(ref, tr: np.ndarray, k2: int) -> np.ndarray:
    t = ref_tiles(ref, tr, k2).astype(np.float64)                     # [Nt, K, 16]
    return np.ascontiguousarray(t.transpose(1, 0, 2).reshape(t.shape[1], -1))


def c_matrix(ref, tr: torch.Tensor, k2: int) -> np.ndarray:
    return urtq_matrix(ref, tr.cpu().numpy(), k2)


def f64(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().astype(np.float64)


class Linear:
    """Leaves of one plan with their FP64 operands; reference(x) gives (y64, S, sv, A) for the bound checks. sdt is one
    scale dtype or one per leaf; share_su lists the leaf whose su bits a leaf repeats (in its own dtype)."""
    def __init__(self, ref, rng, K, ns, k2s, sdt=None, share_su=False, su_scale=1.0, sv_scale=1.0):
        if sdt is None:
            sdt = torch.float16
        self.leaves, self.C, self.k2s = [], [], k2s
        share = share_su if isinstance(share_su, list) else [0 if share_su else i for i in range(len(ns))]
        sdts = sdt if isinstance(sdt, list) else [sdt] * len(ns)
        sus = []
        for li, (n, k2) in enumerate(zip(ns, k2s)):
            sdt = sdts[li]
            tr, su, sv = rand_leaf(rng, K, n, k2, sdt)
            su = sus[share[li]].view(torch.int16).view(sdt).clone() if share[li] < li else su
            sus.append(su)
            su = (su.float() * su_scale).to(sdt)
            sv = (sv.float() * sv_scale).to(sdt)
            self.leaves.append((tr, su, sv))
            self.C.append(c_matrix(ref, tr, k2))
        self.plan = pqx_ext.Urtq1LinearPlan([l[0] for l in self.leaves], [l[1] for l in self.leaves],
                                            [l[2] for l in self.leaves], list(k2s))
        self.K, self.N = K, sum(ns)

    def reference(self, x: torch.Tensor):
        """y64 [M, N], S = |q| |C| [M, N], |sv| [N] and A [M, N]: the max |q| of the su row of each column's leaf."""
        xs = f64(x)
        ys, Ss, sv_all, As = [], [], [], []
        for (tr, su, sv), C in zip(self.leaves, self.C):
            q = xs * f64(su)[None, :]                                  # exact products of two 11/8-bit values
            ys.append((q @ C) * f64(sv)[None, :])
            Ss.append(np.abs(q) @ np.abs(C))
            sv_all.append(np.abs(f64(sv)))
            As.append(np.repeat(np.abs(q).max(axis=1, keepdims=True), C.shape[1], axis=1))
        return np.concatenate(ys, 1), np.concatenate(Ss, 1), np.concatenate(sv_all), np.concatenate(As, 1)

    def run(self, x, odt, bias=None):
        return run_linear(self.plan, x, self.N, odt, bias)


def run_linear(plan, x, N, odt, bias=None):
    out = torch.empty(x.shape[0], N, dtype=TDT[odt], device=DEV)
    work = torch.empty(max(plan.workspace_bytes(x.shape[0], -1), 1), dtype=torch.uint8, device=DEV)
    plan.run_into(x, out, work, bias)
    torch.cuda.synchronize()
    return out


# For one 16-deep step, S = sum |products| and T = |incoming partial sum| + S >= 2^E.
# E is the largest alignment exponent in a fused addition. Both truncations go toward zero.
# The largest term is exact. Alignment loses < (g - 1) D from zero or < g D with an incoming sum.
# At result exponent E, truncation to 24 significant bits loses at most (2^(p - 23) - 1) D.
# For a larger result exponent, T grows at least as fast as the final grid spacing.
# sm_86 (Ampere) uses two sequential fused additions of g = 8 products, p = 24 fraction bits.
# D = U * 2^E. Final loss <= D at E. From zero (K = 16), ((7 + 1) + (8 + 1)) U*S = 17 U*S.
# With an incoming sum, ((8 + 1) + (8 + 1)) U*T = 18 U*T.
# sm_121a (Blackwell) uses one fused addition of g = 16 products, p = 25 fraction bits.
# D = (U / 2) * 2^E. From zero, (15 + 3) U*S / 2 = 9 U*S. With an incoming sum, (16 + 3) U*T / 2 = 9.5 U*T.
# For gfx* targets, 18 is an empirical upper envelope until we model RDNA accumulator precision.
C_H16 = 18.0
H16_EXACT_MODEL = {"sm_80": (8, 24), "sm_86": (8, 24), "sm_89": (8, 24),
                   "sm_90": (16, 25), "sm_100": (16, 25), "sm_120": (16, 25), "sm_121a": (16, 25)}


def gamma(d: int) -> float:
    return d * U / (1 - d * U)


def bound(y64, S, sv, A, K, odt, mode, d):
    """The bound of |y - y64| of one unbiased output (mode F32 or H16 of the spec, section 2.5): accumulation (F32: depth d;
    H16: the FP16 operand rounding, its underflow per leaf A [M, N], and K / 16 MMA steps), the sv product, the output."""
    if mode == "F32":
        b = sv[None, :] * (gamma(d) + U) * S
    else:
        b = sv[None, :] * (2.0 ** -11 * S + K * A * 2.0 ** -38 * 1.51 + C_H16 * (K // 16) * U * S) + U * np.abs(y64)
    return b + ulp(y64, odt) / 2 + (ulp(y64, "f32") / 2 if odt != "f32" else 0)


def ratios(y, yb, b):
    """|y - yb| / b over the finite references. inf when an output is not finite where its reference is, or no ratio is a
    number (a NaN ratio can never pass); the nonfinite references are compared by class and sign (classes_ok)."""
    y, yb, b = np.broadcast_arrays(y, yb, b)
    fin = np.isfinite(yb)
    r = np.abs(y[fin] - yb[fin]) / np.maximum(b[fin], 1e-300)
    if not np.isfinite(y[fin]).all() or np.isnan(r).any():
        return np.array([np.inf])
    return r if r.size else np.array([0.0])


def classes_ok(y, yb) -> bool:
    """NaN where the reference is NaN, and +-inf with the sign of the reference."""
    return bool(np.array_equal(np.isnan(y), np.isnan(yb)) and np.array_equal(np.isposinf(y), np.isposinf(yb))
                and np.array_equal(np.isneginf(y), np.isneginf(yb)))


def stats(r):
    return float(r.max()), float(np.percentile(r, 50)), float(np.percentile(r, 99))


def bound_check(y, y64, S, sv, A, K, odt, mode, d):
    """(max, p50, p99) of |y - y64| / bound over the finite references; inf when a class differs."""
    r = ratios(y, y64, bound(y64, S, sv, A, K, odt, mode, d))
    return stats(r) if classes_ok(y, y64) else (np.inf, np.inf, np.inf)


def rn_out(v: np.ndarray, odt: str) -> np.ndarray:
    """Round FP32 values to the output format (round to nearest even), as FP64."""
    v = np.asarray(v, dtype=np.float32)
    if odt == "f32":
        return v.astype(np.float64)
    if odt == "f16":
        return v.astype(np.float16).astype(np.float64)
    b = v.view(np.uint32).astype(np.uint64)
    nan = np.isnan(v)
    r = ((b + 0x7FFF + ((b >> 16) & 1)) >> 16) << 16
    return np.where(nan, np.nan, r.astype(np.uint32).view(np.float32).astype(np.float64))


def bias_check(y_nobias, y_bias, bias, odt) -> bool:
    """The biased output is bitwise RN_out(RN32(u + b)) of the unbiased output u (K:179): an independent dtype add."""
    want = rn_out(rn_out(y_nobias, odt).astype(np.float32) + f64(bias).astype(np.float32)[None, :], odt)
    return bool(np.array_equal(np.nan_to_num(want, nan=7.0), np.nan_to_num(y_bias, nan=7.0)) and classes_ok(y_bias, want))


def rand_x(rng, M, K, xdt, scale=1.0):
    return torch.from_numpy((rng.standard_normal((M, K)) * scale).astype(np.float32)).to(DEV, TDT[xdt])


def depth_f32(K):
    """Longest FP32 rounding chain of one GEMV output: 16 FMAs per k tile of a warp, 8 warp sums, 16 slice sums, sv."""
    return 16 * -(-(K // 16) // 8) + 8 + 16 + 1


# ---------------------------------------------------------------- V3: GEMV mode F32 (M 1..8), stacked, split-K, bias
@test("V3")
def v3(ref, fixtures):
    rng = np.random.default_rng(3)
    cases = [  # (K, ns, k2s, share_su, scale dtypes)
        (2048, [2048], [4], False, None), (2048, [512], [5], False, None), (1792, [2048], [7], False, None),
        (5120, [48], [12], False, None), (2560, [9728], [6], False, None), (2048, [2048, 512, 512], [8, 9, 10], False, None),
        (2048, [1792, 1792], [11, 13], True, None), (1024, [256, 128, 64, 32], [14, 16, 4, 6], False, None),
        (5120, [48, 48], [16, 14], True, None),
        # per-leaf scale dtype (R1 P1-2): mixed F16 / BF16 leaves, and equal su bits in two dtypes (two su rows)
        (2048, [512, 256, 128], [6, 9, 12], [0, 1, 0], [torch.float16, torch.bfloat16, torch.float16]),
        (1024, [256, 256], [8, 8], [0, 0], [torch.bfloat16, torch.float16]),
        (2048, [512], [2], False, None), (5120, [48], [3], False, None), (2560, [1024], [3], False, None), (1024, [256, 128, 64], [2, 3, 6], False, None),
    ]
    combos = [("f16", torch.float16, "f16"), ("bf16", torch.bfloat16, "bf16"), ("f16", torch.bfloat16, "f32"),
              ("bf16", torch.float16, "f32")]
    rows, worst, bias_ok = [], 0.0, True
    for ci, (K, ns, k2s, share, sdts) in enumerate(cases):
        for M in (1, 2, 3, 4, 5, 8):
            xdt, sdt, odt = combos[(ci + M) % len(combos)]
            lin = Linear(ref, rng, K, ns, k2s, sdts or sdt, share)
            x = rand_x(rng, M, K, xdt)
            out = f64(lin.run(x, odt))
            y64, S, sv, A = lin.reference(x)
            mx, p50, p99 = bound_check(out, y64, S, sv, A, K, odt, "F32", depth_f32(K))
            worst = max(worst, mx)
            row = {"K": K, "N": ns, "k2": k2s, "M": M, "x": xdt, "scale": str(sdts or sdt), "out": odt, "ratio_max": round(mx, 4),
                   "p50": round(p50, 5), "p99": round(p99, 4), "num_su": lin.plan.info()["num_su"]}
            if (ci + M) % 2:                                                # bias: unbiased bound above, then the add bitwise
                bias = torch.from_numpy(rng.standard_normal(lin.N).astype(np.float32)).to(DEV, TDT[odt])
                bias[: lin.N // 4] = -torch.from_numpy(out[0, : lin.N // 4].astype(np.float32)).to(DEV, TDT[odt])   # cancellation
                bias[lin.N // 4] = 2.0 ** 10                                 # a power of two
                row["bias_bitwise"] = bias_check(out, f64(lin.run(x, odt, bias)), bias, odt)
                bias_ok = bias_ok and row["bias_bitwise"]
            rows.append(row)
    want_su = {9: 2, 10: 2}                                             # su rows of the two per-leaf dtype cases
    su_ok = all(r["num_su"] == want_su[i] for i in want_su for r in rows[6 * i: 6 * i + 6])
    return {"cases": rows, "ratio_max": worst, "bias_bitwise": bias_ok, "su_rows_by_dtype": su_ok,
            "pass": worst <= 1.0 and bias_ok and su_ok}


# ---------------------------------------------------------------- V4: MMA / WMMA mode H16 (M > 8)
@test("V4")
def v4(ref, fixtures):
    rng = np.random.default_rng(4)
    rows, worst = [], 0.0
    for M, (K, ns, k2s, *share), (xdt, sdt, odt) in [
            (9, (2048, [512], [4]), ("f16", torch.float16, "f16")), (16, (2048, [2048, 512], [6, 8]), ("bf16", torch.bfloat16, "bf16")),
            (16, (1792, [2048], [16]), ("f16", torch.bfloat16, "f32")), (17, (5120, [48], [12]), ("bf16", torch.float16, "bf16")),
            (64, (2048, [1792, 1792], [5, 7]), ("f16", torch.float16, "f32")), (128, (1024, [256, 64], [14, 9]), ("bf16", torch.bfloat16, "bf16")),
            (33, (1024, [64, 64, 128, 32], [4, 6, 8, 16], [0, 0, 2, 3]), ("bf16", torch.float16, "bf16")),
            (512, (2048, [512], [10]), ("f16", torch.float16, "f16")), (2048, (1024, [128], [13]), ("bf16", torch.bfloat16, "f32")),
            (65, (2048, [256, 256], [6, 11], [0, 0]), ("bf16", [torch.bfloat16, torch.float16], "f32")),
            (9, (2048, [512], [2]), ("f16", torch.float16, "f16")), (16, (5120, [48], [3]), ("bf16", torch.bfloat16, "bf16")),
            (64, (2048, [1792, 256], [2, 3]), ("bf16", torch.float16, "f32")), (128, (1024, [256], [3]), ("f16", torch.bfloat16, "f32")),
            (512, (2048, [512], [2]), ("bf16", torch.bfloat16, "bf16"))]:
        lin = Linear(ref, rng, K, ns, k2s, sdt, share[0] if share else False)
        x = rand_x(rng, M, K, xdt)
        x[M // 2] *= 2.0 ** -12                                          # rows of different A: a per-row exponent each
        out = lin.run(x, odt)
        y64, S, sv, A = lin.reference(x)
        mx, p50, p99 = bound_check(f64(out), y64, S, sv, A, K, odt, "H16", K)
        worst = max(worst, mx)
        rows.append({"M": M, "K": K, "N": ns, "k2": k2s, "x": xdt, "out": odt, "ratio_max": round(mx, 4),
                     "p50": round(p50, 5), "p99": round(p99, 4)})
    return {"cases": rows, "ratio_max": worst, "pass": worst <= 1.0}


# ---------------------------------------------------------------- V4k: the H16 accumulator constant of this backend (R1 P2-1)
def v4k_step_ratios(y: np.ndarray, q: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Measure raw error. Unit sv and exact power-of-two shifts add no rounding error."""
    assert q.shape[1] % 16 == 0 and q.shape[1] == w.shape[0]
    if not np.isfinite(y).all():
        return np.full_like(y, np.inf, dtype=np.float64)
    y64 = q @ w
    steps = np.zeros_like(y64)
    part = np.zeros_like(y64)
    for k0 in range(0, q.shape[1], 16):
        a, b = q[:, k0:k0 + 16], w[k0:k0 + 16]
        blk = np.abs(a) @ np.abs(b)
        steps += np.abs(part) + blk
        part = part + a @ b
    r = np.where(y == y64, 0.0, np.inf)
    return np.divide(np.abs(y - y64), U * steps, out=r, where=steps > 0)


def v4k_step_constant(y: np.ndarray, q: np.ndarray, w: np.ndarray) -> float:
    return float(v4k_step_ratios(y, q, w).max(initial=0.0))


def h16_exact_step(a, w, acc=Fraction(0), g=8, p=24) -> Fraction:
    """Model one 16-deep step. Use the sum of operand exponents before product normalization."""
    assert len(a) == 16 and len(w) == 16 and 16 % g == 0
    def rational(x):
        return Fraction(x.item() if isinstance(x, np.generic) else x)

    def lg(x):
        e = abs(x.numerator).bit_length() - x.denominator.bit_length()
        return e - (abs(x) < Fraction(2) ** e)

    acc = rational(acc)
    for i in range(0, 16, g):
        pairs = zip(map(rational, a[i:i + g]), map(rational, w[i:i + g]))
        terms = [(x * y, lg(x) + lg(y)) for x, y in pairs if x and y]
        if acc:
            terms.append((acc, lg(acc)))
        if not terms:
            continue
        grid = Fraction(2) ** (max(e for _, e in terms) - p)
        acc = grid * sum(int(v / grid) for v, _ in terms)
        if acc:
            grid = Fraction(2) ** (lg(acc) - 23)
            acc = grid * int(acc / grid)
    return acc


@lru_cache(None)
def same_sign_words(k2: int, ref=None) -> np.ndarray:
    """Find each repeated word that gives positive codewords at every window phase."""
    words = np.arange(65536, dtype=np.uint32)
    pairs = (words << 16) | words
    phases = np.unique((-np.arange(1, 257) * k2 // 2) % 16).astype(np.uint32)
    book = urtq_values(words) if ref is None else ref.values(words)
    states = (pairs[:, None] >> phases) & 0xFFFF
    good = words[(book[states] > 0).all(axis=1)].astype(np.uint16).view(np.int16)
    assert good.size
    return good


def v4k_operands(rng, M, w, regime):
    K, N = w.shape
    rows = np.arange(M)
    if regime == "positive":
        a = np.maximum(np.abs(rng.standard_normal((M, K))), 1e-5)
    elif regime == "wide_exp":
        d = rng.integers(1, 11, (M, K))
        d[:, :10] = np.arange(1, 11)
        sgn = np.where(rng.standard_normal((M, K)) >= 0, 1.0, -1.0)
        a = sgn * np.exp2(-d) * rng.uniform(0.75, 1.0, (M, K))
        a[rows, rng.integers(0, K, M)] = 1.0
    elif regime == "adversarial_trunc":
        target = w[:, rows % N].T
        d, anchor = 10 + rows % 16, (rows // 16) % 16
        a = np.sign(target) * np.exp2(13 - d[:, None]) * rng.uniform(1.0, 2.0, (M, K))
        a[(rows // 256) % 2 == 1] *= -1
        a[rows, anchor] = np.sign(target[rows, anchor]) * 8192.0
        ii = rows[rows >= M // 2]
        order = np.argsort(-np.abs(target[ii]), axis=1, kind="stable")
        j, h = order[:, 0], order[:, 1]
        a[ii, h] = 8192.0
        a[ii, j] = -8192.0 * target[ii, h] / target[ii, j]
    else:
        raise ValueError(regime)
    if regime != "adversarial_trunc":
        a *= (rng.uniform(8192, 16376, M) / np.abs(a).max(axis=1))[:, None]
    a = a.astype(np.float16)
    peak = np.abs(a.astype(np.float32)).max(axis=1)
    assert np.all((peak >= 8192.0) & (peak < 16384.0)) and np.all(a[:, 0] != 0)
    if regime == "positive":
        assert np.all(a > 0) and np.all(w > 0)
    return a


def v4k_make_inputs(rng, M: int, K: int, N: int, k2: int, regime: str, ref=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    shape = (K // 16, N // 16, 8 * k2)
    if regime == "positive":
        words = rng.choice(same_sign_words(k2, ref), (*shape[:2], 1))
        tr = np.broadcast_to(words, shape).copy()
    else:
        tr = rng.integers(-32768, 32768, shape, dtype=np.int16)
    w = urtq_matrix(ref, tr, k2)
    return tr, v4k_operands(rng, M, w, regime), w


def v4k_leaf(tr):
    return (torch.from_numpy(tr).to(DEV), torch.ones(16 * tr.shape[0], dtype=torch.float16, device=DEV),
            torch.ones(16 * tr.shape[1], dtype=torch.float16, device=DEV))


def v4k_linear(leaf, a, k2):
    plan = plan_of(*leaf, k2)
    return f64(run_linear(plan, torch.from_numpy(a).to(DEV), leaf[2].numel(), "f32"))


def v4k_moe(ref, x, k2, leaves, act, limit):
    M, H = x.shape
    I, roles = leaves[0][2].numel(), len(leaves)
    case = MoeCase(ref, None, E=1, Eg=1, H=H, I=I, topk=1, act=act, limit=limit, codecs=[1] * roles,
                   rots=[0] * roles, k2s=[k2] * roles, g2l=np.zeros(1, np.int64), leaves=leaves)
    ids = torch.zeros(M, 1, dtype=torch.int32, device=DEV)
    _, work = case.run(torch.from_numpy(x).to(DEV), ids, torch.ones(M, 1, dtype=torch.float32, device=DEV))
    a_off, y_off = moe_layout(1, M, case.Ia)
    return moe_workspace_f32(work, a_off, M, case.Ia)[:, :I], work, y_off


def v4k_up(ref, k2, tr, a, w, up):
    """Clamp the gate to 2^24. SiLU leaves it unchanged, so the activation shifts the up exponent by 24."""
    K, N = w.shape
    limit = 2.0 ** 24
    x = np.where((a[:, 0] < 0)[:, None], -a, a)
    gate = np.full_like(tr, same_sign_words(k2, ref)[0])
    gate_min = urtq_matrix(ref, gate, k2)[0].min()
    assert float(x[:, 0].min()) * gate_min * 2.0 ** 64 >= 2.0 ** 32 > limit
    q = x.astype(np.float64)
    assert np.abs(q @ w).max() < 0.5 * limit
    # Different scale dtypes force separate gate and up row exponents.
    su = torch.zeros(K, dtype=torch.bfloat16, device=DEV)
    su[0] = 1.0
    sv = torch.full((N,), 2.0 ** 64, dtype=torch.bfloat16, device=DEV)
    down = v4k_leaf(np.zeros((N // 16, K // 16, 8 * k2), np.int16))
    act, _, _ = v4k_moe(ref, x, k2, [(torch.from_numpy(gate).to(DEV), su, sv), up, down], "silu", limit)
    return (act * np.float32(2.0 ** -24)).astype(np.float64), q


def v4k_down(ref, rng, M, K, k2):
    gate, x, _ = v4k_make_inputs(rng, M, 64, K, k2, "positive", ref)
    down, _, w = v4k_make_inputs(rng, M, K, 64, k2, "positive", ref)
    act, work, y_off = v4k_moe(ref, x, k2, [v4k_leaf(gate), v4k_leaf(down)], "relu2_no_mul", 0.0)
    assert np.all(act > 0) and np.all(w > 0)
    e, q = moe_rowexp(act)
    y = moe_workspace_f32(work, y_off, M, 64).astype(np.float64) * np.exp2(-e.astype(np.float64))[:, None]
    return y, q, w


def v4k_exact_check(route, y, q, w, model, worst_only):
    g, p = model
    if worst_only:
        r = v4k_step_ratios(y, q, w)
        indices = [np.unravel_index(r.argmax(), r.shape)]
    else:
        indices = np.ndindex(y.shape)
    result = {"route": route, "M": len(q), "elements": 0, "mismatches": 0}
    for i, j in indices:
        expected = h16_exact_step(q[i], w[:, j], g=g, p=p)
        want = np.float32(float(expected)).view(np.uint32)
        got = np.float32(y[i, j]).view(np.uint32)
        match = got == want if expected else y[i, j] == 0.0
        result["elements"] += 1
        if worst_only or (not match and not result["mismatches"]):
            result.update(row=int(i), col=int(j), expected=f"0x{want:08x}", actual=f"0x{got:08x}")
        result["mismatches"] += int(not match)
    return result


@test("V4k")
def v4k(ref, fixtures):
    """Measure H16 accumulation on exact FP16 operands. Check the modeled K = 16 outputs bit for bit."""
    target = pqx_ext.urtq1_target(0)
    is_hip = bool(getattr(torch.version, "hip", None))
    model = None if is_hip else H16_EXACT_MODEL.get(target)
    rows, checks = [], []

    def score(route, regime, k2, y, q, w):
        M, K = q.shape
        c = v4k_step_constant(y, q, w)
        rows.append({"route": route, "K": K, "M": M, "N": w.shape[1], "k2": k2, "signs": regime,
                     "constant": c, "pass": c <= C_H16})
        if model and K == 16 and regime in ("witness", "adversarial_trunc"):
            checks.append(v4k_exact_check(route, y, q, w, model, worst_only=regime != "witness"))

    rng = np.random.default_rng(44)
    for K, k2, M, sign in ((4096, 6, 16, 1), (8192, 12, 64, 1), (4096, 9, 32, -1), (16384, 4, 16, 1)):
        tr, su, sv = rand_leaf(rng, K, 256, k2)
        xs = rng.integers(1, 960, (M, K)) / 64.0 * (sign if sign > 0 else rng.choice([-1, 1], (M, K)))
        xs[:, 0] = 15.0  # The row shift by 10 is exact in both directions.
        y = v4k_linear((tr, su.fill_(1), sv.fill_(1)), xs.astype(np.float16), k2)
        score("linear", "mixed" if sign < 0 else "pos_x_mixed_w", k2, y, xs, c_matrix(ref, tr, k2))

    M, k2 = 512, 6
    for K, N in ((16, 256), (128, 64)):
        for regime in ("wide_exp", "adversarial_trunc", "positive"):
            tr, a, w = v4k_make_inputs(rng, M, K, N, k2, regime, ref)
            leaf = v4k_leaf(tr)
            score("linear", regime, k2, v4k_linear(leaf, a, k2), a.astype(np.float64), w)
            y, q = v4k_up(ref, k2, tr, a, w, leaf)
            score("urtq_moe_gu_mma", regime, k2, y, q, w)
        score("urtq_moe_down_mma", "positive", k2, *v4k_down(ref, rng, M, K, k2))

    # All 16 rows share one positive tile. Keep four rows of each anchor pattern.
    rng = np.random.default_rng(101)
    tr, a, w = v4k_make_inputs(rng, 16, 16, 16, k2, "positive", ref)
    a[:4] = v4k_operands(rng, 4, w, "wide_exp")
    anchors = v4k_operands(rng, 512, w, "adversarial_trunc")
    a[4:8] = anchors[:4]
    # Pick rows whose first anchor coincides with the largest weight of their target column.
    cols = np.arange(4)
    a[8:12] = anchors[256 + 16 * w[:, cols].argmax(axis=0) + cols]
    score("linear", "witness", k2, v4k_linear(v4k_leaf(tr), a, k2), a.astype(np.float64), w)

    if model:
        elements = sum(c["elements"] for c in checks)
        mismatches = sum(c["mismatches"] for c in checks)
        exact = {"status": "checked", "target": target, "model": list(model), "elements": elements,
                 "mismatches": mismatches, "witness_checks": checks, "pass": elements == 258 and mismatches == 0}
    else:
        print(f"V4k skipped exact bit comparison for unmodeled target {target}. The C_H16 bound check ran.", flush=True)
        exact = {"status": "skipped_unmodeled_target", "target": target, "is_hip": is_hip,
                 "reason": "no exact accumulator model for target; C_H16 bound still enforced", "pass": True}
    return {"constant_max": max(row["constant"] for row in rows), "C_H16": C_H16, "exact_bit_check": exact,
            "cases": rows, "pass": all(row["pass"] for row in rows) and exact["pass"]}


# ---------------------------------------------------------------- V5: the route boundary M = 8 (F32) vs M = 9 (H16)
@test("V5")
def v5(ref, fixtures):
    """y8 (F32 route) and the first 8 rows of y9 (H16 route) are each within their established bound of y64, so their
    difference is within the sum of the two bounds."""
    rng = np.random.default_rng(5)
    res, ok = [], True
    for K, ns, k2s in ((2048, [2048], [6]), (5120, [48], [8]), (1024, [256, 256], [5, 13])):
        lin = Linear(ref, rng, K, ns, k2s)
        x9 = rand_x(rng, 9, K, "bf16")
        y8, y9 = f64(lin.run(x9[:8].contiguous(), "f32")), f64(lin.run(x9, "f32"))[:8]
        y64, S, sv, A = lin.reference(x9)
        b = bound(y64[:8], S[:8], sv, A[:8], K, "f32", "F32", depth_f32(K)) + bound(y64[:8], S[:8], sv, A[:8], K, "f32", "H16", K)
        r = float(ratios(y8, y9, b).max())
        ok = ok and r <= 1.0
        res.append({"K": K, "N": ns, "ratio_max": round(r, 4)})
    return {"cases": res, "pass": ok}


# ---------------------------------------------------------------- V6: edge cases
@test("V6")
def v6(ref, fixtures):
    rng = np.random.default_rng(6)
    res = {}
    lin = Linear(ref, rng, 512, [64], [6])
    tr, su, sv = lin.leaves[0]
    for M in (2, 9):                                                  # zero scales: exact zeros
        su0, sv0 = su.clone(), sv.clone()
        su0[::3] = 0
        sv0[::5] = 0
        p = pqx_ext.Urtq1LinearPlan([tr], [su0], [sv0], [6])
        out = torch.empty(M, 64, dtype=torch.float32, device=DEV)
        p.run_into(rand_x(rng, M, 512, "f16"), out, torch.empty(max(p.workspace_bytes(M, -1), 1), dtype=torch.uint8, device=DEV), None)
        res[f"zero sv -> 0 (M={M})"] = bool((out[:, ::5] == 0).all())
    for M in (3, 7, 12):                                              # extreme scales and FP16 subnormal inputs
        for su_scale, sv_scale in ((2.0 ** -13, 32752.0), (32752.0, 2.0 ** -13)):   # scales in [2^-14, 65504]
            l2 = Linear(ref, rng, 512, [64], [9], torch.float16, False, su_scale, sv_scale)
            x = rand_x(rng, M, 512, "f16", 2.0 ** -20)                # FP16 subnormal activations
            out = l2.run(x, "f32")
            y64, S, sv2, A = l2.reference(x)
            mode, d = ("F32", depth_f32(512)) if M <= 8 else ("H16", 512)
            res[f"extreme scales M={M} su*{su_scale:g}"] = bound_check(f64(out), y64, S, sv2, A, 512, "f32", mode, d)[0] <= 1.0
    for M in (2, 6, 11):                                              # inf and NaN: class and the sign of inf
        x = rand_x(rng, M, 512, "f16")
        x[0, 7] = float("inf")
        x[1, 9] = float("nan")
        x[M - 1, 3] = float("-inf")
        out = f64(lin.run(x, "f32"))
        y64 = lin.reference(x)[0]
        res[f"nonfinite class and sign M={M}"] = classes_ok(out, y64)
    x0 = torch.empty(0, 512, dtype=torch.float16, device=DEV)
    out0 = torch.empty(0, 64, dtype=torch.float16, device=DEV)
    w0 = torch.empty(0, dtype=torch.uint8, device=DEV)
    q = quiet_call(lambda: lin.plan.run_into(x0, out0, w0, None))
    res["M=0: no launch, no allocation"] = q["quiet"]
    q = quiet_call(lambda: lin.plan.columns_into(x0, torch.empty(0, dtype=torch.int32, device=DEV), out0[:, :0], w0, None))
    res["columns M=0: no launch, no allocation"] = q["quiet"]
    return {"cases": res, "pass": all(res.values())}


# ---------------------------------------------------------------- V3c: selective columns (mode F32), shared and per-row ids
NINF = {"f16": 0xFC00, "bf16": 0xFF80}


@test("V3c")
def v3c(ref, fixtures):
    rng = np.random.default_rng(31)
    rows, ok = [], True
    for K, N, k2, M, xdt, odt, per_row, use_bias in ((2048, 512, 4, 3, "f16", "f16", False, True),
                                                    (1792, 2048, 13, 5, "bf16", "f32", True, False),
                                                    (5120, 48, 16, 2, "bf16", "bf16", False, False),
                                                    (1024, 4096, 7, 9, "f16", "f32", True, True)):
        lin = Linear(ref, rng, K, [N], [k2])
        x = rand_x(rng, M, K, xdt)
        shape = (M, 37) if per_row else (37,)
        ids = rng.integers(0, N, shape).astype(np.int32)
        flat = ids.reshape(-1)
        flat[::7] = -1
        flat[3::11] = N
        flat[5::13] = 1 << 30
        flat[1] = flat[2] if flat[2] >= 0 else 0                        # a duplicate
        idt = torch.from_numpy(ids).to(DEV)
        bias = torch.from_numpy(rng.standard_normal(N).astype(np.float32)).to(DEV, TDT[odt]) if use_bias else None
        out = torch.empty(M, 37, dtype=TDT[odt], device=DEV)
        lin.plan.columns_into(x, idt, out, torch.empty(0, dtype=torch.uint8, device=DEV), bias)
        torch.cuda.synchronize()
        y64, S, sv, A = lin.reference(x)
        full = np.broadcast_to(ids, (M, 37))
        valid = (full >= 0) & (full < N)
        sel = lambda a: np.take_along_axis(a, np.where(valid, full, 0), axis=1)
        y = f64(out)
        bsel = None
        if bias is not None:
            bsel = sel(np.broadcast_to(f64(bias)[None, :], (M, N)))
        d = 2 * -(-(K // 16) // 4) + 5 + 1
        b = sel(sv[None, :].repeat(M, 0)) * (d * U / (1 - d * U) + U) * sel(S)
        want = sel(y64) + (bsel if bsel is not None else 0)
        b = b + ulp(sel(y64), odt) / 2 + (ulp(sel(y64), "f32") / 2 if odt != "f32" else 0)
        if bias is not None:
            b = b + ulp(want, odt) / 2 + ulp(want, "f32") / 2
        r = ratios(y[valid], want[valid], b[valid])
        inv_ok = bool(np.all(np.isneginf(y[~valid])))
        if odt != "f32":
            inv_ok = inv_ok and bool(np.all(bits16(out)[~valid] == NINF[odt]))
        ok = ok and float(r.max()) <= 1.0 and inv_ok
        rows.append({"K": K, "N": N, "k2": k2, "M": M, "per_row": per_row, "ratio_max": round(float(r.max()), 4),
                     "invalid_ninf": inv_ok, "invalid": int((~valid).sum())})
    return {"cases": rows, "pass": ok}


# ---------------------------------------------------------------- V7b: run_into and columns_into refusals, spans
@test("V7b")
def v7b(ref, fixtures):
    """Refusals name their rule; the whole workspace is a written span (its unused tail may not alias an input); disjoint
    aligned slices of one allocation run and match separate tensors bit for bit."""
    rng = np.random.default_rng(71)
    tr, su, sv = rand_leaf(rng, 5120, 48, 8)
    plan = plan_of(tr, su, sv, 8)
    two = pqx_ext.Urtq1LinearPlan([tr, tr], [su, su], [sv, sv], [8, 8])
    x = rand_x(rng, 2, 5120, "bf16")
    out = torch.empty(2, 48, dtype=torch.bfloat16, device=DEV)
    need = plan.workspace_bytes(2, -1)
    work = torch.empty(need + 4096, dtype=torch.uint8, device=DEV)
    ids = torch.zeros(4, dtype=torch.int32, device=DEV)
    b16 = lambda *shape: torch.empty(*shape, dtype=torch.bfloat16, device=DEV)
    big = torch.empty(need + 65536, dtype=torch.uint8, device=DEV)            # work whose unused tail holds x
    x_in_tail = big[need + 4096: need + 4096 + 2 * 5120 * 2].view(torch.bfloat16).view(2, 5120)
    x_in_tail.copy_(x)
    xs8 = torch.empty(2 * 5120 * 2 + 16, dtype=torch.uint8, device=DEV)[8:8 + 2 * 5120 * 2].view(torch.bfloat16).view(2, 5120)
    cases = {
        "run: work too small": (lambda: plan.run_into(x, out, work[:need - 1], None), "the call needs"),
        "run: work misaligned": (lambda: plan.run_into(x, out, work[16:], None), "work must be 256 B aligned"),
        "run: x misaligned (8 B)": (lambda: plan.run_into(xs8, out, work, None), "x must be 16 B aligned"),
        "run: out dtype": (lambda: plan.run_into(x, out.half(), work, None), "out has dtype"),
        "run: bias dtype": (lambda: plan.run_into(x, out, work, torch.zeros(48, dtype=torch.float32, device=DEV)), "bias has dtype"),
        "run: x K": (lambda: plan.run_into(x[:, :5104].contiguous(), out, work, None), "x dim 1 is 5104, want 5120"),
        "run: x on cpu": (lambda: plan.run_into(x.cpu(), out, work, None), "x must be on cuda:"),
        "run: out aliases x": (lambda: plan.run_into(x, x.view(-1)[:96].view(2, 48), work, None), "a written buffer overlaps an input"),
        "run: work aliases x": (lambda: plan.run_into(x, out, x.view(torch.uint8).view(-1), None), "a written buffer overlaps an input"),
        "run: work tail holds x": (lambda: plan.run_into(x_in_tail, out, big, None), "a written buffer overlaps an input"),
        "run: work aliases out": (lambda: plan.run_into(x, work[:96 * 2].view(torch.bfloat16).view(2, 48), work, None),
                                  "written buffers overlap"),
        "run: out aliases a trellis": (lambda: plan.run_into(x, tr.view(-1)[:96].view(torch.bfloat16).view(2, 48), work, None),
                                       "a written buffer overlaps an input"),
        "run: out shape": (lambda: plan.run_into(x, b16(2, 47), work, None), "out dim 1 is 47, want 48"),
        "columns: multi-leaf": (lambda: two.columns_into(x, ids, b16(2, 4), work, None), "needs a single-leaf plan"),
        "columns: ids int64": (lambda: plan.columns_into(x, ids.long(), b16(2, 4), work, None), "ids has dtype"),
        "columns: per-row ids rows": (lambda: plan.columns_into(x, torch.zeros(3, 4, dtype=torch.int32, device=DEV), b16(2, 4), work, None),
                                      "ids dim 0 is 3, want 2"),
    }
    res = {k: refused(fn, m) for k, (fn, m) in cases.items()}
    res["workspace monotone"] = all(plan.workspace_bytes(r, -1) <= plan.workspace_bytes(r + 1, -1) for r in range(0, 70))
    res["narrow split needs workspace"] = need > 0 and plan.info()["ksplit_m2"] > 1
    # disjoint aligned slices of one allocation: x, out and work inside one buffer
    pool = torch.empty(65536 + need, dtype=torch.uint8, device=DEV)
    xp = pool[:2 * 5120 * 2].view(torch.bfloat16).view(2, 5120)
    op = pool[32768:32768 + 192].view(torch.bfloat16).view(2, 48)
    wp = pool[65536:65536 + need]
    xp.copy_(x)
    plan.run_into(xp, op, wp, None)
    plan.run_into(x, out, work, None)
    torch.cuda.synchronize()
    res["disjoint slices of one allocation"] = bool(torch.equal(op.view(torch.int16), out.view(torch.int16)))
    return {"cases": res, "need_bytes_M2": need, "pass": all(res.values())}


# ---------------------------------------------------------------- V8b / V11b: run_into and columns_into under graphs, 10 runs
def graph_case(fn, mutate, reps=5):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out = fn()
    ok = True
    for _ in range(reps):
        mutate()
        g.replay()
        torch.cuda.synchronize()
        a = out.detach().clone()
        b = fn()
        torch.cuda.synchronize()
        ok = ok and torch.equal(a.view(torch.uint8), b.view(torch.uint8))
    return ok


@test("V8b")
def v8b(ref, fixtures):
    rng = np.random.default_rng(81)
    res = {}
    for name, K, ns, k2s, M in (("gemv split-K narrow M=1", 5120, [48], [6], 1), ("gemv stacked M=3", 2048, [512, 256], [9, 4], 3),
                                ("mma small M=8", 2048, [256], [12], 8), ("mma c2 M=128", 1024, [256], [14], 128),
                                ("mma c1 M=512", 1024, [128], [5], 512)):
        lin = Linear(ref, rng, K, ns, k2s, torch.bfloat16)
        x = rand_x(rng, M, K, "bf16")
        bias = torch.from_numpy(rng.standard_normal(lin.N).astype(np.float32)).to(DEV, torch.bfloat16)
        work = torch.empty(max(lin.plan.workspace_bytes(M, -1), 1), dtype=torch.uint8, device=DEV)
        out = torch.empty(M, lin.N, dtype=torch.bfloat16, device=DEV)

        def fn(lin=lin, x=x, out=out, work=work, bias=bias):
            lin.plan.run_into(x, out, work, bias)
            return out
        res[name] = graph_case(fn, lambda x=x: x.copy_(rand_x(rng, x.shape[0], x.shape[1], "bf16")))
    lin = Linear(ref, rng, 2048, [512], [10])
    x = rand_x(rng, 4, 2048, "f16")
    ids = torch.zeros(4, 16, dtype=torch.int32, device=DEV)
    out = torch.empty(4, 16, dtype=torch.float16, device=DEV)

    def cfn():
        lin.plan.columns_into(x, ids, out, torch.empty(0, dtype=torch.uint8, device=DEV), None)
        return out
    res["columns per-row ids"] = graph_case(cfn, lambda: ids.copy_(torch.from_numpy(rng.integers(-2, 520, (4, 16)).astype(np.int32))))
    return {"cases": res, "pass": all(res.values())}


@test("V11b")
def v11b(ref, fixtures):
    rng = np.random.default_rng(111)
    res = {}
    for name, K, ns, k2s, M in (("gemv M=2 split", 5120, [48], [16], 2), ("gemv M=4", 2048, [1024], [7], 4),
                                ("mma M=64", 2048, [512], [11], 64), ("mma M=2048", 1024, [256], [8], 2048)):
        lin = Linear(ref, rng, K, ns, k2s)
        x = rand_x(rng, M, K, "f16")
        outs = [bits16(lin.run(x, "f16")) for _ in range(10)]
        res[name] = all(np.array_equal(o, outs[0]) for o in outs)
    return {"cases": res, "pass": all(res.values())}


# ---------------------------------------------------------------- V6m / V8m: routed experts (Urtq1MoePlan)
# The FP64 reference emulates every rounding the routed kernels make that the bound would otherwise have to cover
# (the FP32 input products, the FP32 input had128, the FP16 operands of mode H16 and the RN16 legacy weights), then
# checks the three intermediates the kernels store, each against its own sound bound: act (the activation of gate and
# up, over the interval of the two projection errors), y (the down projection of the device act) and out (the ordered
# FP32 reduction of the device y and its cast). R1 P1-7.
def hadamard128() -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


def unpack_any(tr: np.ndarray, k2: int) -> np.ndarray:
    """The 256 ring windows of every tile for any k2 2..16 (the reference unpack, without its URTQ rate list)."""
    end = np.arange(1, 257) * k2 // 2
    words = np.ascontiguousarray(tr).view("<u4").astype(np.uint64)
    pairs = (np.roll(words, 1, axis=-1) << np.uint64(32)) | words
    return ((pairs[..., (end - 1) // 32] >> ((-end) % 32).astype(np.uint64)) & np.uint64(0xFFFF)).astype(np.uint16)


def mul1_matrix(ref, tr: np.ndarray, k2: int) -> np.ndarray:
    """The legacy weight (1774 (z - 510) - 476) / 2^18 of every window, [K, N] FP64 (exact in FP32)."""
    win = unpack_any(tr, k2).astype(np.uint64)
    h = (win * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    z = sum((h >> np.uint64(s)) & np.uint64(255) for s in (0, 8, 16, 24)).astype(np.float64)
    w = (1774 * (z - 510) - 476) / 2.0 ** 18
    kt, nt = tr.shape[:2]
    t = w[:, :, slot_map()]                                            # [Kt, Nt, 16, 16]
    return np.ascontiguousarray(t.transpose(0, 2, 1, 3).reshape(16 * kt, 16 * nt))


def legacy_ring_decoder(tr: np.ndarray, k2: int) -> np.ndarray:
    """The legacy weights in FP64 from the wire text alone: each ring is one integer of 128 k2 bits, first bit highest, and weight p
    reads the 16 bits that end at bit (p + 1) k2 // 2, around the seam. No code is shared with unpack_any or mul1_matrix."""
    kt, nt, n = tr.shape[0], tr.shape[1], 128 * k2
    out = np.empty((16 * kt, 16 * nt))
    for i in range(kt):
        for j in range(nt):
            ring = 0
            for word in np.ascontiguousarray(tr[i, j]).view("<u4").tolist():
                ring = ring << 32 | word
            ring |= ring << n                                          # the ring twice: a window at the seam is contiguous
            for r in range(16):
                for c in range(16):
                    p = 32 * (c & 7) + 8 * ((r & 7) >> 1) + 4 * (c >> 3) + 2 * (r >> 3) + (r & 1)
                    state = ring >> (n - (p + 1) * k2 // 2) & 0xFFFF
                    z = sum((state * 0x83DCD12D & 0xFFFFFFFF).to_bytes(4, "little"))
                    out[16 * i + r, 16 * j + c] = (1774 * (z - 510) - 476) / 262144
    return out


def square_readout(tr: torch.Tensor, k2: int, M: int) -> np.ndarray:
    """sign(W) RN32(W^2) of the weights [K, N] that the routed kernels decode in calls of M rows: a one-hot input through a relu2 gate gives
    W^2 where su W > 0, so su = 1 and su = -1 give the square and the sign."""
    K, N = 16 * tr.shape[0], 16 * tr.shape[1]
    one = lambda n, v=1.0: torch.full((n,), v, dtype=torch.float16, device=DEV)
    eye, sq = torch.eye(K, dtype=torch.float16, device=DEV), []
    a_off, _ = moe_layout(1, M, N)
    for sign in (1.0, -1.0):
        plan = pqx_ext.Urtq1MoePlan([tr, tr], [one(K, sign), one(N)], [one(N), one(K)], [0, 0], [k2, k2], [0, 0],
                                    torch.zeros(1, dtype=torch.int64, device=DEV), K, N, 1, "relu2_no_mul", 0.0)
        work, act = torch.empty(plan.workspace_bytes(M), dtype=torch.uint8, device=DEV), []
        for a in range(0, K, M):
            plan.run_into(eye[a:a + M], torch.zeros(M, 1, dtype=torch.int32, device=DEV), torch.ones(M, 1, device=DEV),
                          torch.empty(M, K, dtype=torch.float16, device=DEV), work)
            act.append(work[a_off:a_off + M * N * 4].view(torch.float32).view(M, N).clone())
        sq.append(f64(torch.cat(act)))
    return sq[0] - sq[1]


def f32(a) -> np.ndarray:
    return np.asarray(a, dtype=np.float32)


def had128_f32(v: np.ndarray) -> np.ndarray:
    """The device had128 of FP32 rows in IEEE FP32 (lane l holds v[4 l .. 4 l + 3] of each 128 block)."""
    n, K = v.shape
    x = f32(v).reshape(n, K // 128, 32, 4)
    s0, d0, s1, d1 = x[..., 0] + x[..., 1], x[..., 0] - x[..., 1], x[..., 2] + x[..., 3], x[..., 2] - x[..., 3]
    h = np.stack([s0 + s1, d0 + d1, s0 - s1, d0 - d1], -1)
    lane = np.arange(32)
    for i in (1, 2, 4, 8, 16):
        sign = np.where(lane & i, np.float32(-1), np.float32(1))[None, None, :, None]
        h = h * sign + h[:, :, lane ^ i, :]                            # fmaf(h, sign, partner): one rounding
    return (h * np.float32(0.088388347648)).reshape(n, K)


def had128_f64(v: np.ndarray) -> np.ndarray:
    n, K = v.shape
    return (v.reshape(n, K // 128, 128) @ hadamard128().T).reshape(n, K)


def block_sum(v: np.ndarray) -> np.ndarray:
    """Every entry gets the sum of its 128 block: the |H| image of a nonnegative row scaled by sqrt(128)."""
    n, K = v.shape
    return np.repeat(v.reshape(n, K // 128, 128).sum(-1), 128, axis=-1)


def moe_rowexp(q):
    """Return the row exponents and FP16 operands of urtq_moe_rowexp."""
    peak = np.abs(q).max(axis=1)
    # frexp gives floor(log2(peak)) + 1 exactly, including just below a power of two.
    e = np.where(np.isfinite(peak) & (peak > 0), np.frexp(peak)[1] - 14, 0)
    e1 = np.minimum(-e, 127)
    s1 = np.exp2(e1).astype(np.float32)[:, None]
    s2 = np.exp2(-e - e1).astype(np.float32)[:, None]
    return e, ((q * s1) * s2).astype(np.float16).astype(np.float64)


class MoeRole:
    """One (expert, role) entry: the device operands, and the FP64 value and bound of its output on given inputs."""
    def __init__(self, ref, codec, rot, K, N, tr, su, sv, k2):
        self.codec, self.rot, self.K, self.N, self.k2 = codec, rot, K, N, k2
        self.Kp, self.Np = 16 * tr.shape[0], 16 * tr.shape[1]
        self.tr, self.su, self.sv = tr, f64(su), f64(sv)
        self.ref, self._W = ref, None

    def W(self) -> np.ndarray:
        if self._W is None:
            tr = self.tr.cpu().numpy()
            self._W = (c_matrix(self.ref, self.tr, self.k2) if self.codec else mul1_matrix(self.ref, tr, self.k2)).astype(np.float32)
        return self._W

    def eval(self, inp: np.ndarray, mode: str):
        """inp [n, <= K]: the exact values the kernel reads. Returns (y [n, N], bound [n, N]) of the FP32 role output."""
        n = inp.shape[0]
        q = np.zeros((n, self.Kp), dtype=np.float32)
        q[:, :inp.shape[1]] = f32(inp) * f32(self.su[:inp.shape[1]])[None, :]   # RN32(in * su)
        if self.rot & 1:
            q = had128_f32(q)
        W = self.W().astype(np.float64)
        if mode == "F32":
            a, scale = q.astype(np.float64), np.ones((n, 1))
            nkb = -(-self.Kp // 128)
            err_rel = gamma(16 * 8 * -(-nkb // 8) + 8)
        else:
            e, a = moe_rowexp(q)
            if not self.codec:
                W = W.astype(np.float16).astype(np.float64)            # RN16 of the legacy weight
            scale = np.exp2(e.astype(np.float64))[:, None]
            err_rel = C_H16 * -(-self.Kp // 16) * U
        acc = a @ W
        err = err_rel * (np.abs(a) @ np.abs(W))
        if self.rot & 2:
            acc_abs = np.abs(acc) + err
            err = (block_sum(err) + gamma(9) * block_sum(acc_abs)) / np.sqrt(128.0) * (1 + 4 * U)
            acc = had128_f64(acc)
        y = acc * scale * self.sv[None, :]
        b = err * scale * np.abs(self.sv)[None, :]
        b = b + U * (np.abs(y) + b) + 2.0 ** -150
        return y[:, :self.N], b[:, :self.N]


SILU_MIN = -1.2784645427610738                                       # argmin of g sigma(g)
GELU_MIN = -0.7517916243262001                                       # argmin of the tanh GELU


def silu64(g):
    return g / (1 + np.exp(-g))


def gelu64(g):
    return 0.5 * g * (1 + np.tanh(0.7978845608028654 * (g + 0.044715 * g ** 3)))


def unimodal_range(f, lo, hi, argmin):
    vlo, vhi = f(lo), f(hi)
    inside = (lo < argmin) & (argmin < hi)
    return np.where(inside, f(np.full_like(lo, argmin)), np.minimum(vlo, vhi)), np.maximum(vlo, vhi)


def product_range(a0, a1, b0, b1):
    c = np.stack([a0 * b0, a0 * b1, a1 * b0, a1 * b1])
    return c.min(0), c.max(0)


def act_interval(kind, limit, g, eg, u=None, eu=None):
    """[lo, hi] of the activation over g +- eg (and u +- eu), and the FP32 evaluation error bound of the kernel."""
    g0, g1 = g - eg, g + eg
    if kind == "relu2_no_mul":
        lo = np.where(g0 > 0, g0 * g0, 0.0)
        hi = np.where(g1 > 0, g1 * g1, 0.0)
        return lo, hi, U * hi + 2.0 ** -149
    u0, u1 = u - eu, u + eu
    if kind == "silu":
        if limit:
            g0, g1, u0, u1 = np.minimum(g0, limit), np.minimum(g1, limit), np.clip(u0, -limit, limit), np.clip(u1, -limit, limit)
        s0, s1 = unimodal_range(silu64, g0, g1, SILU_MIN)
        lo, hi = product_range(s0, s1, u0, u1)
        # the shared pqx_moe_silu returns -0 where exp(-g) overflows FP32 (g < -88.72); there |silu(g)| < 3e-36
        under = np.where(g0 < -88.0, 3e-36 * np.maximum(np.abs(u0), np.abs(u1)), 0.0)
        return lo, hi, 8 * U * np.maximum(np.abs(lo), np.abs(hi)) + 2.0 ** -148 + under
    s0, s1 = unimodal_range(gelu64, g0, g1, GELU_MIN)
    lo, hi = product_range(s0, s1, u0, u1)
    gm, um = np.maximum(np.abs(g0), np.abs(g1)), np.maximum(np.abs(u0), np.abs(u1))
    return lo, hi, 0.5 * gm * um * 9 * U + 4 * U * np.maximum(np.abs(lo), np.abs(hi)) + 2.0 ** -148


def interval_ratio(v, lo, hi, ev):
    """<= 1 exactly when v lies in [lo - ev, hi + ev]; inf when v is not finite."""
    mid, half = (lo + hi) / 2, (hi - lo) / 2 + ev
    r = np.abs(v - mid) / np.maximum(half, 1e-300)
    return np.where(np.isfinite(v), r, np.inf)


def moe_layout(E, S, Ia):
    """Byte offsets of act [S, Ia] and y [S, H] in the workspace (Urtq1MoePlan::layout, 256 B parts)."""
    al = lambda b: -(-b // 256) * 256
    act = al((E + 1) * 4) + al(S * 4) + al(S * 8)
    return act, act + al(S * Ia * 4)


def moe_workspace_f32(work, offset, rows, cols):
    return work[offset:offset + rows * cols * 4].view(torch.float32).view(rows, cols).cpu().numpy()


class MoeCase:
    """A routed layer: E local experts of R roles (gate[, up], down), a g2l map over Eg global ids, and the plan."""
    def __init__(self, ref, rng, E, Eg, H, I, topk, act, limit, codecs, rots, k2s, sdt=None, g2l=None, leaves=None):
        if sdt is None:
            sdt = torch.float16
        self.R = 2 if act == "relu2_no_mul" else 3
        self.H, self.I, self.topk, self.act, self.limit, self.E, self.Eg = H, I, topk, act, limit, E, Eg
        self.Ia = -(-I // 128) * 128
        c128 = lambda v: -(-v // 128) * 128
        self.roles, tr_l, su_l, sv_l, cod, k2l, rotl = [], [], [], [], [], [], []
        for i in range(E * self.R):
            role = i % self.R
            codec, rot, k2 = codecs[i % len(codecs)], rots[i % len(rots)], k2s[i % len(k2s)]
            K, N = (I, H) if role == self.R - 1 else (H, I)
            Kp, Np = (K, N) if codec == 1 else (c128(K), c128(N))
            tr, su, sv = leaves[i] if leaves is not None else rand_leaf(rng, Kp, Np, k2, sdt)
            self.roles.append(MoeRole(ref, codec, rot, K, N, tr, su, sv, k2))
            tr_l.append(tr); su_l.append(su); sv_l.append(sv); cod.append(codec); k2l.append(k2); rotl.append(rot)
        if g2l is None:
            g2l = -np.ones(Eg, dtype=np.int64)
            g2l[rng.permutation(Eg)[:E]] = np.arange(E)
        self.g2l = g2l
        self.planes = (tr_l, su_l, sv_l)
        self.staged = all(c == 1 and r == 0 for c, r in zip(cod, rotl))
        self.k2_max = max(k2l)
        self.plan = pqx_ext.Urtq1MoePlan(tr_l, su_l, sv_l, cod, k2l, rotl, torch.from_numpy(g2l).to(DEV), H, I, topk, act, limit)

    def run(self, x, ids, w):
        M = x.shape[0]
        out = torch.empty(M, self.H, dtype=x.dtype, device=DEV)
        work = torch.full((max(self.plan.workspace_bytes(M), 1),), 0xFF, dtype=torch.uint8, device=DEV)
        self.plan.run_into(x, ids, w, out, work)
        torch.cuda.synchronize()
        return out, work

    def check(self, x, ids, w, out, work):
        """Ratios (each <= 1 to pass) of act, y and out against their bounds, and the cast class of out."""
        M, S = x.shape[0], x.shape[0] * self.topk
        mode = "F32" if M <= 8 or S <= 4 * self.E else "H16"                # Urtq1MoePlan::moe_h16
        xs, ids_np, ws = f64(x), ids.cpu().numpy().astype(np.int64).reshape(-1), f64(w).reshape(-1)
        a_off, y_off = moe_layout(self.E, S, self.Ia)
        act_f32 = moe_workspace_f32(work, a_off, S, self.Ia)
        ydev_f32 = moe_workspace_f32(work, y_off, S, self.H)
        gid = ids_np
        loc = np.where((gid >= 0) & (gid < self.Eg), self.g2l[np.clip(gid, 0, self.Eg - 1)], -1)
        active = (loc >= 0) & (ws != 0)
        r_act, r_y = [np.zeros(1)], [np.zeros(1)]
        pad_ok, worst = True, {"r": -1.0}
        for l in np.unique(loc[active]):
            s = np.flatnonzero(active & (loc == l))
            tok = s // self.topk
            g, eg = self.roles[l * self.R].eval(xs[tok], mode)
            if self.R == 3:
                u, eu = self.roles[l * self.R + 1].eval(xs[tok], mode)
                lo, hi, ev = act_interval(self.act, self.limit, g, eg, u, eu)
            else:
                lo, hi, ev = act_interval(self.act, self.limit, g, eg)
            act_s = act_f32[s].astype(np.float64)
            ra = interval_ratio(act_s[:, :self.I], lo, hi, ev)
            r_act.append(ra.reshape(-1))
            i, n = np.unravel_index(int(np.argmax(ra)), ra.shape)
            if ra[i, n] > worst["r"]:                                   # the worst element, for the receipt
                worst = {"r": float(ra[i, n]), "expert": int(l), "slot": int(s[i]), "col": int(n), "act": float(act_s[i, n]),
                         "g": float(g[i, n]), "eg": float(eg[i, n]), "lo": float(lo[i, n]), "hi": float(hi[i, n]), "ev": float(ev[i, n])}
                if self.R == 3:
                    worst.update(u=float(u[i, n]), eu=float(eu[i, n]), silu_g_u=float(silu64(g[i, n]) * u[i, n]),
                                 silu_u_g=float(silu64(u[i, n]) * g[i, n]))
            pad_ok = pad_ok and bool((act_s[:, self.I:] == 0).all())
            y, ey = self.roles[l * self.R + self.R - 1].eval(act_s[:, :self.I], mode)
            ydev_s = ydev_f32[s].astype(np.float64)
            r_y.append(ratios(ydev_s, y, ey).reshape(-1) if classes_ok(ydev_s, y) else np.array([np.inf]))
        wy = np.zeros((S, self.H), dtype=np.float64)
        wy[active] = ws[active, None] * ydev_f32.astype(np.float64)[active]
        wy = wy.reshape(M, self.topk, self.H)
        ref_out = wy.sum(1)
        b = gamma(2 * self.topk) * np.abs(wy).sum(1)
        xdt = "bf16" if x.dtype == torch.bfloat16 else "f16"
        top = 65520.0 if xdt == "f16" else 3.3961e38
        o = f64(out)
        sat = np.abs(ref_out) - b >= top                                    # the cast must overflow, with the sign
        fin = np.abs(ref_out) + b < top
        cls = bool(np.all(np.isinf(o[sat]) & (np.sign(o[sat]) == np.sign(ref_out[sat]))) and np.all(np.isfinite(o[fin])))
        bo = b + ulp(np.abs(ref_out) + b, xdt) / 2
        r_out = np.abs(o[fin] - ref_out[fin]) / np.maximum(bo[fin], 1e-300)
        r_out = r_out if r_out.size and not np.isnan(r_out).any() else np.array([np.inf if np.isnan(r_out).any() else 0.0])
        cat = lambda rs: np.concatenate(rs)
        return {"act": float(cat(r_act).max()), "y": float(cat(r_y).max()), "out": float(r_out.max()), "pad_zero": pad_ok,
                "cast_class": cls, "active_slots": int(active.sum()), "saturated": int(sat.sum()), "mode": mode,
                "act_worst": worst}

    def exact_table_bytes(self) -> dict:
        """The resident tensors: the planes, g2l (I64) and the table of exactly 48 E R + 4 E bytes; unique storages."""
        res = self.plan.resident_tensors()
        table, g2l = res[-1], res[-2]
        planes = sum(t.numel() * t.element_size() for ts in self.planes for t in ts)
        storages = {t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in res}
        want = 48 * self.E * self.R + 4 * self.E
        return {"table_numel": table.numel(), "table_storage": table.untyped_storage().nbytes(), "want": want,
                "unique_storage_bytes": sum(storages.values()), "planes_g2l_table": planes + 8 * self.Eg + want,
                "pass": table.numel() == want and table.untyped_storage().nbytes() == want and g2l.numel() == self.Eg
                and sum(storages.values()) == planes + 8 * self.Eg + want}


def routes(rng, case, M, kind="uniform", ids_i64=False, wdt=None, inactive=True):
    """ids [M, topk] and weights of one routing pattern: uniform, one expert, skewed, repeated ids, or remote only."""
    if wdt is None:
        wdt = torch.float32
    local = np.flatnonzero(case.g2l >= 0)
    if kind == "uniform":
        ids = rng.integers(0, case.Eg, (M, case.topk))
    elif kind == "one":
        ids = np.full((M, case.topk), local[0])
    elif kind == "skew":
        ids = np.where(rng.random((M, case.topk)) < 0.9, local[0], rng.choice(local, (M, case.topk)))
    elif kind == "repeat":
        ids = np.repeat(rng.choice(local, (M, 1)), case.topk, axis=1)
    else:                                                               # remote only: an empty rank
        remote = np.flatnonzero(case.g2l < 0)
        ids = rng.choice(remote, (M, case.topk))
    ids = ids.astype(np.int64)
    w = rng.uniform(0.1, 1.0, (M, case.topk)).astype(np.float32)
    if inactive and M * case.topk > 4 and kind in ("uniform", "skew"):
        ids.reshape(-1)[0], ids.reshape(-1)[2], w.reshape(-1)[4] = -1, case.Eg + 5, 0
    return (torch.from_numpy(ids if ids_i64 else ids.astype(np.int32)).to(DEV), torch.from_numpy(w).to(DEV, wdt))


PASS_ROWS = 2048                                                      # default pass capacity (kUrtqMoePassRows in urtq_guards.h)


def moe_run_check(case, rng, M, xdt, kind="uniform", x_scale=1.0, **kw):
    """One call checked against the bounds. Above one pass (the workspace keeps the last pass only) every pass must equal
    the standalone call of its rows bit for bit (the same mode, H16), and a first, a middle and the last pass are
    checked against the bounds. For moderate multi-pass calls, also observes exact urtq_moe_route pass launches."""
    x = rand_x(rng, M, case.H, xdt, x_scale)
    ids, w = routes(rng, case, M, kind, **kw)
    out, work = case.run(x, ids, w)
    if M <= PASS_ROWS:
        r = case.check(x, ids, w, out, work)
    else:
        n_passes = -(-M // PASS_ROWS)
        pass_len = -(-M // n_passes)                                   # balanced passes matching Urtq1MoePlan::run_into
        starts, r, same = list(range(0, M, pass_len)), None, True
        for i, m0 in enumerate(starts):
            m1 = min(M, m0 + pass_len)
            xs, ii, ww = x[m0:m1].contiguous(), ids[m0:m1].contiguous(), w[m0:m1].contiguous()
            o, wk = case.run(xs, ii, ww)
            same = same and torch.equal(o.view(torch.int16), out[m0:m1].view(torch.int16))
            if i in (0, len(starts) // 2, len(starts) - 1):
                ri = case.check(xs, ii, ww, o, wk)
                r = ri if r is None else {**r, **{k: max(r[k], ri[k]) for k in ("act", "y", "out")},
                                          "pad_zero": r["pad_zero"] and ri["pad_zero"], "cast_class": r["cast_class"] and ri["cast_class"]}
        route_ok = True
        if M <= 8192:
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                torch.cuda.synchronize()
                case.plan.run_into(x, ids, w, out, work)
                torch.cuda.synchronize()
                if getattr(torch.version, "hip", None) is not None:
                    time.sleep(0.005)
            route_launches = sum(1 for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA and "urtq_moe_route" in e.name)
            route_ok = (route_launches == len(starts))
            r["route_launches"] = route_launches
        r.update(passes=len(starts), passes_bitwise=bool(same), cast_class=r["cast_class"] and same and route_ok)
    r["pass"] = r["act"] <= 1 and r["y"] <= 1 and r["out"] <= 1 and r["pad_zero"] and r["cast_class"]
    if kind == "remote":
        r["empty_rank_zero"] = bool((out == 0).all())
        r["pass"] = r["pass"] and r["empty_rank_zero"]
    return r


@test("V6m")
def v6m(ref, fixtures):
    rng = np.random.default_rng(61)
    rows, ok = [], True
    specs = [
        ("uniform urtq silu L=7", dict(E=6, Eg=9, H=256, I=384, topk=4, act="silu", limit=7.0, codecs=[1], rots=[0], k2s=[6, 9, 12]), (5, 40), "bf16", {}),
        ("mixed urtq/mul1 silu, rotated down", dict(E=8, Eg=12, H=256, I=400, topk=4, act="silu", limit=0.0, codecs=[1, 0, 0, 1, 0, 0],
                                                    rots=[0, 3, 3, 0, 1, 2], k2s=[4, 8, 13, 9, 16, 5]), (6, 33), "f16", {}),
        ("mixed gelu_tanh", dict(E=4, Eg=4, H=384, I=256, topk=2, act="gelu_tanh", limit=0.0, codecs=[0, 1, 0], rots=[3, 0, 3], k2s=[6, 14, 7]), (3, 17), "bf16", {}),
        ("relu2_no_mul mixed", dict(E=5, Eg=7, H=128, I=512, topk=3, act="relu2_no_mul", limit=0.0, codecs=[1, 0], rots=[0, 3], k2s=[10, 4]), (2, 9), "f16", {}),
        ("decode topk=8", dict(E=8, Eg=8, H=512, I=256, topk=8, act="silu", limit=10.0, codecs=[1], rots=[0], k2s=[5, 11, 16]), (1, 8), "bf16", {}),
        ("clamp boundary L=0.5", dict(E=4, Eg=4, H=256, I=256, topk=2, act="silu", limit=0.5, codecs=[1, 0, 1], rots=[0, 1, 0], k2s=[8, 6, 10]), (4, 12), "bf16", {"x_scale": 4.0}),
        ("cancellation (wide x range)", dict(E=4, Eg=6, H=256, I=256, topk=2, act="silu", limit=0.0, codecs=[1], rots=[0], k2s=[9]), (3, 20), "f16", {"x_scale": 2.0 ** -6}),
        ("1 and 1.5 bits", dict(E=6, Eg=9, H=512, I=256, topk=4, act="silu", limit=10.0, codecs=[1], rots=[0], k2s=[2, 3, 4, 3, 2]), (1, 5, 40), "bf16", {}),
        ("1 and 1.5 bits beside mul1", dict(E=4, Eg=6, H=256, I=384, topk=2, act="silu", limit=0.0, codecs=[1, 0], rots=[0, 3], k2s=[2, 3, 3, 2]), (3, 33), "f16", {}),
    ]
    for name, kw, Ms, xdt, extra in specs:
        case = MoeCase(ref, rng, **kw)
        for M in Ms:
            r = moe_run_check(case, rng, M, xdt, ids_i64=M % 2 == 1, wdt=[torch.float32, torch.bfloat16, torch.float16][M % 3], **extra)
            ok = ok and r["pass"]
            rows.append({"case": name, "M": M, **r})
    for kind in ("one", "skew", "repeat", "remote"):                     # routing patterns, EP map with remote ids
        g2l = -np.ones(24, dtype=np.int64)
        g2l[8:16] = np.arange(8)
        case = MoeCase(ref, rng, E=8, Eg=24, H=256, I=256, topk=4, act="silu", limit=0.0, codecs=[1, 1, 0], rots=[0, 0, 3], k2s=[7, 12, 8], g2l=g2l)
        for M in (8, 9, 64):
            r = moe_run_check(case, rng, M, "bf16", kind)
            ok = ok and r["pass"]
            rows.append({"case": f"route {kind}, EP map 8 of 24", "M": M, **r})
    leaves = []
    even = torch.arange(0, 128, 2, device=DEV)
    for i in range(2 * 3):                                               # down sv = 4096 on even columns: those f16 outputs overflow
        tr, su, sv = rand_leaf(rng, 128, 128, 8)
        leaves.append((tr, su, sv.index_fill(0, even, 4096.0) if i % 3 == 2 else sv))
    sat = MoeCase(ref, rng, E=2, Eg=2, H=128, I=128, topk=2, act="silu", limit=0.0, codecs=[1], rots=[0], k2s=[8], leaves=leaves)
    for M in (2, 16):
        r = moe_run_check(sat, rng, M, "f16")
        ok = ok and r["pass"] and r["saturated"] > 0
        rows.append({"case": "saturation (f16 out)", "M": M, **r})
    # Exact bitwise parity of active FP32 y slots and final out: fused direct-slot (M=2, 4*S=32 < E=64) vs routed unfused F32 (M=9, S=36 <= 4*E=256)
    fused_case = MoeCase(ref, rng, E=64, Eg=68, H=256, I=256, topk=4, act="silu", limit=7.0, codecs=[1], rots=[0], k2s=[2, 5, 8])
    xf = rand_x(rng, 9, 256, "bf16")
    ids_f_np = rng.integers(0, 64, (9, 4), dtype=np.int32)
    ids_f_np[0] = np.array([7, 7, -1, 66], dtype=np.int32)                  # duplicate + invalid + remote
    ids_f_np[1] = np.array([0, 63, 19, 19], dtype=np.int32)
    wf_np = rng.uniform(0.1, 1.0, (9, 4)).astype(np.float32)
    wf_np[1, 2] = 0.0                                                       # zero-weight inactive slot
    ids_f = torch.from_numpy(ids_f_np).to(DEV)
    wf = torch.from_numpy(wf_np).to(DEV)
    out_r9, work_r9 = fused_case.run(xf, ids_f, wf)
    chk_r9 = fused_case.check(xf, ids_f, wf, out_r9, work_r9)
    out_f2, work_f2 = fused_case.run(xf[:2].contiguous(), ids_f[:2].contiguous(), wf[:2].contiguous())
    chk_f2 = fused_case.check(xf[:2].contiguous(), ids_f[:2].contiguous(), wf[:2].contiguous(), out_f2, work_f2)
    _, y_off_r9 = moe_layout(fused_case.E, 9 * fused_case.topk, fused_case.Ia)
    _, y_off_f2 = moe_layout(fused_case.E, 2 * fused_case.topk, fused_case.Ia)
    y_r9_i32 = work_r9[y_off_r9:y_off_r9 + 9 * fused_case.topk * fused_case.H * 4].view(torch.int32).view(9 * fused_case.topk, fused_case.H).cpu().numpy()
    y_f2_i32 = work_f2[y_off_f2:y_off_f2 + 2 * fused_case.topk * fused_case.H * 4].view(torch.int32).view(2 * fused_case.topk, fused_case.H).cpu().numpy()
    gid2 = ids_f_np[:2].astype(np.int64).reshape(-1)
    loc2 = np.where((gid2 >= 0) & (gid2 < fused_case.Eg), fused_case.g2l[np.clip(gid2, 0, fused_case.Eg - 1)], -1)
    act2 = (loc2 >= 0) & (wf_np[:2].reshape(-1) != 0.0)
    y_bit_exact = bool(act2.any() and np.array_equal(y_f2_i32[act2], y_r9_i32[:2 * fused_case.topk][act2]))
    out_bit_exact = bool(torch.equal(out_f2.view(torch.int16), out_r9[:2].view(torch.int16)))
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_f2:
        torch.cuda.synchronize()
        fused_case.plan.run_into(xf[:2].contiguous(), ids_f[:2].contiguous(), wf[:2].contiguous(), out_f2, work_f2)
        torch.cuda.synchronize()
        if getattr(torch.version, "hip", None) is not None:
            time.sleep(0.005)
    f2_evts = [e.name for e in prof_f2.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    fused_launched = any("urtq_moe_down_reduce_lo_r1" in n for n in f2_evts) and not any("urtq_moe_reduce" in n for n in f2_evts)
    fused_parity_ok = (chk_f2["act"] <= 1 and chk_f2["y"] <= 1 and chk_f2["out"] <= 1 and chk_f2["pad_zero"] and chk_f2["cast_class"]
                       and chk_r9["act"] <= 1 and chk_r9["y"] <= 1 and chk_r9["out"] <= 1 and chk_r9["pad_zero"] and chk_r9["cast_class"]
                       and y_bit_exact and out_bit_exact and fused_launched)
    ok = ok and fused_parity_ok
    rows.append({"case": "fused_direct_vs_routed_bitwise", "M": 2, "M_routed": 9, "y_bit_exact": y_bit_exact,
                 "out_bit_exact": out_bit_exact, "fused_launched": fused_launched, "active_slots": int(act2.sum()),
                 "y_ratio": chk_f2["y"], "out_ratio": chk_f2["out"], "pass": bool(fused_parity_ok)})
    table = MoeCase(ref, rng, E=32, Eg=32, H=128, I=128, topk=4, act="silu", limit=0.0, codecs=[1], rots=[0], k2s=[8]).exact_table_bytes()
    table2 = MoeCase(ref, rng, E=3, Eg=5, H=128, I=128, topk=1, act="relu2_no_mul", limit=0.0, codecs=[1], rots=[0], k2s=[6]).exact_table_bytes()
    bad = {"rotation on urtq1": (lambda: pqx_ext.Urtq1MoePlan(*([[t] * 3 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 3, [8] * 3, [1] * 3,
                                                              torch.zeros(1, dtype=torch.int64, device=DEV), 128, 128, 1, "silu", 0.0),
                                  "rotation 0 for urtq1"),
           "limit with relu2": (lambda: pqx_ext.Urtq1MoePlan(*([[t] * 2 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 2, [8] * 2, [0] * 2,
                                                             torch.zeros(1, dtype=torch.int64, device=DEV), 128, 128, 1, "relu2_no_mul", 1.0), "limit must be 0"),
           "topk 33": (lambda: pqx_ext.Urtq1MoePlan(*([[t] * 3 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 3, [8] * 3, [0] * 3,
                                                    torch.zeros(1, dtype=torch.int64, device=DEV), 128, 128, 33, "silu", 0.0), "topk must be in [1, 32]"),
           "g2l repeats a local expert": (lambda: pqx_ext.Urtq1MoePlan(*([[t] * 3 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 3, [8] * 3, [0] * 3,
                                                                       torch.zeros(2, dtype=torch.int64, device=DEV), 128, 128, 1, "silu", 0.0), "appears twice in g2l"),
           "g2l out of range": (lambda: pqx_ext.Urtq1MoePlan(*([[t] * 3 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 3, [8] * 3, [0] * 3,
                                                             torch.tensor([1], dtype=torch.int64, device=DEV), 128, 128, 1, "silu", 0.0), "is not -1 or a local expert id")}
    refusals = {k: refused(fn, m) for k, (fn, m) in bad.items()}
    ok = ok and table["pass"] and table2["pass"] and all(refusals.values())
    return {"cases": rows, "table_E32_R3": table, "table_E3_R2": table2, "refusals": refusals, "pass": bool(ok)}


@test("V6l")
def v6l(ref, fixtures):
    """Every legacy rate (k2 2..14, 16): the oracle weight equals an independent decoder of the wire text and the weight that the kernels
    decode, exact in mode F32 (M = 8, as W^2 in FP32) and after RN16 in mode H16 (M = 256). A mixed layer passes the per-intermediate
    bounds in modes F32 (M = 4) and H16 (M = 12)."""
    rng = np.random.default_rng(66)
    rows, ok = {}, True
    for k2 in (int(2 * k) for k in RATES):
        case = MoeCase(ref, rng, E=2, Eg=3, H=256, I=256, topk=2, act="silu", limit=0.0, codecs=[0, 1, 0], rots=[3, 0, 2], k2s=[k2, 8, k2])
        legacy = [r for r in case.roles if not r.codec]
        square = lambda w: np.sign(w) * (f32(w) * f32(w)).astype(np.float64)
        row = {"wire_decoder_exact": all(np.array_equal(legacy_ring_decoder(r.tr.cpu().numpy(), k2), r.W()) for r in legacy),
               "device_f32_exact": all(np.array_equal(square_readout(r.tr, k2, 8), square(r.W())) for r in legacy[:2]),
               "device_rn16_exact": all(np.array_equal(square_readout(r.tr, k2, 256), square(r.W().astype(np.float16))) for r in legacy[:2])}
        dec = all(row.values())
        for M in (4, 12):
            r = moe_run_check(case, rng, M, "bf16")
            row[f"M={M}"] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}
            dec = dec and r["pass"]
        rows[f"k2={k2}"] = row
        ok = ok and dec
    return {"rates": rows, "pass": bool(ok)}


@test("V6p")
def v6p(ref, fixtures):
    """Prefill: the F32 / H16 boundary (M 8 / 9), LFM2.5-8B-A1B shapes (H 2048, I 1792, E 32, topk 4, silu) across the
    default pass boundary (M 1 .. 2048 single pass, M 2049 two passes), and 2,097,088 .. 2,097,127 rows (1,024 passes
    at kUrtqMoePassRows = 2048; above the old single-grid limit of 65,535 chunks of 32 slots)."""
    rng = np.random.default_rng(67)
    rows, ok = [], True
    lfm = MoeCase(ref, rng, E=32, Eg=32, H=2048, I=1792, topk=4, act="silu", limit=0.0, codecs=[1], rots=[0], k2s=[8, 9, 10], sdt=torch.bfloat16)
    for M in (1, 8, 9, 64, 256, 1024, 2048, 2049):
        t0 = time.time()
        r = moe_run_check(lfm, rng, M, "bf16")
        ok = ok and r["pass"]
        rows.append({"case": "LFM2.5 shape", "M": M, "s": round(time.time() - t0, 1), **r})
    tiny = MoeCase(ref, rng, E=1, Eg=1, H=16, I=16, topk=1, act="silu", limit=0.0, codecs=[1], rots=[0], k2s=[6])
    for M in (65534 * 32, 65534 * 32 + 1, 65535 * 32 + 7):              # chunks = ceil(M / 32) + 1 = 65535, 65536, 65537
        r = moe_run_check(tiny, rng, M, "f16", inactive=False)
        ok = ok and r["pass"]
        rows.append({"case": "chunk grid", "M": M, "chunks": -(-M // 32) + 1, "passes_at_2048": -(-M // PASS_ROWS), **r})
    return {"cases": rows, "pass": bool(ok)}


@test("V8m")
def v8m(ref, fixtures):
    """Graph capture and replay of mixed routes (F32 M = 4, H16 M = 40) AND fused staged k2<=8 direct-slot decode (M = 2)
    with new ids, weights and x per replay (verifying both out and active FP32 y slots)."""
    rng = np.random.default_rng(62)
    case = MoeCase(ref, rng, E=8, Eg=10, H=256, I=384, topk=4, act="silu", limit=7.0, codecs=[1, 0], rots=[0, 3], k2s=[6, 9])
    res = {}
    for M in (4, 40):
        x = rand_x(rng, M, 256, "bf16")
        ids = torch.zeros(M, 4, dtype=torch.int32, device=DEV)
        w = torch.ones(M, 4, dtype=torch.float32, device=DEV)
        out = torch.empty(M, 256, dtype=torch.bfloat16, device=DEV)
        work = torch.empty(case.plan.workspace_bytes(M), dtype=torch.uint8, device=DEV)

        def fn(x=x, ids=ids, w=w, out=out, work=work):
            case.plan.run_into(x, ids, w, out, work)
            return out

        def mutate(M=M, x=x, ids=ids, w=w):
            ids.copy_(torch.from_numpy(rng.integers(-1, 11, (M, 4)).astype(np.int32)))
            w.copy_(torch.from_numpy(rng.uniform(0, 1, (M, 4)).astype(np.float32)))
            x.copy_(rand_x(rng, M, 256, "bf16"))
        res[f"graph replay M={M}"] = graph_case(fn, mutate)
        outs = [bits16(fn().clone()) for _ in range(10)]
        res[f"ten runs M={M}"] = all(np.array_equal(o, outs[0]) for o in outs)
    # Uniform staged k2 <= 8 fused direct-slot decode graph capture + replay (4*S=32 < E=64 -> fused on both CUDA & HIP)
    fcase = MoeCase(ref, rng, E=64, Eg=68, H=256, I=256, topk=4, act="silu", limit=7.0, codecs=[1], rots=[0], k2s=[4, 6, 8])
    Mf = 2
    xf = rand_x(rng, Mf, 256, "bf16")
    idsf = torch.zeros(Mf, 4, dtype=torch.int32, device=DEV)
    wf = torch.ones(Mf, 4, dtype=torch.float32, device=DEV)
    outf = torch.empty(Mf, 256, dtype=torch.bfloat16, device=DEV)
    workf = torch.full((fcase.plan.workspace_bytes(Mf),), 0xFF, dtype=torch.uint8, device=DEV)
    _, y_off_f = moe_layout(fcase.E, Mf * fcase.topk, fcase.Ia)
    # Warmup and prove urtq_moe_down_reduce_lo_r1 actually executes for this plan/shape
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof_g:
        torch.cuda.synchronize()
        fcase.plan.run_into(xf, idsf, wf, outf, workf)
        torch.cuda.synchronize()
        if getattr(torch.version, "hip", None) is not None:
            time.sleep(0.005)
    g_evts = [e.name for e in prof_g.events() if e.device_type == torch.autograd.DeviceType.CUDA]
    res["fused M=2 kernel launched"] = any("urtq_moe_down_reduce_lo_r1" in n for n in g_evts) and not any("urtq_moe_reduce" in n for n in g_evts)
    s_cap = torch.cuda.Stream()
    s_cap.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_cap):
        fcase.plan.run_into(xf, idsf, wf, outf, workf)
    torch.cuda.current_stream().wait_stream(s_cap)
    gf = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gf):
        fcase.plan.run_into(xf, idsf, wf, outf, workf)
    fused_graph_ok = True
    for rep in range(5):
        ids_np = rng.integers(-1, 69, (Mf, 4), dtype=np.int32)
        if rep == 0:
            ids_np[0] = np.array([5, 5, -1, 67], dtype=np.int32)
        w_np = rng.uniform(0.0, 1.0, (Mf, 4)).astype(np.float32)
        if rep == 1:
            w_np[0, 1] = 0.0
        idsf.copy_(torch.from_numpy(ids_np))
        wf.copy_(torch.from_numpy(w_np))
        xf.copy_(rand_x(rng, Mf, 256, "bf16"))
        workf.fill_(0xFF)
        gf.replay()
        torch.cuda.synchronize()
        a_out = outf.detach().clone()
        a_y = workf[y_off_f:y_off_f + Mf * fcase.topk * fcase.H * 4].view(torch.int32).view(Mf * fcase.topk, fcase.H).detach().clone()
        work_e = torch.full((fcase.plan.workspace_bytes(Mf),), 0xFF, dtype=torch.uint8, device=DEV)
        out_e = torch.empty_like(outf)
        fcase.plan.run_into(xf, idsf, wf, out_e, work_e)
        torch.cuda.synchronize()
        b_y = work_e[y_off_f:y_off_f + Mf * fcase.topk * fcase.H * 4].view(torch.int32).view(Mf * fcase.topk, fcase.H)
        gid_r = ids_np.astype(np.int64).reshape(-1)
        loc_r = np.where((gid_r >= 0) & (gid_r < fcase.Eg), fcase.g2l[np.clip(gid_r, 0, fcase.Eg - 1)], -1)
        act_r = torch.from_numpy((loc_r >= 0) & (w_np.reshape(-1) != 0.0)).to(DEV)
        y_ok = True if not bool(act_r.any()) else bool(torch.equal(a_y[act_r], b_y[act_r]))
        chk_r = fcase.check(xf, idsf, wf, a_out, workf)
        fused_graph_ok = fused_graph_ok and bool(torch.equal(a_out.view(torch.uint8), out_e.view(torch.uint8))) and y_ok and (
            chk_r["act"] <= 1 and chk_r["y"] <= 1 and chk_r["out"] <= 1 and chk_r["pad_zero"] and chk_r["cast_class"])
    res["fused graph replay M=2 (out+y+oracle)"] = fused_graph_ok
    x0 = torch.empty(0, 256, dtype=torch.bfloat16, device=DEV)
    res["M=0: no launch, no allocation"] = quiet_call(lambda: case.plan.run_into(
        x0, torch.empty(0, 4, dtype=torch.int32, device=DEV), torch.empty(0, 4, device=DEV), x0, torch.empty(0, dtype=torch.uint8, device=DEV)))["quiet"]
    return {"cases": res, "pass": all(res.values())}


# CPU oracle for PQX 1.1. Keep the zero-width transitions separate so this
# implementation checks the grouping, history and traceback of the device path.
K4_NEW = {2: (1, 0, 1, 0), 3: (1, 1, 1, 0), 5: (2, 1, 1, 1), 7: (2, 2, 2, 1)}
K4_RATES = tuple(sorted((*K4_NEW, *(int(4*r) for r in RATES))))


def widths_k4(q):
    if type(q) is not int or q not in K4_RATES:
        raise ValueError("invalid k4")
    return K4_NEW[q] * 64 if q in K4_NEW else (q//4, (q+3)//4) * 128


@lru_cache(None)
def cubic_k4():
    a, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype("d")
    t = ((1024 + np.arange(1021)) * a + b).astype("<f2").astype("d")
    book = (t * (1 + t*t).astype("<f2")).astype("<f2")
    assert hashlib.sha256(book.tobytes()).hexdigest() == BOOK_SHA
    s = np.arange(65536, dtype=np.uint32)
    h = s * np.uint32(0x83DCD12D)
    base = book[sum((h >> i) & 255 for i in (0, 8, 16, 24))]
    return base, base[(((s << 5) | (s >> 11)) & 65535) ^ 0xA5C3]


MXL1_WIDTHS = {8: (2, 2, 2, 2), 10: (2, 3, 2, 3), 12: (3, 3, 3, 3),
               13: (4, 3, 3, 3), 14: (3, 4, 3, 4), 15: (4, 4, 4, 3)}
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], "f")


def mxfp4_stretches(weights, scales):
    """Independent RMS per exponent from the packed source. Include every output in the matrix."""
    packed = weights.view("u1").reshape(-1, 16)
    levels = E2M1[np.stack((packed & 7, (packed >> 4) & 7))]
    energy = np.square(levels, dtype="d").mean((0, 2))
    rms = np.sqrt(np.square(cubic_k4()[0], dtype="d").mean())
    return {int(e): np.float32(2.**(int(e)-127) * max(3.53125, 1.1 * np.sqrt(energy[scales.ravel() == e].mean()) / rms))
            for e in np.unique(scales)}


def mxfp4_book(e, stretch):
    """Visit even significands first so argmin breaks exact ties to even."""
    signed = cubic_k4()[0].astype("f") * stretch
    grid = E2M1[[0, 2, 4, 6, 1, 3, 5, 7]] * (2.**(int(e)-127))
    v = grid[np.abs(np.abs(signed[:, None]) - grid).argmin(1)]
    return np.where(v == 0, 0, np.copysign(v, signed))


def mxfp4_decode(words, q, scales, stretches):
    """Read each ring window from two U32 words. Return [N,K] for a complete MXL1 matrix."""
    kt, nt, _ = words.shape
    ends = np.cumsum(MXL1_WIDTHS[q] * 64)[slot_map()]
    pos, bit = np.divmod(ends, 32)
    books = np.zeros((max(stretches) - min(stretches) + 1, 65536), "f")
    for e, s in stretches.items():
        books[e-min(stretches)] = mxfp4_book(e, s)
    out = np.empty((nt*16, kt*16), "f")
    for i, row in enumerate(words):
        pair = (row[:, pos-1].astype("u8") << 32) | row[:, pos % (2*q)]
        raw = (pair >> (32-bit).astype("u8")).astype("u2")
        exp = scales[:, i//2].reshape(nt, 1, 16) - min(stretches)
        out[:, 16*i:16*i+16] = books[exp, raw].transpose(0, 2, 1).reshape(-1, 16)
    return out


def unpack_k4(words, q):
    widths = widths_k4(q)
    if words.shape[-1] != 2*q or words.dtype != np.dtype("<u4"):
        raise ValueError("invalid tile")
    bits = np.unpackbits(words.astype(">u4").view("u1"), axis=-1)
    ends = np.cumsum(widths)
    windows = bits[..., (ends[:, None] + np.arange(-16, 0)) % (64*q)]
    raw = np.packbits(windows, axis=-1).view(">u2")[..., 0].astype("<u2")
    base, phase = cubic_k4()
    z = np.where(np.array(widths) == 0, phase[raw], base[raw])
    i, j = np.indices((16, 16))
    slot = 32*(j%8) + 8*((i%8)//2) + 4*(j//8) + 2*(i//8) + i%2
    return raw, z[..., slot]


def pack_k4(raw, q):
    widths = widths_k4(q)
    bits = []
    for i, width in enumerate(widths):
        s = int(raw[i])
        if s >> width != int(raw[i-1]) & ((1 << (16-width))-1):
            raise ValueError("invalid overlap")
        bits.extend((s >> j) & 1 for j in reversed(range(width)))
    return np.packbits(bits).view(">u4").astype("<u4")


def search_k4(x, gain, q, affine=False):
    widths = widths_k4(q)
    x, gain = np.asarray(x, "f"), np.asarray(gain, "e")
    if x.shape != (256,) or gain.shape != x.shape or not np.isfinite([x, gain]).all() or (gain < 0).any():
        raise ValueError("invalid input or gain")
    target = (x if affine else x*gain).astype("e").astype("d")
    raw, phase = (z.astype("d") for z in cubic_k4())
    states = np.arange(65536)
    history = [None]*256
    trace = np.empty(256, dtype="<u2")
    boundary = None
    for roll in (128, 0):
        cost = np.zeros(1 << (16-widths[0]))
        if boundary is not None:
            cost.fill(np.inf)
            cost[boundary] = 0
        for i in range(256):
            p = (roll+i) % 256
            a, b = widths[p], widths[(p+1) % 256]
            prev = cost[states >> a]
            with np.errstate(over="ignore"):
                d = ((raw if a else phase)*gain[p] - target[p]).astype("e").astype("d")
                loss = (prev + d*d).astype("<f2")
            if np.any(np.isfinite(prev) & ~np.isfinite(loss)):
                raise OverflowError("reachable FP16 cost overflow")
            keys = loss.view("<u2").reshape(1 << b, -1)
            if i >= roll:
                history[p] = keys.argmin(axis=0).astype("u1")
            cost = keys.min(axis=0).view("<f2").astype("d")
        if roll:
            def rank(e):
                rev = lambda v: int(f"{v & 31:05b}"[::-1], 2)
                return (rev(e >> 5) << 10) | (rev(e) << 5) | (e >> 10)
            end = min(map(int, np.flatnonzero(cost == cost.min())), key=rank)
        else:
            end = boundary
        if not np.isfinite(cost[end]):
            raise ValueError("unreachable boundary")
        for p in reversed(range(256-roll)):
            s = end | (int(history[p][end]) << (16-widths[(p+1) % 256]))
            trace[p] = s
            end = s >> widths[p]
        if not roll and end != boundary:
            raise ValueError("open ring")
        boundary = end
    return trace


def vector_k4(q, device=False):
    words = ((np.arange(1, 8*q+1, dtype="<u4") * np.uint32(0x9E3779B9)) ^ np.uint32(0x243F6A88)).reshape(2, 2, 2*q)
    _, tiles = unpack_k4(words, q)
    matrix = tiles.transpose(0, 2, 1, 3).reshape(32, 32)
    i = np.arange(32)
    su, sv = ((1-2*(i%2))*(i+1)/32).astype("<f2"), ((48-i)/32).astype("<f2")
    scaled = ((matrix.astype("<f4") * su[:, None]) * sv).T.copy()
    x = (((np.arange(256)*137+29) % 1021-510)/512).astype("<f4")
    trace = search_k4(x, np.ones_like(x), q)
    packed = pack_k4(trace, q)
    recovered, decoded = unpack_k4(packed, q)
    assert np.array_equal(trace, recovered)
    if device:
        from pqx_ext import encode as enc
        xt = torch.from_numpy(x[None]).to(DEV)
        gt = torch.ones_like(xt, dtype=torch.float16)
        co = torch.empty_like(xt, dtype=torch.int16)
        vo = torch.empty_like(xt)
        work = torch.empty(enc.urtq_trellis_search_workspace_bytes_k4(1, k4=q), dtype=torch.uint8, device=DEV)
        enc.urtq_trellis_search_k4(xt, gt, co, vo, work, k4=q)
        wire = torch.empty((1, 4*q), dtype=torch.int16, device=DEV)
        enc.urtq_pack_k4(co, wire, k4=q)
        assert co.cpu().numpy().tobytes() == trace.tobytes() and wire.cpu().numpy().tobytes() == packed.tobytes()
        base, phase = cubic_k4()
        assert np.array_equal(vo[0].cpu().numpy(), np.where(np.array(widths_k4(q)), base[trace], phase[trace]))
        one = torch.ones(32, device=DEV, dtype=torch.float16)
        plan = pqx_ext.Urtq1LinearPlanV2([torch.from_numpy(words.view("<i2")).to(DEV)], [one], [one], k4=[q])
        out = torch.empty((3, 32, 16), dtype=one.dtype, device=DEV)
        plan.decode_tiles_into(torch.tensor([0, 1, -1], dtype=torch.int32, device=DEV), out)
        assert np.array_equal(out.cpu().numpy(), np.stack([matrix[:, :16], matrix[:, 16:], np.zeros((32, 16))]))
    arrays = dict(raw=words[0, 0], tile_f16=tiles[0, 0], multi_raw=words, su=su, sv=sv,
                  multi_nk_f32=scaled, target_f32=x, trace_u16=trace, encoded=packed, roundtrip_f16=decoded)
    hashes = {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}
    return dict(hashes, encoded_hex=packed.tobytes().hex())


@test("V9q")
def v9q(ref, fixtures):
    golden = json.loads(Path(__file__).with_name("urtq_k4_vectors.json").read_text())
    vectors = {str(q): vector_k4(q, device=True) for q in K4_RATES}
    from pqx_ext import encode as enc
    for q in K4_NEW:
        work = torch.empty(enc.urtq_trellis_search_workspace_bytes_k4(2, k4=q), dtype=torch.uint8, device=DEV)
        for value, gain, bits in [(float("nan"), 1, 1), (0, -1, 1), (500, 1, 2)]:
            x = torch.zeros((2, 256), device=DEV, dtype=torch.float32)
            g = torch.ones_like(x, dtype=torch.float16)
            x[0], g[0] = value, gain
            status = torch.zeros(1, dtype=torch.int32, device=DEV)
            out = torch.empty_like(x)
            enc.urtq_trellis_search_k4(x, g, torch.empty_like(g, dtype=torch.int16), out, work, k4=q, status=status)
            assert status.item() == bits and out[0].isnan().all() and out[1].isfinite().all()
        # One spike on each slot of a group, on both sides of the FP16 limit; more tiles than resident blocks, so a block runs many.
        x = np.random.default_rng(q).normal(size=(12, 256)).astype("f")
        x[range(12), range(40, 52)] = [240, 253, 255, 257] * 3
        x[4:8] = np.roll(x[4:8], 128, axis=1)
        want = []
        for tile in x:
            try:
                want.append(search_k4(tile, np.ones(256), q))
            except OverflowError:
                want.append(None)
        xt = torch.from_numpy(np.tile(x, (50, 1))).to(DEV)
        out, code, status = torch.empty_like(xt), torch.empty_like(xt, dtype=torch.int16), torch.zeros(1, dtype=torch.int32, device=DEV)
        work = torch.empty(enc.urtq_trellis_search_workspace_bytes_k4(len(xt), k4=q), dtype=torch.uint8, device=DEV)
        enc.urtq_trellis_search_k4(xt, torch.ones_like(xt, dtype=torch.float16), code, out, work, k4=q, status=status)
        bad, code = out.isnan().cpu().numpy(), code.cpu().numpy().view("<u2")
        assert status.item() == 2 and any(w is not None for w in want)
        assert all(bad[i].all() if want[i % 12] is None else not bad[i].any() and np.array_equal(code[i], want[i % 12]) for i in range(600))
    return {"vectors": vectors, "pass": all(vectors[k] == v for k, v in golden.items())}


# ---------------------------------------------------------------- V9: the canonical encoder (pqx_ext.encode)
def encode(x: np.ndarray, gain: np.ndarray, k2: int, prev=None, cut=0, affine=False, chunk=256, status=False):
    """Codes [T, 256] (uint16) and values of the device search in chunks of `chunk` tiles; with status=True also the OR
    of the status words (a fresh one per chunk), else every chunk runs with status=None and raises on a violation."""
    from pqx_ext import encode as E
    T = x.shape[0]
    codes = np.empty((T, 256), dtype=np.uint16)
    vals = np.empty((T, 256), dtype=np.float32)
    work = torch.empty(E.urtq_trellis_search_workspace_bytes(min(T, chunk), k2), dtype=torch.uint8, device=DEV)
    bits = 0
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        xt = torch.from_numpy(np.ascontiguousarray(x[a:b], dtype=np.float32)).to(DEV)
        gt = torch.from_numpy(np.ascontiguousarray(gain[a:b]).astype(np.float16)).to(DEV)
        co = torch.empty(b - a, 256, dtype=torch.int16, device=DEV)
        vo = torch.empty(b - a, 256, dtype=torch.float32, device=DEV)
        pv = torch.from_numpy(prev[a:b].view(np.int16).copy()).to(DEV) if prev is not None else None
        st = torch.zeros(1, dtype=torch.int32, device=DEV) if status else None
        E.urtq_trellis_search(xt, gt, k2, co, vo, work[:E.urtq_trellis_search_workspace_bytes(b - a, k2)], prev=pv, cut=cut,
                              affine=affine, status=st)
        codes[a:b] = co.cpu().numpy().view(np.uint16)
        vals[a:b] = vo.cpu().numpy()
        bits |= int(st.item()) if status else 0
    return (codes, vals, bits) if status else (codes, vals)


def pack(codes: np.ndarray, k2: int, status=False):
    from pqx_ext import encode as E
    out = torch.empty(codes.shape[0], 8 * k2, dtype=torch.int16, device=DEV)
    st = torch.zeros(1, dtype=torch.int32, device=DEV) if status else None
    E.urtq_pack(torch.from_numpy(codes.view(np.int16).copy()).to(DEV), k2, out, status=st)
    return (out.cpu().numpy(), int(st.item())) if status else out.cpu().numpy()


def v9_inputs(T, k2, seed):
    """Seeded integer draws only (bit-stable across NumPy builds): targets on a 1/512 grid, gains on a 1/1024 grid."""
    rng = np.random.default_rng([seed, k2])
    x = (rng.integers(-2048, 2048, (T, 256)) / 512).astype(np.float32)
    gain = (rng.integers(256, 2048, (T, 256)) / 1024).astype(np.float16)
    return x, gain


def unpack_rings(ref, packed: np.ndarray, k2: int) -> np.ndarray:
    """The reference unpack of packed rings [T, 8 k2] (one tile each) -> windows [T, 256]."""
    return ref.unpack(np.ascontiguousarray(packed[:, None, :]), k2 / 2)[:, 0]


def ring_ok(codes: np.ndarray, k2: int) -> bool:
    """Every overlap of every ring, the 255 -> 0 seam included (the reference packer's check)."""
    end = np.arange(1, 257) * k2 // 2
    width = np.diff(end, prepend=0)
    w = codes.astype(np.uint32)
    return bool(np.array_equal(w >> width, np.roll(w, 1, axis=-1) & ((1 << (16 - width)) - 1)))


@test("V9")
def v9(ref, fixtures):
    from pqx_ext import encode as E
    res, ok = {}, True
    book = bits16(E.urtq_codeword_table(0))
    want = urtq_codebook()
    res["book"] = bool(np.array_equal(book, want.view(np.uint16))) and hashlib.sha256(book.tobytes()).hexdigest() == BOOK_SHA
    allbook = ref.values(np.arange(65536))
    fx = Path(fixtures).parent / "fixtures-cqNFchRh"
    rows = {}
    for k in RATES:                                                    # (c) WS0 FP16-metric fixtures, every rate
        k2 = int(2 * k)
        e = np.load(fx / f"K{k}".replace(".", "p") / "expected.npz")
        codes, vals, st = encode(e["target"], e["gain"], k2, status=True)
        fixt = bool(np.array_equal(codes, e["half_windows"][0]))
        vals_ok = bool(np.array_equal(vals, allbook[codes].astype(np.float32)))
        packed, pst = pack(codes, k2, status=True)                     # (e) the packer, and the round trip
        pack_ok = bool(np.array_equal(packed, e["half_wire"][0])) and pst == 0
        trip = bool(np.array_equal(unpack_rings(ref, packed, k2), codes))
        rng = np.random.default_rng(900 + k2)                          # (c) the reference search on two more rings
        xr = (rng.integers(-2048, 2048, (2, 256)) / 512).astype(np.float32)
        gr = (rng.integers(256, 2048, (2, 256)) / 1024).astype(np.float32)
        rc, _ = encode(xr, gr, k2)
        cpu = np.stack([ref.encode_ring(xr[i], k, gr[i], half_metric=True) for i in range(2)])
        rand_ok = bool(np.array_equal(rc, cpu))
        rows[f"k2={k2}"] = {"fixture": fixt, "values": vals_ok, "status": st, "pack_vs_wire": pack_ok, "round_trip": trip,
                            "cpu_reference": rand_ok}
        ok = ok and fixt and vals_ok and st == 0 and pack_ok and trip and rand_ok
    res["rates"] = rows
    tb = {}                                                            # (d) tail-biting refinement
    for k2, cut in ((2, 32), (2, 256), (3, 32), (3, 128), (4, 32), (9, 64), (13, 128), (16, 256)):
        x, gain = v9_inputs(64, k2, 77)
        c0, _ = encode(x, gain, k2)
        gz = gain.copy()
        gz[:, ::13] = 0
        c1, v1, st = encode(-x, gz, k2, prev=c0, cut=cut, affine=True, status=True)
        A = k2 // 2
        ends = ((c1[:, cut - 1::cut] ^ c0[:, cut - 1::cut]) & ((1 << (16 - A)) - 1)) == 0
        tb[f"k2={k2} cut={cut}"] = bool(ends.all()) and ring_ok(c1, k2) and st == 0 and bool(np.array_equal(v1, allbook[c1].astype(np.float32)))
    res["tail_biting"] = tb
    one = lambda: (torch.zeros(1, 256, device=DEV), torch.ones(1, 256, dtype=torch.float16, device=DEV), torch.empty(1, 256, dtype=torch.int16, device=DEV),
                   torch.empty(1, 256, device=DEV))
    E2 = {"k2 15": (lambda: encode(*v9_inputs(1, 4, 1), 15), "k2 must be in 2..14 or 16"),
          "cut 48": (lambda: encode(*v9_inputs(1, 8, 1), 8, prev=np.zeros((1, 256), np.uint16), cut=48), "cut must be 0, 32, 64, 128 or 256"),
          "cut without prev": (lambda: E.urtq_trellis_search(*one()[:2], 8, *one()[2:], torch.empty(1 << 20, dtype=torch.uint8, device=DEV), cut=32),
                               "prev is required with cut > 0"),
          **{f"k2={k} work too small": (lambda k=k: E.urtq_trellis_search(*one()[:2], k, *one()[2:], torch.empty(
              E.urtq_trellis_search_workspace_bytes(1, k) - 256, dtype=torch.uint8, device=DEV)), "the search needs") for k in (2, 3, 8)},
          "codeword table: device 99": (lambda: E.urtq_codeword_table(99), "is not one of the"),
          "codeword table: device -1": (lambda: E.urtq_codeword_table(-1), "is not one of the")}
    res["refusals"] = {k: refused(fn, m) for k, (fn, m) in E2.items()}
    ok = ok and res["book"] and all(tb.values()) and all(res["refusals"].values())
    return {**res, "pass": bool(ok)}


@test("V9s")
def v9s(ref, fixtures):
    """ABI Amendment B and the encoder spans (R1 P0-2, P0-3): status bits, NaN values of failed tiles only, both status
    modes (no host synchronization with a status tensor, a raise without), the 0x2 decision of the reference encoder,
    finite ties at every cut, the pack round trip and 0x8, and every written span against every other buffer."""
    from pqx_ext import encode as E
    allbook = ref.values(np.arange(65536))
    res = {}

    def failed_tiles(v):
        return [bool(np.isnan(r).all()) for r in v]

    # R1's example: k2 4, cut 32, prev 0xffff (a valid all-ones ring), x 512, gain 1: every score overflows
    ones = np.full((1, 256), 0xFFFF, np.uint16)
    c, v, st = encode(np.full((1, 256), 512.0, np.float32), np.ones((1, 256), np.float16), 4, prev=ones, cut=32, status=True)
    res["R1 example: 0x2, NaN values"] = bool(st & 2) and failed_tiles(v) == [True]
    res["R1 example: status=None raises"] = refused(lambda: encode(np.full((1, 256), 512.0, np.float32), np.ones((1, 256), np.float16), 4,
                                                                   prev=ones, cut=32), "encoder integrity status")
    # 0x2 = the reference decision: one slot near the FP16 limit (255: 155 of 65,536 candidates overflow, off the path)
    agree = {}
    for k2 in (2, 3, 4, 9, 16):
        for v0 in (250.0, 254.0, 255.0, 256.0, 300.0):
            x = np.zeros((1, 256), np.float32)
            x[0, 100] = v0
            try:
                cpu = ref.encode_ring(x[0], k2 / 2, 1.0, half_metric=True)
                rejected = False
            except (FloatingPointError, ValueError, AssertionError):
                rejected = True
            c, v, st = encode(x, np.ones((1, 256), np.float16), k2, status=True)
            same = (bool(st & 2) == rejected) and (rejected or (st == 0 and np.array_equal(c[0], cpu)
                                                                 and np.array_equal(v[0], allbook[c[0]].astype(np.float32))))
            agree[f"k2={k2} x={v0:g} ref {'rejects' if rejected else 'accepts'}"] = bool(same) and (not rejected or failed_tiles(v) == [True])
    res["0x2 equals the reference decision"] = agree
    # nonfinite x / gain (0x1), a finite x * gain beyond FP16 (0x2): only the failed tile turns NaN
    for name, (xv, gv, bit) in {"x NaN": (np.nan, 1.0, 1), "x inf": (np.inf, 1.0, 1), "gain inf": (1.0, np.inf, 1),
                                "x * gain beyond FP16": (1e5, 1.0, 2)}.items():
        x, gain = v9_inputs(3, 8, 5)
        x[1, 7], gain[1, 7] = xv, gv
        c, v, st = encode(x, gain, 8, status=True)
        res[f"{name}: 0x{bit}, tile 1 NaN only"] = bool(st & bit) and failed_tiles(v) == [False, True, False] and \
            bool(np.array_equal(v[0], allbook[c[0]].astype(np.float32)))
    # an inconsistent prev ring (0x4); a consistent prev of other codes does not fail
    for k2 in (2, 3, 6):
        x, gain = v9_inputs(2, k2, 9)
        prev = np.random.default_rng(3).integers(0, 65536, (2, 256)).astype(np.uint16)
        c, v, st = encode(x, gain, k2, prev=prev, cut=64, status=True)
        res[f"k2={k2} random prev: 0x4"] = bool(st & 4) and failed_tiles(v) == [True, True]
        c0, _ = encode(x, gain, k2)
        c, v, st = encode(-x, gain, k2, prev=c0, cut=64, status=True)
        res[f"k2={k2} valid prev: status 0"] = st == 0 and ring_ok(c, k2)
    # finite ties: gain 0 (every score equal) and x 0 (equal codewords tie); the reference at cut 0, a valid ring at all cuts
    ties = {}
    for k2 in (2, 3, 4, 7, 12, 16):
        for name, (x, gain) in {"gain 0": (v9_inputs(2, k2, 11)[0], np.zeros((2, 256), np.float16)),
                                "x 0": (np.zeros((2, 256), np.float32), v9_inputs(2, k2, 12)[1])}.items():
            c, v, st = encode(x, gain, k2, status=True)
            cpu = np.stack([ref.encode_ring(x[i], k2 / 2, gain[i].astype(np.float32), half_metric=True) for i in range(2)])
            okc = st == 0 and np.array_equal(c, cpu)
            for cut in (32, 64, 128, 256):
                cc, vv, st2 = encode(x, gain, k2, prev=c, cut=cut, status=True)
                packed, pst = pack(cc, k2, status=True)
                okc = okc and st2 == 0 and ring_ok(cc, k2) and pst == 0 and np.array_equal(unpack_rings(ref, packed, k2), cc) \
                    and np.array_equal(vv, allbook[cc].astype(np.float32))
            ties[f"k2={k2} {name}"] = bool(okc)
    res["ties: reference at cut 0, valid rings at cuts 32..256"] = ties
    # the packer: inconsistent windows (0x8), and the raise without status
    for k2 in (2, 3, 10):
        bad = encode(*v9_inputs(2, k2, 13), k2)[0].copy()
        bad[1, 0] ^= 0x8000                                            # slot 0 disagrees with slot 255 (the seam)
        _, pst = pack(bad, k2, status=True)
        res[f"k2={k2} pack: broken seam 0x8"] = pst == 8
    res["pack: status=None raises"] = refused(lambda: pack(bad, 10), "encoder integrity status")
    # status modes: no synchronization with a status tensor, one (and the raise path) without
    x, gain = v9_inputs(2, 8, 21)
    xt, gt = torch.from_numpy(x).to(DEV), torch.from_numpy(gain).to(DEV)
    co, vo = torch.empty(2, 256, dtype=torch.int16, device=DEV), torch.empty(2, 256, device=DEV)
    work = torch.empty(E.urtq_trellis_search_workspace_bytes(2, 8), dtype=torch.uint8, device=DEV)
    st = torch.zeros(1, dtype=torch.int32, device=DEV)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        E.urtq_trellis_search(xt, gt, 8, co, vo, work, status=st)
        E.urtq_pack(co, 8, torch.empty(2, 64, dtype=torch.int16, device=DEV), status=st)
        no_sync = True
    except RuntimeError:
        no_sync = False
    sync_none = refused(lambda: E.urtq_trellis_search(xt, gt, 8, co, vo, work), "synchroniz")
    torch.cuda.set_sync_debug_mode("default")
    res["status given: no host synchronization"] = no_sync and int(st.item()) == 0
    res["status=None: synchronizes"] = sync_none
    # T = 0: no launch and no allocation, with and without status
    z = lambda *s, dt=torch.float32: torch.empty(*s, dtype=dt, device=DEV)
    res["T=0 search: no launch, no allocation"] = quiet_call(lambda: E.urtq_trellis_search(z(0, 256), z(0, 256, dt=torch.float16), 8,
                                                                                          z(0, 256, dt=torch.int16), z(0, 256), z(0, dt=torch.uint8)))["quiet"]
    res["T=0 pack: no launch, no allocation"] = quiet_call(lambda: E.urtq_pack(z(0, 256, dt=torch.int16), 8, z(0, 64, dt=torch.int16)))["quiet"]
    # spans (P0-2): one pool; every written span (codes, values, the active workspace, status) against every buffer
    T, k2 = 2, 8
    wb = E.urtq_trellis_search_workspace_bytes(T, k2)
    pool = torch.zeros(wb + (1 << 16) + 4096, dtype=torch.uint8, device=DEV)
    sl = lambda off, n, dt: pool[off:off + n * torch.empty(0, dtype=dt).element_size()].view(dt)
    xs, gs = sl(wb + 8192, T * 256, torch.float32).view(T, 256), sl(wb + 12288, T * 256, torch.float16).view(T, 256)
    xs.copy_(xt)
    gs.copy_(gt)
    cs, vs = sl(wb + 16384, T * 256, torch.int16).view(T, 256), sl(wb + 20480, T * 256, torch.float32).view(T, 256)
    ss, ps = sl(wb + 24576, 1, torch.int32), sl(wb + 28672, T * 256, torch.int16).view(T, 256)
    ws = pool[:wb]
    srch = lambda x=xs, g=gs, c=cs, v=vs, w=ws, prev=None, cut=0, s=ss: E.urtq_trellis_search(x, g, k2, c, v, w, prev=prev, cut=cut, status=s)
    in_work = lambda off, n, dt, shape: sl(off, n, dt).view(*shape)
    cases = {
        "work at offset 1": (lambda: srch(w=pool[1:1 + wb]), "work must be 256 B aligned"),
        "work at offset 16": (lambda: srch(w=pool[16:16 + wb]), "work must be 256 B aligned"),
        "x inside the active workspace": (lambda: srch(x=in_work(4096, T * 256, torch.float32, (T, 256))), "a written buffer overlaps an input"),
        "a later tile's x inside the workspace": (lambda: srch(x=in_work(wb - 1024, T * 256, torch.float32, (T, 256))),
                                                  "a written buffer overlaps an input"),
        "gain inside the workspace": (lambda: srch(g=in_work(1 << 20, T * 256, torch.float16, (T, 256))), "a written buffer overlaps an input"),
        "prev inside the workspace (aligned I16 [T, 256])": (lambda: srch(prev=in_work(0, T * 256, torch.int16, (T, 256)), cut=32),
                                                             "a written buffer overlaps an input"),
        "codes partly inside the workspace": (lambda: srch(c=in_work(wb - 512, T * 256, torch.int16, (T, 256))), "written buffers overlap"),
        "status inside values": (lambda: srch(s=vs.view(-1)[:1].view(torch.int32)), "written buffers overlap"),
        "status inside x": (lambda: srch(s=xs.view(-1)[:1].view(torch.int32)), "a written buffer overlaps an input"),
        "status dtype I64": (lambda: srch(s=sl(wb + 24576, 1, torch.int64)), "status must be a 1-dim"),
        "pack: out over windows": (lambda: E.urtq_pack(cs, k2, cs[:, :64]), "must be a contiguous plain tensor"),
        "pack: out aliases windows": (lambda: E.urtq_pack(cs, k2, cs.view(-1)[:T * 64].view(T, 64)), "a written buffer overlaps an input"),
        "pack: status inside windows": (lambda: E.urtq_pack(cs, k2, ps[:, :64].contiguous(), status=cs.view(-1)[:2].view(torch.int32)),
                                    "a written buffer overlaps an input"),
    }
    res["span refusals"] = {k: refused(fn, m) for k, (fn, m) in cases.items()}
    srch()
    c_ref, v_ref, _ = encode(x, gain, k2, status=True)
    torch.cuda.synchronize()
    res["disjoint slices of one allocation"] = bool(np.array_equal(cs.cpu().numpy().view(np.uint16), c_ref)
                                                    and np.array_equal(vs.cpu().numpy(), v_ref) and int(ss.item()) == 0)
    flat = lambda d: all(flat(v) if isinstance(v, dict) else bool(v) for v in d.values())
    return {**{k: v for k, v in res.items()}, "pass": flat(res)}


@test("V9l")
def v9l(ref, fixtures):
    """The serving import never loads the encoder: a fresh process imports pqx_ext, then pqx_ext.encode, without
    _urtq_encode; the first attribute access loads it (R1 P1-6)."""
    import subprocess
    code = ("import sys, pqx_ext\na = 'pqx_ext._urtq_encode' in sys.modules\nfrom pqx_ext import encode\n"
            "b = 'pqx_ext._urtq_encode' in sys.modules\nencode.urtq_pack\nc = 'pqx_ext._urtq_encode' in sys.modules\nprint(a, b, c)")
    cp = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True)
    return {"stdout": cp.stdout.strip(), "rc": cp.returncode, "stderr": cp.stderr[-500:], "pass": cp.returncode == 0 and cp.stdout.split() == ["False", "False", "True"]}


@test("V9x")
def v9x(ref, fixtures, out_dir=None):
    """(a) the cross-silicon dataset: 4096 seeded rings per rate and a cut-64 refinement of 512, every search with status
    0 and a valid ring; tests/urtq_v9_compare.py compares the files of the two targets."""
    arrays, digests, ok = {}, {}, True
    for k in RATES:
        k2 = int(2 * k)
        x, gain = v9_inputs(4096, k2, 20261220)
        digests[f"k2={k2}"] = hashlib.sha256(x.tobytes() + gain.tobytes()).hexdigest()
        c, _, st = encode(x, gain, k2, status=True)
        c64, _, st64 = encode(-x[:512], gain[:512], k2, prev=c[:512], cut=64, affine=True, status=True)
        ok = ok and st == 0 and st64 == 0 and ring_ok(c, k2) and ring_ok(c64, k2) and c.shape == (4096, 256) and c64.shape == (512, 256)
        arrays[f"k2_{k2}"] = c
        arrays[f"k2_{k2}_cut64"] = c64
    target = pqx_ext.urtq1_target(0) or "unknown"
    path = Path(V9X_DIR or ".") / f"v9_codes_{target}.npz"
    np.savez_compressed(path, **arrays)
    return {"file": str(path), "target": target, "inputs_sha256": digests,
            "codes_sha256": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()}, "pass": bool(ok and len(arrays) == 2 * len(RATES))}


@test("V9b")
def v9b(ref, fixtures):
    """(b) k2 4..8 against the research CUDA kernel pass.cuh (fixtures/../pass.cuh): required on CUDA, not on ROCm."""
    import ctypes
    import subprocess
    src = Path(fixtures).parent / "pass.cuh"
    if torch.version.hip:
        return {"skipped": "CUDA only", "pass": True}
    if not src.is_file():
        return {"error": f"CUDA qualification needs {src}", "pass": False}
    target = pqx_ext.urtq1_target(0)
    if not target.startswith("sm_"):
        return {"error": f"CUDA qualification needs a supported CUDA target, got {target!r}", "pass": False}
    so = Path(V9X_DIR or ".") / "pass_search.so"
    subprocess.run(["nvcc", "-x", "cu", f"-arch={target}", "--cudart=shared", str(src), "-O3", "-std=c++17", "-Xcompiler=-fPIC",
                    "--shared", "-o", str(so)], check=True, capture_output=True)
    fn = ctypes.CDLL(str(so)).search
    fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p] * 7 + [ctypes.c_int]
    book = torch.from_numpy(ref.values(np.arange(65536)).copy()).to(DEV)
    rows, ok = {}, True
    for k2 in (4, 5, 6, 7, 8):
        x, gain = v9_inputs(96, k2, 4242)
        xt = torch.from_numpy(x).to(DEV) * torch.from_numpy(gain).to(DEV).float()
        w = torch.from_numpy(gain).to(DEV)
        y = torch.empty_like(xt)
        idx = torch.empty(96, 256, dtype=torch.int16, device=DEV)
        hist = torch.empty((96, 256, 65536 >> (k2 // 2)), dtype=torch.uint8, device=DEV)
        rc = fn(k2, 96, xt.data_ptr(), y.data_ptr(), idx.data_ptr(), w.data_ptr(), hist.data_ptr(), book.data_ptr(),
                torch.cuda.current_stream().cuda_stream, 0)
        torch.cuda.synchronize()
        mine, vals = encode(x, gain, k2)
        n = int((idx.cpu().numpy().view(np.uint16) != mine).sum())
        rows[f"k2={k2}"] = {"rc": rc, "tiles": 96, "mismatch": n, "values_mismatch": int((y.cpu().numpy() != vals).sum())}
        ok = ok and rc == 0 and n == 0 and rows[f"k2={k2}"]["values_mismatch"] == 0
    return {"rates": rows, "pass": bool(ok)}


V9X_DIR = None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    ap.add_argument("--v9x-dir", default=None)
    a = ap.parse_args()
    global V9X_DIR
    V9X_DIR = a.v9x_dir
    ref = type("Ref", (), runpy.run_path(a.reference))
    only = [t for t in a.only.split(",") if t] or list(TESTS)
    result = {"device": torch.cuda.get_device_name(0), "target": pqx_ext.urtq1_target(0), "torch": torch.__version__,
              "reference_sha256": hashlib.sha256(Path(a.reference).read_bytes()).hexdigest(), "tests": {}}
    for name in only:
        t0 = time.time()
        try:
            r = TESTS[name](ref, a.fixtures)
        except Exception:
            r = {"pass": False, "error": traceback.format_exc()[-3000:]}
        r["seconds"] = round(time.time() - t0, 2)
        result["tests"][name] = r
        print(("PASS " if r["pass"] else "FAIL ") + name, json.dumps({k: v for k, v in r.items() if k != "error"})[:600], flush=True)
        if not r["pass"] and "error" in r:
            print(r["error"], flush=True)
    result["all_pass"] = all(r["pass"] for r in result["tests"].values())
    Path(a.out).write_text(json.dumps(result, indent=1))
    print("URTQ_ORACLE_PASS" if result["all_pass"] else "URTQ_ORACLE_FAIL")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
