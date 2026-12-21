"""ATGQ oracle suite of pqx_ext (V1-V9, V11 of the WS3 kernel spec), on one GPU (sm_121a or gfx1201).
Usage: python -I tests/atgq_oracle.py --reference ATGQ_REFERENCE_PY --fixtures FIXTURE_DIR --out RESULT.json [--only V1,V2]
The reference is the NumPy encoder-contract module (unpack, values, pack, decode, encode_ring); the fixture directory holds
one K<rate>/ directory per rate (model.safetensors, expected.npz). Exit 0 when every selected test passes."""
import argparse
import hashlib
import json
import runpy
import struct
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch

import pqx_ext

RATES = (2, 2.5, 3, 3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8)
BOOK_SHA = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
DEV = torch.device("cuda", 0)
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
    win = ref.unpack(np.ascontiguousarray(trellis), k2 / 2)            # [Kt, Nt, 256]
    c = ref.values(win)                                               # [Kt, Nt, 256] f2
    kt, nt = trellis.shape[:2]
    t = c[:, :, slot_map()]                                           # [Kt, Nt, 16, 16]
    return np.ascontiguousarray(t.transpose(1, 0, 2, 3).reshape(nt, 16 * kt, 16))


def plan_of(trellis, su, sv, k2):
    return pqx_ext.Atgq1LinearPlan([trellis], [su], [sv], [k2])


def rand_leaf(rng, K, N, k2, sdt=torch.float16):
    tr = torch.from_numpy(rng.integers(-32768, 32768, (K // 16, N // 16, 8 * k2), dtype=np.int16)).to(DEV)
    su = torch.from_numpy(rng.uniform(0.5, 2.0, K).astype(np.float32)).to(DEV, sdt)
    sv = torch.from_numpy(rng.uniform(0.5, 2.0, N).astype(np.float32)).to(DEV, sdt)
    return tr, su, sv


def refused(fn, *a) -> bool:
    try:
        fn(*a)
    except (RuntimeError, ValueError, TypeError):
        return True
    return False


# ---------------------------------------------------------------- V1: the codeword, every state
@test("V1")
def v1(ref, fixtures):
    out = torch.empty(65536, dtype=torch.float16, device=DEV)
    pqx_ext._atgq._codeword_into(out)
    torch.cuda.synchronize()
    dev = bits16(out)
    want = ref.values(np.arange(65536)).view(np.uint16)
    # the 1,021-entry book by z: t = RN16((1024 + z) * g + b), C = RN16(t * RN16(1 + t * t)), exact FP64 intermediates
    g, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype(np.float64)
    t = ((1024 + np.arange(1021, dtype=np.float64)) * g + b).astype("<f2").astype(np.float64)
    book = (t * (1 + t * t).astype("<f2")).astype("<f2")
    sha = hashlib.sha256(book.tobytes()).hexdigest()
    h = (np.arange(65536, dtype=np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    z = sum((h >> s) & 255 for s in (0, 8, 16, 24)).astype(np.int64)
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
        marker_ok = st["proj.atgq1"].tobytes() == b"ATG1"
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
    rng = np.random.default_rng(7)
    tr, su, sv = rand_leaf(rng, 64, 48, 6)
    P = pqx_ext.Atgq1LinearPlan
    cases = {
        "k2 15": lambda: P([tr], [su], [sv], [15]),
        "k2 3": lambda: P([tr], [su], [sv], [3]),
        "trellis shape vs k2": lambda: P([tr], [su], [sv], [7]),
        "N not 16-aligned": lambda: P([tr], [su], [sv[:40]], [6]),
        "mixed scale dtype": lambda: P([tr], [su], [sv.to(torch.bfloat16)], [6]),
        "trellis dtype": lambda: P([tr.to(torch.int32)], [su], [sv], [6]),
        "no leaves": lambda: P([], [], [], []),
        "5 leaves": lambda: P([tr] * 5, [su] * 5, [sv] * 5, [6] * 5),
        "noncontiguous trellis": lambda: P([tr.transpose(0, 1)], [su], [sv], [6]),
        "cpu trellis": lambda: P([tr.cpu()], [su], [sv], [6]),
    }
    plan = P([tr], [su], [sv], [6])
    two = P([tr, tr], [su, su], [sv, sv], [6, 6])
    trb, sub, svb = rand_leaf(rng, 64, 256, 16)
    plan_b = P([trb], [sub], [svb], [16])
    ids = torch.zeros(2, dtype=torch.int32, device=DEV)
    cases.update({
        "tiles: multi-leaf plan": lambda: two.decode_tiles_into(ids, torch.empty(2, 64, 16, dtype=torch.float16, device=DEV)),
        "tiles: out shape": lambda: plan.decode_tiles_into(ids, torch.empty(2, 48, 16, dtype=torch.float16, device=DEV)),
        "tiles: out dtype": lambda: plan.decode_tiles_into(ids, torch.empty(2, 64, 16, dtype=torch.float32, device=DEV)),
        "tiles: ids dtype": lambda: plan.decode_tiles_into(ids.long(), torch.empty(2, 64, 16, dtype=torch.float16, device=DEV)),
        "tiles: out aliases trellis": lambda: plan_b.decode_tiles_into(ids, trb.view(torch.float16).reshape(-1)[:2048].view(2, 64, 16)),
        "workspace: negative rows": lambda: plan.workspace_bytes(-1, -1),
        "workspace: selected on multi-leaf": lambda: two.workspace_bytes(4, 3),
    })
    res = {name: refused(fn) for name, fn in cases.items()}
    plan.decode_tiles_into(torch.empty(0, dtype=torch.int32, device=DEV), torch.empty(0, 64, 16, dtype=torch.float16, device=DEV))
    info = plan.info()
    res["G=0 no launch"] = True
    res["info"] = info["abi"] == 1 and info["target"] in (1, 2) and info["m_gemv"] == 4
    res["resident"] = [t.data_ptr() for t in plan.resident_tensors()] == [tr.data_ptr(), su.data_ptr(), sv.data_ptr()]
    res["target"] = pqx_ext.atgq1_target(0) in ("sm_121a", "gfx1201") and pqx_ext.atgq1_target(99) == ""
    res["abi_version"] = pqx_ext.ATGQ1_ABI_VERSION == 1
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
TDT = {"f16": torch.float16, "bf16": torch.bfloat16, "f32": torch.float32}


def ulp(y: np.ndarray, fmt: str) -> np.ndarray:
    """One unit in the last place of |y| in the output format (the subnormal spacing at the bottom)."""
    p, emin = {"f16": (10, -14), "bf16": (7, -126), "f32": (23, -126)}[fmt]
    e = np.floor(np.log2(np.maximum(np.abs(y), 1e-300)))
    return np.exp2(np.maximum(e, emin) - p)


def c_matrix(ref, tr: torch.Tensor, k2: int) -> np.ndarray:
    t = ref_tiles(ref, tr.cpu().numpy(), k2).astype(np.float64)       # [Nt, K, 16]
    return np.ascontiguousarray(t.transpose(1, 0, 2).reshape(t.shape[1], -1))


def f64(t: torch.Tensor) -> np.ndarray:
    return t.detach().float().cpu().numpy().astype(np.float64)


class Linear:
    """Leaves of one plan with their FP64 operands; run(x) gives (out, y64 + bias, S, A) for the bound checks."""
    def __init__(self, ref, rng, K, ns, k2s, sdt=torch.float16, share_su=False, su_scale=1.0, sv_scale=1.0):
        self.leaves, self.C, self.k2s = [], [], k2s
        share = share_su if isinstance(share_su, list) else [0 if share_su else i for i in range(len(ns))]
        sus = []
        for li, (n, k2) in enumerate(zip(ns, k2s)):
            tr, su, sv = rand_leaf(rng, K, n, k2, sdt)
            su = sus[share[li]].clone() if share[li] < li else su
            sus.append(su)
            su = (su.float() * su_scale).to(sdt)
            sv = (sv.float() * sv_scale).to(sdt)
            self.leaves.append((tr, su, sv))
            self.C.append(c_matrix(ref, tr, k2))
        self.plan = pqx_ext.Atgq1LinearPlan([l[0] for l in self.leaves], [l[1] for l in self.leaves],
                                            [l[2] for l in self.leaves], list(k2s))
        self.K, self.N = K, sum(ns)

    def reference(self, x: torch.Tensor):
        xs = f64(x)
        ys, Ss, sv_all = [], [], []
        A = None
        for (tr, su, sv), C in zip(self.leaves, self.C):
            q = xs * f64(su)[None, :]                                  # exact products of two 11/8-bit values
            ys.append((q @ C) * f64(sv)[None, :])
            Ss.append(np.abs(q) @ np.abs(C))
            sv_all.append(np.abs(f64(sv)))
            a = np.abs(q).max(axis=1)
            A = a if A is None else np.maximum(A, a)
        return np.concatenate(ys, 1), np.concatenate(Ss, 1), np.concatenate(sv_all), A

    def run(self, x, odt, bias=None):
        out = torch.empty(x.shape[0], self.N, dtype=TDT[odt], device=DEV)
        work = torch.empty(max(self.plan.workspace_bytes(x.shape[0], -1), 1), dtype=torch.uint8, device=DEV)
        self.plan.run_into(x, out, work, bias)
        torch.cuda.synchronize()
        return out


def bound_check(y, y64, S, sv, A, K, odt, mode, d, bias=None):
    """|y - y64| / bound over finite outputs (mode F32 or H16 of the spec, section 2.5); returns (max, p50, p99)."""
    yb = y64 + f64(bias)[None, :] if bias is not None else y64
    if mode == "F32":
        b = sv[None, :] * (d * U / (1 - d * U) + U) * S
    else:
        b = sv[None, :] * (2.0 ** -11 * S + K * A[:, None] * 2.0 ** -38 * 1.51 + 2 * d * U / (1 - 2 * d * U) * S)
    # output rounding of y, then (bias) the FP32 add and its rounding to the output: the second step scales with y + bias
    b = b + ulp(y64, odt) / 2 + (ulp(y64, "f32") / 2 if odt != "f32" else 0)
    if bias is not None:
        b = b + ulp(yb, odt) / 2 + ulp(yb, "f32") / 2
    r = np.abs(y - yb) / np.maximum(b, 1e-300)
    return float(r.max()), float(np.percentile(r, 50)), float(np.percentile(r, 99))


def rand_x(rng, M, K, xdt, scale=1.0):
    return torch.from_numpy((rng.standard_normal((M, K)) * scale).astype(np.float32)).to(DEV, TDT[xdt])


def depth_f32(K):
    """Longest FP32 rounding chain of one GEMV output: 16 FMAs per k tile of a warp, 8 warp sums, 16 slice sums, sv."""
    return 16 * -(-(K // 16) // 8) + 8 + 16 + 1


# ---------------------------------------------------------------- V3: GEMV mode F32 (M 1..4), stacked, split-K
@test("V3")
def v3(ref, fixtures):
    rng = np.random.default_rng(3)
    cases = [  # (K, ns, k2s, share_su)
        (2048, [2048], [4], False), (2048, [512], [5], False), (1792, [2048], [7], False), (5120, [48], [12], False),
        (2560, [9728], [6], False), (2048, [2048, 512, 512], [8, 9, 10], False), (2048, [1792, 1792], [11, 13], True),
        (1024, [256, 128, 64, 32], [14, 16, 4, 6], False), (5120, [48, 48], [16, 14], True),
    ]
    combos = [("f16", torch.float16, "f16"), ("bf16", torch.bfloat16, "bf16"), ("f16", torch.bfloat16, "f32"),
              ("bf16", torch.float16, "f32")]
    rows, worst = [], 0.0
    for ci, (K, ns, k2s, share) in enumerate(cases):
        for M in (1, 2, 3, 4):
            xdt, sdt, odt = combos[(ci + M) % len(combos)]
            lin = Linear(ref, rng, K, ns, k2s, sdt, share)
            x = rand_x(rng, M, K, xdt)
            bias = None
            if (ci + M) % 2:
                bias = torch.from_numpy(rng.standard_normal(lin.N).astype(np.float32)).to(DEV, TDT[odt])
            out = lin.run(x, odt, bias)
            y64, S, sv, A = lin.reference(x)
            mx, p50, p99 = bound_check(f64(out), y64, S, sv, A, K, odt, "F32", depth_f32(K), bias)
            worst = max(worst, mx)
            rows.append({"K": K, "N": ns, "k2": k2s, "M": M, "x": xdt, "scale": str(sdt)[6:], "out": odt,
                         "bias": bias is not None, "ratio_max": round(mx, 4), "p50": round(p50, 5), "p99": round(p99, 4),
                         "num_su": lin.plan.info()["num_su"]})
    return {"cases": rows, "ratio_max": worst, "pass": worst <= 1.0}


# ---------------------------------------------------------------- V4: MMA / WMMA mode H16 (M > 4)
@test("V4")
def v4(ref, fixtures):
    rng = np.random.default_rng(4)
    rows, worst = [], 0.0
    for M, (K, ns, k2s, *share), (xdt, sdt, odt) in [
            (5, (2048, [512], [4]), ("f16", torch.float16, "f16")), (8, (2048, [2048, 512], [6, 8]), ("bf16", torch.bfloat16, "bf16")),
            (16, (1792, [2048], [16]), ("f16", torch.bfloat16, "f32")), (17, (5120, [48], [12]), ("bf16", torch.float16, "bf16")),
            (64, (2048, [1792, 1792], [5, 7]), ("f16", torch.float16, "f32")), (128, (1024, [256, 64], [14, 9]), ("bf16", torch.bfloat16, "bf16")),
            (33, (1024, [64, 64, 128, 32], [4, 6, 8, 16], [0, 0, 2, 3]), ("bf16", torch.float16, "bf16")),
            (512, (2048, [512], [10]), ("f16", torch.float16, "f16")), (2048, (1024, [128], [13]), ("bf16", torch.bfloat16, "f32"))]:
        lin = Linear(ref, rng, K, ns, k2s, sdt, share[0] if share else False)
        x = rand_x(rng, M, K, xdt)
        out = lin.run(x, odt)
        y64, S, sv, A = lin.reference(x)
        mx, p50, p99 = bound_check(f64(out), y64, S, sv, A, K, odt, "H16", K)
        worst = max(worst, mx)
        rows.append({"M": M, "K": K, "N": ns, "k2": k2s, "x": xdt, "out": odt, "ratio_max": round(mx, 4),
                     "p50": round(p50, 5), "p99": round(p99, 4)})
    return {"cases": rows, "ratio_max": worst, "pass": worst <= 1.0}


# ---------------------------------------------------------------- V5: the route boundary M = 4 (F32) vs M = 5 (H16)
@test("V5")
def v5(ref, fixtures):
    rng = np.random.default_rng(5)
    res, ok = [], True
    for K, ns, k2s in ((2048, [2048], [6]), (5120, [48], [8])):
        lin = Linear(ref, rng, K, ns, k2s)
        x5 = rand_x(rng, 5, K, "bf16")
        y4, y5 = f64(lin.run(x5[:4].contiguous(), "f32")), f64(lin.run(x5, "f32"))[:4]
        y64, S, sv, A = lin.reference(x5)
        b = (sv[None, :] * (depth_f32(K) * U * 1.01 + U) * S[:4] + sv[None, :] * (2.0 ** -11 * S[:4] + K * A[:4, None] * 2.0 ** -38 * 1.51
             + 2 * K * U * 1.01 * S[:4]) + ulp(y64[:4], "f32"))
        r = float((np.abs(y4 - y5) / b).max())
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
        p = pqx_ext.Atgq1LinearPlan([tr], [su0], [sv0], [6])
        out = torch.empty(M, 64, dtype=torch.float32, device=DEV)
        p.run_into(rand_x(rng, M, 512, "f16"), out, torch.empty(max(p.workspace_bytes(M, -1), 1), dtype=torch.uint8, device=DEV), None)
        res[f"zero sv -> 0 (M={M})"] = bool((out[:, ::5] == 0).all())
    for M in (3, 7):                                                  # extreme scales and FP16 subnormal inputs
        for su_scale, sv_scale in ((2.0 ** -13, 32752.0), (32752.0, 2.0 ** -13)):   # scales in [2^-14, 65504]
            l2 = Linear(ref, rng, 512, [64], [9], torch.float16, False, su_scale, sv_scale)
            x = rand_x(rng, M, 512, "f16", 2.0 ** -20)                # FP16 subnormal activations
            out = l2.run(x, "f32")
            y64, S, sv2, A = l2.reference(x)
            mode, d = ("F32", depth_f32(512)) if M <= 4 else ("H16", 512)
            res[f"extreme scales M={M} su*{su_scale:g}"] = bound_check(f64(out), y64, S, sv2, A, 512, "f32", mode, d)[0] <= 1.0
    for M in (2, 6):                                                  # inf and NaN propagate with the IEEE class
        x = rand_x(rng, M, 512, "f16")
        x[0, 7] = float("inf")
        x[1, 9] = float("nan")
        out = f64(lin.run(x, "f32"))
        y64 = lin.reference(x)[0]
        res[f"nonfinite class M={M}"] = bool(np.array_equal(np.isnan(out), np.isnan(y64)) and np.array_equal(np.isinf(out), np.isinf(y64)))
    out = torch.empty(0, 64, dtype=torch.float16, device=DEV)
    lin.plan.run_into(torch.empty(0, 512, dtype=torch.float16, device=DEV), out, torch.empty(0, dtype=torch.uint8, device=DEV), None)
    res["M=0 no launch"] = True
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
        r = np.where(valid, np.abs(y - want) / np.maximum(b, 1e-300), 0)
        inv_ok = bool(np.all(np.isneginf(y[~valid])))
        if odt != "f32":
            inv_ok = inv_ok and bool(np.all(bits16(out)[~valid] == NINF[odt]))
        ok = ok and float(r.max()) <= 1.0 and inv_ok
        rows.append({"K": K, "N": N, "k2": k2, "M": M, "per_row": per_row, "ratio_max": round(float(r.max()), 4),
                     "invalid_ninf": inv_ok, "invalid": int((~valid).sum())})
    return {"cases": rows, "pass": ok}


# ---------------------------------------------------------------- V7b: run_into and columns_into refusals
@test("V7b")
def v7b(ref, fixtures):
    rng = np.random.default_rng(71)
    tr, su, sv = rand_leaf(rng, 5120, 48, 8)
    plan = plan_of(tr, su, sv, 8)
    two = pqx_ext.Atgq1LinearPlan([tr, tr], [su, su], [sv, sv], [8, 8])
    x = rand_x(rng, 2, 5120, "bf16")
    out = torch.empty(2, 48, dtype=torch.bfloat16, device=DEV)
    need = plan.workspace_bytes(2, -1)
    work = torch.empty(max(need, 1) + 256, dtype=torch.uint8, device=DEV)
    ids = torch.zeros(4, dtype=torch.int32, device=DEV)
    cases = {
        "workspace monotone": all(plan.workspace_bytes(r, -1) <= plan.workspace_bytes(r + 1, -1) for r in range(0, 70)),
        "run: work too small": (lambda: plan.run_into(x, out, work[:need - 1], None)) if need else True,
        "run: work misaligned": lambda: plan.run_into(x, out, work[1:], None),
        "run: out dtype": lambda: plan.run_into(x, out.half(), work, None),
        "run: bias dtype": lambda: plan.run_into(x, out, work, torch.zeros(48, dtype=torch.float32, device=DEV)),
        "run: x K": lambda: plan.run_into(x[:, :5104].contiguous(), out, work, None),
        "run: x on cpu": lambda: plan.run_into(x.cpu(), out, work, None),
        "run: out aliases x": lambda: plan.run_into(x, x.view(torch.bfloat16)[:, :48], work, None),
        "run: out shape": lambda: plan.run_into(x, torch.empty(2, 47, dtype=torch.bfloat16, device=DEV), work, None),
        "columns: multi-leaf": lambda: two.columns_into(x, ids, torch.empty(2, 4, dtype=torch.bfloat16, device=DEV), work, None),
        "columns: ids int64": lambda: plan.columns_into(x, ids.long(), torch.empty(2, 4, dtype=torch.bfloat16, device=DEV), work, None),
        "columns: per-row ids rows": lambda: plan.columns_into(x, torch.zeros(3, 4, dtype=torch.int32, device=DEV),
                                                               torch.empty(2, 4, dtype=torch.bfloat16, device=DEV), work, None),
    }
    res = {k: (v if isinstance(v, bool) else refused(v)) for k, v in cases.items()}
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


# ---------------------------------------------------------------- V6m / V8m: routed experts (Atgq1MoePlan)
def hadamard128() -> np.ndarray:
    h = np.array([[1.0]])
    while h.shape[0] < 128:
        h = np.block([[h, h], [h, -h]])
    return h / np.sqrt(128.0)


def mul1_matrix(ref, tr: np.ndarray, k2: int) -> np.ndarray:
    """The legacy weight (1774 (z - 510) - 476) / 2^18 of every window, [K, N] FP64 (exact)."""
    win = ref.unpack(np.ascontiguousarray(tr), k2 / 2).astype(np.uint64)
    h = (win * 0x83DCD12D) & 0xFFFFFFFF
    z = sum((h >> s) & 255 for s in (0, 8, 16, 24)).astype(np.float64)
    w = (1774 * (z - 510) - 476) / 2.0 ** 18
    kt, nt = tr.shape[:2]
    t = w[:, :, slot_map()]                                            # [Kt, Nt, 16, 16]
    return np.ascontiguousarray(t.transpose(0, 2, 1, 3).reshape(16 * kt, 16 * nt))


class MoeCase:
    def __init__(self, ref, rng, E, Eg, H, I, topk, act, limit, codecs, rots, k2s, sdt=torch.float16):
        self.R = 2 if act == "relu2_no_mul" else 3
        self.H, self.I, self.topk, self.act, self.limit, self.E, self.Eg = H, I, topk, act, limit, E, Eg
        self.entries, tr_l, su_l, sv_l, cod, k2l, rotl = [], [], [], [], [], [], []
        c128 = lambda v: -(-v // 128) * 128
        for e in range(E):
            for role in range(self.R):
                i = e * self.R + role
                codec, rot, k2 = codecs[i % len(codecs)], rots[i % len(rots)], k2s[i % len(k2s)]
                down = role == self.R - 1
                K, N = (I, H) if down else (H, I)
                Kp, Np = (K, N) if codec == 1 else (c128(K), c128(N))
                tr, su, sv = rand_leaf(rng, Kp, Np, k2, sdt)
                W = c_matrix(ref, tr, k2) if codec == 1 else mul1_matrix(ref, tr.cpu().numpy(), k2)
                self.entries.append((codec, rot, K, N, Kp, Np, W, f64(su), f64(sv)))
                tr_l.append(tr); su_l.append(su); sv_l.append(sv); cod.append(codec); k2l.append(k2); rotl.append(rot)
        g2l = -np.ones(Eg, dtype=np.int64)
        g2l[rng.permutation(Eg)[:E]] = np.arange(E)
        self.g2l = g2l
        self.plan = pqx_ext.Atgq1MoePlan(tr_l, su_l, sv_l, cod, k2l, rotl, torch.from_numpy(g2l).to(DEV), H, I, topk, act, limit)

    def role(self, i, inp):
        codec, rot, K, N, Kp, Np, W, su, sv = self.entries[i]
        q = np.zeros((inp.shape[0], Kp))
        q[:, :K] = inp
        q = q * su[None, :]
        Hd = hadamard128()
        if rot & 1:
            q = (q.reshape(-1, Kp // 128, 128) @ Hd.T).reshape(-1, Kp)
        y = q @ W
        S = np.abs(q) @ np.abs(W)
        if rot & 2:
            y = (y.reshape(-1, Np // 128, 128) @ Hd.T).reshape(-1, Np)
            S = (S.reshape(-1, Np // 128, 128) @ np.abs(Hd.T)).reshape(-1, Np)
        return (y * sv[None, :])[:, :N], (S * np.abs(sv)[None, :])[:, :N]

    def reference(self, x, ids, w):
        M = x.shape[0]
        out, scale = np.zeros((M, self.H)), np.zeros((M, self.H))
        for t in range(M):
            for k in range(self.topk):
                gid, wk = int(ids[t, k]), float(w[t, k])
                l = self.g2l[gid] if 0 <= gid < self.Eg else -1
                if l < 0 or wk == 0:
                    continue
                g, Sg = self.role(l * self.R, x[t:t + 1])
                if self.act == "relu2_no_mul":
                    a = np.where(g > 0, g * g, 0.0)
                    da = 2 * np.abs(g) * Sg
                else:
                    u, Su = self.role(l * self.R + 1, x[t:t + 1])
                    if self.act == "silu":
                        L = self.limit
                        g2, u2 = (np.minimum(g, L), np.clip(u, -L, L)) if L else (g, u)
                        sg = 1 / (1 + np.exp(-g2))
                        a = g2 * sg * u2
                        da = (np.abs(sg * (1 + g2 * (1 - sg))) * np.abs(u2) * Sg + np.abs(g2 * sg) * Su)
                    else:
                        c = 0.7978845608028654
                        th = np.tanh(c * (g + 0.044715 * g ** 3))
                        a = 0.5 * g * (1 + th) * u
                        da = (np.abs(0.5 * (1 + th) + 0.5 * g * (1 - th ** 2) * c * (1 + 3 * 0.044715 * g ** 2)) * np.abs(u) * Sg
                              + np.abs(0.5 * g * (1 + th)) * Su)
                y, Sd = self.role(l * self.R + self.R - 1, a)
                _, Wd_abs = None, None
                codec, rot, K, N, Kp, Np, W, su, sv = self.entries[l * self.R + self.R - 1]
                prop = (np.abs(np.pad(da, ((0, 0), (0, Kp - K)))) * np.abs(su)) @ np.abs(W) * np.abs(sv)[None, :Np] if not rot else Sd
                out[t] += wk * y[0]
                scale[t] += abs(wk) * (Sd[0] + np.asarray(prop).reshape(-1)[:self.H])
        return out, scale


def moe_check(case, rng, M, xdt, ids_i64=False, wdt=torch.float32, inactive=True):
    x = rand_x(rng, M, case.H, xdt)
    ids = rng.integers(0, case.Eg, (M, case.topk)).astype(np.int64)
    if inactive and M * case.topk > 3:
        ids.reshape(-1)[0] = -1
        ids.reshape(-1)[2] = case.Eg + 5
    w = rng.uniform(0.1, 1.0, (M, case.topk)).astype(np.float32)
    if inactive and M * case.topk > 4:
        w.reshape(-1)[4] = 0
    wt = torch.from_numpy(w).to(DEV, wdt)
    it = torch.from_numpy(ids if ids_i64 else ids.astype(np.int32)).to(DEV)
    out = torch.empty(M, case.H, dtype=TDT[xdt], device=DEV)
    work = torch.empty(max(case.plan.workspace_bytes(M), 1), dtype=torch.uint8, device=DEV)
    case.plan.run_into(x, it, wt, out, work)
    torch.cuda.synchronize()
    ref, scale = case.reference(f64(x), ids, f64(wt))
    b = 2.0 ** -12 * scale + ulp(ref, xdt)
    r = np.abs(f64(out) - ref) / np.maximum(b, 1e-300)
    return float(r.max()), float(np.percentile(r, 99))


@test("V6m")
def v6m(ref, fixtures):
    rng = np.random.default_rng(61)
    rows, ok = [], True
    for name, kw, M, xdt in (
            ("uniform atgq silu L=7", dict(E=6, Eg=9, H=256, I=384, topk=4, act="silu", limit=7.0, codecs=[1], rots=[0], k2s=[6, 9, 12]), 5, "bf16"),
            ("mixed atgq/mul1 silu", dict(E=8, Eg=12, H=256, I=400, topk=4, act="silu", limit=0.0, codecs=[1, 0, 1, 0, 0], rots=[0, 3, 0, 1, 2],
                                          k2s=[4, 8, 13, 9, 16]), 6, "f16"),
            ("mixed gelu_tanh", dict(E=4, Eg=4, H=384, I=256, topk=2, act="gelu_tanh", limit=0.0, codecs=[0, 1, 1], rots=[3, 0, 0], k2s=[6, 14, 7]), 3, "bf16"),
            ("relu2_no_mul", dict(E=5, Eg=7, H=128, I=512, topk=3, act="relu2_no_mul", limit=0.0, codecs=[1, 0], rots=[0, 3], k2s=[10, 4]), 9, "f16"),
            ("decode M=1", dict(E=8, Eg=8, H=512, I=256, topk=8, act="silu", limit=10.0, codecs=[1], rots=[0], k2s=[5, 11, 16]), 1, "bf16")):
        case = MoeCase(ref, rng, **kw)
        mx, p99 = moe_check(case, rng, M, xdt, ids_i64=M % 2 == 1, wdt=[torch.float32, torch.bfloat16, torch.float16][M % 3])
        ok = ok and mx <= 1.0
        rows.append({"case": name, "M": M, "ratio_max": round(mx, 4), "p99": round(p99, 4)})
    res = {"cases": rows}
    case = MoeCase(ref, rng, E=2, Eg=2, H=128, I=128, topk=2, act="silu", limit=0.0, codecs=[1], rots=[0], k2s=[8])
    res["resident"] = len(case.plan.resident_tensors()) == 2 * 3 * 3 + 2
    res["table_bytes"] = case.plan.resident_tensors()[-1].numel() >= 48 * 2 * 3 + 4 * 2
    bad = {"rotation on atgq1": lambda: pqx_ext.Atgq1MoePlan(*([[t] * 3 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 3, [8] * 3, [1] * 3,
                                                                torch.zeros(1, dtype=torch.int64, device=DEV), 128, 128, 1, "silu", 0.0),
           "limit with relu2": lambda: pqx_ext.Atgq1MoePlan(*([[t] * 2 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 2, [8] * 2, [0] * 2,
                                                              torch.zeros(1, dtype=torch.int64, device=DEV), 128, 128, 1, "relu2_no_mul", 1.0),
           "topk 33": lambda: pqx_ext.Atgq1MoePlan(*([[t] * 3 for t in rand_leaf(rng, 128, 128, 8)]), [1] * 3, [8] * 3, [0] * 3,
                                                     torch.zeros(1, dtype=torch.int64, device=DEV), 128, 128, 33, "silu", 0.0)}
    res["refusals"] = {k: refused(v) for k, v in bad.items()}
    return {**res, "pass": bool(ok and res["resident"] and res["table_bytes"] and all(res["refusals"].values()))}


@test("V8m")
def v8m(ref, fixtures):
    rng = np.random.default_rng(62)
    case = MoeCase(ref, rng, E=8, Eg=10, H=256, I=384, topk=4, act="silu", limit=7.0, codecs=[1, 0], rots=[0, 3], k2s=[6, 9])
    M = 4
    x = rand_x(rng, M, 256, "bf16")
    ids = torch.zeros(M, 4, dtype=torch.int32, device=DEV)
    w = torch.ones(M, 4, dtype=torch.float32, device=DEV)
    out = torch.empty(M, 256, dtype=torch.bfloat16, device=DEV)
    work = torch.empty(case.plan.workspace_bytes(M), dtype=torch.uint8, device=DEV)

    def fn():
        case.plan.run_into(x, ids, w, out, work)
        return out

    def mutate():
        ids.copy_(torch.from_numpy(rng.integers(-1, 11, (M, 4)).astype(np.int32)))
        w.copy_(torch.from_numpy(rng.uniform(0, 1, (M, 4)).astype(np.float32)))
        x.copy_(rand_x(rng, M, 256, "bf16"))
    graph = graph_case(fn, mutate)
    outs = [bits16(fn().clone()) for _ in range(10)]
    return {"graph_replay_bit_identical": graph, "ten_runs_identical": all(np.array_equal(o, outs[0]) for o in outs),
            "pass": bool(graph and all(np.array_equal(o, outs[0]) for o in outs))}


# ---------------------------------------------------------------- V9: the canonical encoder (pqx_ext.encode)
def encode(x: np.ndarray, gain: np.ndarray, k2: int, prev=None, cut=0, affine=False, chunk=256):
    """Codes [T, 256] (uint16) and values of the device search, in chunks of `chunk` tiles."""
    from pqx_ext import encode as E
    T = x.shape[0]
    codes = np.empty((T, 256), dtype=np.uint16)
    vals = np.empty((T, 256), dtype=np.float32)
    work = torch.empty(E.atgq_trellis_search_workspace_bytes(min(T, chunk), k2), dtype=torch.uint8, device=DEV)
    for a in range(0, T, chunk):
        b = min(T, a + chunk)
        xt = torch.from_numpy(np.ascontiguousarray(x[a:b], dtype=np.float32)).to(DEV)
        gt = torch.from_numpy(np.ascontiguousarray(gain[a:b]).astype(np.float16)).to(DEV)
        co = torch.empty(b - a, 256, dtype=torch.int16, device=DEV)
        vo = torch.empty(b - a, 256, dtype=torch.float32, device=DEV)
        pv = torch.from_numpy(prev[a:b].view(np.int16).copy()).to(DEV) if prev is not None else None
        E.atgq_trellis_search(xt, gt, k2, co, vo, work, prev=pv, cut=cut, affine=affine)
        codes[a:b] = co.cpu().numpy().view(np.uint16)
        vals[a:b] = vo.cpu().numpy()
    return codes, vals


def v9_inputs(T, k2, seed):
    """Seeded integer draws only (bit-stable across NumPy builds): targets on a 1/512 grid, gains on a 1/1024 grid."""
    rng = np.random.default_rng([seed, k2])
    x = (rng.integers(-2048, 2048, (T, 256)) / 512).astype(np.float32)
    gain = (rng.integers(256, 2048, (T, 256)) / 1024).astype(np.float16)
    return x, gain


@test("V9")
def v9(ref, fixtures):
    from pqx_ext import encode as E
    res, ok = {}, True
    book = bits16(E.atgq_codeword_table(0))
    g, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype(np.float64)
    t = ((1024 + np.arange(1021, dtype=np.float64)) * g + b).astype("<f2").astype(np.float64)
    want = (t * (1 + t * t).astype("<f2")).astype("<f2")
    res["book"] = bool(np.array_equal(book, want.view(np.uint16))) and hashlib.sha256(book.tobytes()).hexdigest() == BOOK_SHA
    allbook = ref.values(np.arange(65536))
    fx = Path(fixtures).parent / "fixtures-cqNFchRh"
    rows = {}
    for k in RATES:                                                    # (c) WS0 FP16-metric fixtures, every rate
        k2 = int(2 * k)
        e = np.load(fx / f"K{k}".replace(".", "p") / "expected.npz")
        codes, vals = encode(e["target"], e["gain"], k2)
        fixt = bool(np.array_equal(codes, e["half_windows"][0]))
        vals_ok = bool(np.array_equal(vals, allbook[codes].astype(np.float32)))
        packed = torch.empty(2, 8 * k2, dtype=torch.int16, device=DEV)  # (e) the packer
        E.atgq_pack(torch.from_numpy(codes.view(np.int16).copy()).to(DEV), k2, packed)
        pack_ok = bool(np.array_equal(packed.cpu().numpy(), e["half_wire"][0]))
        rng = np.random.default_rng(900 + k2)                          # (c) the reference search on two more rings
        xr = (rng.integers(-2048, 2048, (2, 256)) / 512).astype(np.float32)
        gr = (rng.integers(256, 2048, (2, 256)) / 1024).astype(np.float32)
        rc, _ = encode(xr, gr, k2)
        cpu = np.stack([ref.encode_ring(xr[i], k, gr[i], half_metric=True) for i in range(2)])
        rand_ok = bool(np.array_equal(rc, cpu))
        rows[f"k2={k2}"] = {"fixture": fixt, "values": vals_ok, "pack_vs_wire": pack_ok, "cpu_reference": rand_ok}
        ok = ok and fixt and vals_ok and pack_ok and rand_ok
    res["rates"] = rows
    tb = {}                                                            # (d) tail-biting refinement
    for k2, cut in ((4, 32), (9, 64), (13, 128), (16, 256)):
        x, gain = v9_inputs(64, k2, 77)
        c0, _ = encode(x, gain, k2)
        gz = gain.copy()
        gz[:, ::13] = 0
        c1, v1 = encode(-x, gz, k2, prev=c0, cut=cut, affine=True)
        A = k2 // 2
        ends = ((c1[:, cut - 1::cut] ^ c0[:, cut - 1::cut]) & ((1 << (16 - A)) - 1)) == 0
        try:
            ref.pack(c1[None], k2 / 2)
            ring = True
        except ValueError:
            ring = False
        tb[f"k2={k2} cut={cut}"] = bool(ends.all()) and ring and bool(np.array_equal(v1, allbook[c1].astype(np.float32)))
    res["tail_biting"] = tb
    E2 = {"k2 15": lambda: encode(*v9_inputs(1, 4, 1), 15), "cut 48": lambda: encode(*v9_inputs(1, 8, 1), 8, prev=np.zeros((1, 256), np.uint16), cut=48),
          "cut without prev": lambda: E.atgq_trellis_search(torch.zeros(1, 256, device=DEV), torch.ones(1, 256, dtype=torch.float16, device=DEV), 8,
                                                             torch.empty(1, 256, dtype=torch.int16, device=DEV), torch.empty(1, 256, device=DEV),
                                                             torch.empty(1 << 20, dtype=torch.uint8, device=DEV), cut=32),
          "work too small": lambda: E.atgq_trellis_search(torch.zeros(1, 256, device=DEV), torch.ones(1, 256, dtype=torch.float16, device=DEV), 8,
                                                           torch.empty(1, 256, dtype=torch.int16, device=DEV), torch.empty(1, 256, device=DEV),
                                                           torch.empty(1000, dtype=torch.uint8, device=DEV))}
    res["refusals"] = {k: refused(v) for k, v in E2.items()}
    res["lazy_import"] = "pqx_ext._atgq_encode" in sys.modules and "pqx_ext._atgq_encode" not in getattr(pqx_ext, "__dict__", {})
    ok = ok and res["book"] and all(tb.values()) and all(res["refusals"].values())
    return {**res, "pass": bool(ok)}


@test("V9x")
def v9x(ref, fixtures, out_dir=None):
    """(a) the cross-silicon dataset: 4096 seeded rings per rate (and a cut-64 refinement); the comparison of the CUDA and
    the ROCm files runs in a separate step (tests/atgq_v9_compare.py)."""
    arrays, digests = {}, {}
    for k in RATES:
        k2 = int(2 * k)
        x, gain = v9_inputs(4096, k2, 20261220)
        digests[f"k2={k2}"] = hashlib.sha256(x.tobytes() + gain.tobytes()).hexdigest()
        c, _ = encode(x, gain, k2)
        c64, _ = encode(-x[:512], gain[:512], k2, prev=c[:512], cut=64, affine=True)
        arrays[f"k2_{k2}"] = c
        arrays[f"k2_{k2}_cut64"] = c64
    target = pqx_ext.atgq1_target(0) or "unknown"
    path = Path(V9X_DIR or ".") / f"v9_codes_{target}.npz"
    np.savez_compressed(path, **arrays)
    return {"file": str(path), "inputs_sha256": digests, "codes_sha256": {k: hashlib.sha256(v.tobytes()).hexdigest() for k, v in arrays.items()},
            "pass": True}


@test("V9b")
def v9b(ref, fixtures):
    """(b) k2 4..8 against the research CUDA kernel pass.cuh (CUDA only; give its path as fixtures/../pass.cuh)."""
    import ctypes
    import subprocess
    src = Path(fixtures).parent / "pass.cuh"
    if torch.version.hip or not src.is_file():
        return {"skipped": "CUDA only, needs pass.cuh", "pass": True}
    so = Path(V9X_DIR or ".") / "pass_search.so"
    subprocess.run(["nvcc", "-x", "cu", "-arch=sm_121a", "--cudart=shared", str(src), "-O3", "-std=c++17", "-Xcompiler=-fPIC",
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
    result = {"device": torch.cuda.get_device_name(0), "target": pqx_ext.atgq1_target(0), "torch": torch.__version__,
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
    print("ATGQ_ORACLE_PASS" if result["all_pass"] else "ATGQ_ORACLE_FAIL")
    return 0 if result["all_pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
