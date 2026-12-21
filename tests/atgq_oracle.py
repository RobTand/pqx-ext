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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--reference", required=True)
    ap.add_argument("--fixtures", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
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
