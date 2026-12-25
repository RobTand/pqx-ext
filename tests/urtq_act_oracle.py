"""Oracle of the low-bit prefill activations of Urtq1LinearPlan (csrc/urtq/urtq_act.cuh), on one GPU with native tiles.
Usage: python -I tests/urtq_act_oracle.py --out RESULT.json. Exit 0 when every case passes.

The reference shares no code with pqx_ext. It decodes the trellis in NumPy from the wire rule. The operand rounding and the sums are in
FP64; the FP32 steps that belong to the definition of a format (q = x su, the scale and its reciprocal, v / scale) are single FP32
roundings. An output passes when its error is at most the a-priori bound of the FP32 accumulation plus half an ulp of each output rounding.

Exact checks, on the raw bits: an output of a leaf does not depend on the formats of the other leaves; an A16 leaf has the bits of a plan
without `act`; a call of 256 rows or fewer has the bits of A16; a captured graph has the bits of the eager call; x 2^-s with sv 2^s has the
bits of x with sv, down to subnormal x; a row with NaN or Inf gives NaN and changes no other row."""
import argparse
import itertools
import json

import numpy as np
import torch

import pqx_ext

DEV = torch.device("cuda", 0)
LOW = ("fp8_e4m3", "int8", "iu4" if torch.version.hip else "nvfp4")
GEN = torch.Generator(device=DEV).manual_seed(23)
U = 2.0 ** -24
BF, HF = torch.bfloat16, torch.float16


# ---------------------------------------------------------------- the wire, in NumPy
def codewords(trellis, k2):
    """C [K, N] of an I16 [K / 16, N / 16, 8 k2] trellis: window t of 16 bits ends at bit ((t + 1) k2) >> 1 of the circular MSB-first ring."""
    kt, nt = trellis.shape[:2]
    words = np.ascontiguousarray(trellis.cpu().numpy()).view("<u4")
    ring = np.unpackbits(words.astype(">u4").view(np.uint8), axis=-1)                     # [kt, nt, 128 k2]
    end = ((np.arange(256) + 1) * k2) >> 1
    s = np.zeros((kt, nt, 256), np.uint32)
    for i in range(16):
        s = (s << 1) | ring[..., (end - 16 + i) % (128 * k2)]
    h = (s.astype(np.uint64) * 0x83DCD12D) & 0xFFFFFFFF
    z = sum((h >> (8 * i)) & 255 for i in range(4)).astype(np.uint16)
    half = lambda bits: np.asarray(bits, np.uint16).view(np.float16).astype(np.float64)
    rn = lambda v: v.astype(np.float16).astype(np.float64)
    t = rn(half(0x6400 + z) * half([0x16EE]) + half([0xC131]))
    c = rn(t * rn(t * t + 1))
    r, n = np.indices((16, 16))
    slot = 32 * (n % 8) + 8 * ((r % 8) // 2) + 4 * (n // 8) + 2 * (r // 8) + r % 2
    return torch.from_numpy(c[:, :, slot].transpose(0, 2, 1, 3).reshape(16 * kt, 16 * nt)).to(DEV)


# ---------------------------------------------------------------- the formats
def rnd(v, p, emin, top):                                  # nearest with ties to even, p fraction bits, smallest exponent emin, saturation
    q = torch.exp2((torch.clamp(torch.frexp(v)[1] - 1, min=emin) - p).double())
    return (torch.round(v / q) * q).clamp(-top, top)


def e4m3(v):
    return rnd(v, 3, -6, 448.0)


def pow2(v):                                               # 2^(ceil(log2 v) - 8)
    m, e = torch.frexp(v)
    return torch.exp2(torch.where(m == 0.5, e - 1, e).double() - 8) * (v > 0) + (v == 0)


def nvfp4(v):                                              # E2M1 codes with one UE4M3 scale per 16 values
    b = v.unflatten(-1, (-1, 16))
    s = e4m3((b.abs().amax(-1, keepdim=True).float() * torch.tensor(1 / 6, dtype=torch.float32)).double()).clamp(min=2.0 ** -9)
    return (rnd((b.float() * (1 / s.float())).double(), 1, 0, 6.0) * s).flatten(-2)


def grouped_int(v, top):                                   # one scale per 128 channels of a row; RN32(top / max) from an FP64 division
    out = []
    for b in v.split(128, 1):
        s = b.abs().amax(1, keepdim=True)
        up = torch.where(s < 2.0 ** -64, 2.0 ** 64, 1.0)   # top / max can overflow FP32
        out.append(torch.round(((b * up).float() * torch.where(s > 0, top / (s * up), 0).float()).double()) * (s / top))
    return torch.cat(out, 1)


def reference(x, leaf, mode):
    """(y, bound of |output - y| without the output rounding)."""
    C, su, sv, K = codewords(leaf[0], leaf[3]), leaf[1].double(), leaf[2].double(), leaf[1].numel()
    q = x.double() if mode == "nvfp4" else (x.float() * su.float()).double()
    r = pow2(q.abs().amax(1, keepdim=True))
    if mode in ("int8", "iu4"):
        top, d = (127, 1.5068359375 / 127) if mode == "int8" else (7, 0.8165 / 7)
        a, w, steps = grouped_int(q / r, top), torch.round((C.float() / d).double()).clamp(-top, top) * d, K / 128 + 4      # the sums of a group are exact
    elif mode == "fp8_e4m3":
        a, w, steps = e4m3(q / r), e4m3(C * 64) / 64, K / 16 + 2
    else:
        W = C * su[:, None]
        p = pow2(su.abs().max() * 1.5068359375)
        a, w, steps = nvfp4(q / r), nvfp4((W / p).t()).t() * p, K / 16 + 2
    # one MMA or WMMA step errs by at most 4 U times the sum of its absolute terms (C_H16 of tests/urtq_oracle.py)
    return (a @ w) * r * sv, 4 * steps * U * ((a.abs() @ w.abs()) * r * sv.abs())


def within(got, want, slack):
    """max of |got - want| / bound: the accumulation, the FP32 product and the output rounding."""
    p, emin = (7, -126) if got.dtype == BF else (10, -14)
    ulp = torch.exp2((torch.clamp(torch.frexp(want)[1] - 1, min=emin) - p).double())
    return float(((got.double() - want).abs() / (slack + ulp / 2 + 2 * U * want.abs() + 1e-300)).max())


# ---------------------------------------------------------------- cases
def rand_leaf(K, N, k2, su=None, dtype=HF):
    u = lambda n: (torch.rand(n, device=DEV, generator=GEN) * 1.5 + 0.5).to(dtype)
    return torch.randint(-32768, 32768, (K // 16, N // 16, 8 * k2), device=DEV, generator=GEN, dtype=torch.int16), u(K) if su is None else su.clone(), u(N), k2


def rand_x(m, k, dtype):
    """Row scales of 2^-3 .. 2^3, four channels that are 50 to 400 times the others, and one group of 128 channels far below the row."""
    x = torch.randn(m, k, device=DEV, generator=GEN) * torch.exp2(torch.randint(-3, 4, (m, 1), device=DEV, generator=GEN).float())
    x[:, torch.randperm(k, device=DEV, generator=GEN)[:4]] *= torch.tensor([50.0, 100.0, 200.0, 400.0], device=DEV)
    x[1] = 0
    if dtype == BF and k > 128:
        x[2, :128] *= 2.0 ** -110
    return x.to(dtype)


def plan(leaves, act=None):
    return pqx_ext.Urtq1LinearPlan(*(list(t) for t in zip(*leaves)), *(() if act is None else (list(act),)))


def run(p, x, ns, bias=None):
    out = torch.empty((x.shape[0], sum(ns)), dtype=x.dtype, device=DEV)
    p.run_into(x, out, torch.empty(p.workspace_bytes(x.shape[0], -1), dtype=torch.uint8, device=DEV), bias)
    return out.split(ns, 1)


def same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def case(K, ns, k2s, m, dtype, one_su):
    leaves = [rand_leaf(K, N, k2) for N, k2 in zip(ns, k2s)]
    if one_su:
        leaves = [(t, leaves[0][1].clone(), sv, k2) for t, _, sv, k2 in leaves]
    x, ns, r = rand_x(m, K, dtype), list(ns), {"zero row": True}
    uniform = {"bf16": run(plan(leaves), x, ns), **{f: run(plan(leaves, [f] * len(ns)), x, ns) for f in LOW}}
    error = {}
    for f, i in itertools.product(LOW, range(len(ns))):
        got = uniform[f][i]
        error[f] = max(error.get(f, 0.0), within(got, *reference(x, leaves[i], f)))
        r["zero row"] &= bool((got[1] == 0).all())
    r["parity"] = max(error.values()) <= 1
    tuples = list(itertools.product(("bf16", *LOW), repeat=len(ns)))
    plans = {t: plan(leaves, t) for t in tuples}
    r["formats"] = all(tuple(p.activation_formats()) == tuple(p.activation_formats(257)) == t and set(p.activation_formats(256)) == {"bf16"} for t, p in plans.items())
    r["leaf bits"] = all(same(y, uniform[f][i]) for t, p in plans.items() for i, (f, y) in enumerate(zip(t, run(p, x, ns))))
    short = run(plan(leaves), x[:256], ns)
    r["256 rows are A16"] = all(same(a, b) for p in plans.values() for a, b in zip(run(p, x[:256], ns), short))
    bias = torch.randn(sum(ns), device=DEV, generator=GEN).to(dtype)
    r["bias"] = all(same(torch.cat(run(plans[t], x, ns, bias), 1), (torch.cat(run(plans[t], x, ns), 1).float() + bias.float()).to(dtype)) for t in tuples[1:4])
    t = tuple((LOW * 2)[: len(ns) - 1]) + ("bf16",) if len(ns) > 1 else (LOW[0],)                # a mixed plan in a graph
    xs, out, work = x.clone(), torch.empty((m, sum(ns)), dtype=dtype, device=DEV), torch.empty(plans[t].workspace_bytes(m, -1), dtype=torch.uint8, device=DEV)
    plans[t].run_into(xs, out, work, None)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        plans[t].run_into(xs, out, work, None)
    xs.copy_(x.flip(0))
    g.replay()
    r["graph"] = same(out, torch.cat(run(plans[t], x.flip(0), ns), 1))
    return {"pass": all(r.values()), **r, "error / bound": error}


def range_case(f):
    """x = m 2^-s for integers m, with sv 2^120: s = 118 has normal x, s = 133 has subnormal x and subnormal q = x su."""
    K, N, m = 400, 128, 300
    tr, _, _, k2 = rand_leaf(K, N, 8)
    ones, sv = torch.ones(K, dtype=BF, device=DEV), (torch.rand(N, device=DEV, generator=GEN) + 1).to(BF)
    x0 = torch.randint(-100, 101, (m, K), device=DEV, generator=GEN).float()
    x0[3, :] = 0
    x0[3, 5] = 1                                           # one small channel in a zero row: the reciprocal of its group must be finite
    x0[4, 128:] = 0
    base = run(plan([(tr, ones, sv, k2)], [f]), x0.to(BF), [N])[0]
    big = (sv.double() * 2.0 ** 120).to(BF)
    res = {}
    for s in (118, 126, 133):
        x = (x0.double() * 2.0 ** -s).to(BF)
        y = run(plan([(tr, ones, big, k2)], [f]), x, [N])[0]
        res[f"2^-{s}"] = bool((x.double() * 2.0 ** s == x0).all()) and same(y, (base.double() * 2.0 ** (120 - s)).to(BF))
    bad = x0.to(BF)
    bad[7, 11], bad[9, 300] = float("nan"), float("inf")
    y = run(plan([(tr, ones, sv, k2)], [f]), bad, [N])[0]
    keep = [i for i in range(m) if i not in (7, 9)]
    res["nonfinite rows"] = bool(y[[7, 9]].isnan().all()) and same(y[keep], base[keep])
    return {"pass": all(res.values()), **res}


def refused(fn, match):
    """fn raises, and the message names the intended rule."""
    try:
        fn()
    except RuntimeError as e:
        return match in str(e)
    return False


def refusals():
    leaf = rand_leaf(256, 256, 8)
    inf = torch.full((256,), float("inf"), dtype=HF, device=DEV)
    r = {str(act): refused(lambda: plan([leaf], act), why) for act, why in ((["mxfp8_e4m3"], "unknown activation format"), (["int4"], "unknown activation format"), (["int8", "int8"], "one act per leaf"))}
    r["infinite su"] = all(refused(lambda: plan([(leaf[0], inf, leaf[2], 8)], [f]), "not finite") for f in LOW)
    wide = torch.zeros((1, 2097152 // 16, 64), dtype=torch.int16, device=DEV)              # 65,536 rows of 2^21 columns: over one launch grid
    p = plan([(wide, inf.new_ones(16), inf.new_ones(2097152), 8)], ["int8"])
    r["grid"] = refused(lambda: p.workspace_bytes(1 << 20, -1), "grid")
    return {"pass": all(r.values()), **r}


def wide_group_case(f):
    """P0-1 regression: large cancelling group + tiny second group in one row must not flush the second group to zero."""
    K, N, m = 256, 16, 257
    tr = torch.zeros((K // 16, N // 16, 64), device=DEV, dtype=torch.int16)
    su = torch.ones(K, dtype=BF, device=DEV)
    res = {}
    for label, hi_exp, lo_exp, sv_exp in (("2^120_2^-34", 120, -34, 34), ("2^126_2^-126", 126, -126, 126)):
        sv = torch.full((N,), 2.0 ** sv_exp, dtype=BF, device=DEV)
        x = torch.zeros((m, K), dtype=BF, device=DEV)
        x[:, 0] = 2.0 ** hi_exp
        x[:, 1] = -(2.0 ** hi_exp)
        x[:, 128] = 2.0 ** lo_exp
        # Mix normal row and NaN row in the same batch to verify per-row isolation.
        x[1, :] = 0
        x[1, 128] = 2.0 ** lo_exp
        x[2, 5] = float("nan")
        got = run(plan([(tr, su, sv, 8)], [f]), x, [N])[0]
        want_val = -1.5068359375 if f == "int8" else -0.8165
        want_bf = torch.tensor(want_val, dtype=BF, device=DEV)
        wide_rows = got[3:].float()
        res[label] = bool(
            wide_rows.isfinite().all()
            and (wide_rows - want_bf.float()).abs().max().item() <= 0.02
            and same(got[0:1], got[1:2])
            and got[2].isnan().all()
        )
    return {"pass": all(res.values()), **res}


def nvfp4_extreme_su_case():
    """P0-2 regression: huge finite BF16 su=3*2^126 and tiny subnormal su=2^-133 must not overflow/underflow before leaf_exp."""
    K, N, m = 16, 16, 257
    tr = torch.zeros((1, 1, 64), device=DEV, dtype=torch.int16)
    res = {}
    for label, su_val, x_val, sv_val in (
        ("su_3x2^126", 3.0 * (2.0 ** 126), 2.0 ** -126, 1.0),
        ("su_2^-133", 2.0 ** -133, 2.0 ** 10, 2.0 ** 123),
    ):
        su = torch.full((K,), su_val, dtype=BF, device=DEV)
        sv = torch.full((N,), sv_val, dtype=BF, device=DEV)
        x = torch.zeros((m, K), dtype=BF, device=DEV)
        x[:, 0] = x_val
        leaf = (tr, su, sv, 8)
        got = run(plan([leaf], ["nvfp4"]), x, [N])[0]
        want, slack = reference(x, leaf, "nvfp4")
        res[label] = bool(got.isfinite().all() and (got.float().abs() > 0).all() and within(got, want, slack) <= 1.0)
    return {"pass": all(res.values()), **res}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    out = ap.parse_args().out
    if plan([rand_leaf(256, 256, 8)], [LOW[0]]).activation_formats() != [LOW[0]]:
        raise SystemExit(f"{torch.cuda.get_device_name()} has no low-bit tile: nothing to test")
    res = {"refusals": refusals(), **{f"range {f}": range_case(f) for f in LOW}}
    for f in LOW:
        if f in ("int8", "iu4"):
            res[f"wide group {f}"] = wide_group_case(f)
    if "nvfp4" in LOW:
        res["nvfp4 extreme su"] = nvfp4_extreme_su_case()
    for c in ((256, (128,), (8,), 257, BF, False), (2560, (4096, 1024, 1024), (8, 8, 8), 400, BF, True), (2560, (4096, 1024, 1024), (8, 6, 12), 400, HF, False),
              (9728, (2560,), (8,), 1024, BF, False), (272, (16, 144), (4, 16), 300, BF, False), (1040, (400, 112, 16), (5, 7, 14), 641, HF, True),
              (4096, (64, 64), (2, 3), 400, BF, False), (512, (64, 64), (9, 10), 300, BF, False), (512, (64, 64), (11, 13), 300, HF, True), (2560, (128, 64), (8, 8), 512, HF, False)):
        res[f"K {c[0]} N {c[1]} k2 {c[2]} M {c[3]} {str(c[4])[6:]} {'one su' if c[5] else 'own su'}"] = case(*c)
    for name, r in res.items():
        print("PASS" if r["pass"] else "FAIL", name, {k: v for k, v in r.items() if k != "pass" and v is not True})
    ok = all(r["pass"] for r in res.values())
    with open(out, "w") as f:
        json.dump({"device": torch.cuda.get_device_name(), "pass": ok, "cases": res}, f, indent=1)
    print("URTQ_ACT_ORACLE", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
