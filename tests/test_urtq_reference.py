#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exact tests of Urtq1LinearPlan(grouped=True), of the reference modes of Urtq1MoePlan and of its H16 rule.

One-hot inputs and power-of-two scales make each projection one codeword times a power of two, so every expected value is exact in
modes F32 and H16, and each output must be equal. The same checks run on two backends:
  python tests/test_urtq_reference.py [--out RESULT.json]   the GPU plans of pqx_ext
  python tests/test_urtq_reference.py --self-test           a NumPy model of the contract, which must pass, and one model for each
                                                            fault in FAULTS, which must fail (no torch, no GPU)
  python tests/test_urtq_reference.py --binding             the options that the installed module refuses before it reads a tensor (no GPU)
"""
import argparse
import hashlib
import json
import sys
import runpy
from pathlib import Path
import time

import numpy as np

RATES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)
BOOK_SHA = "d0d291f668ab6bcbb2cabbccd99f262229078c37f5248d646d843372b3b6d01a"
LIMIT = 10.0
FAULTS = {
    "grouped": ("swapped groups", "every group reads group 0", "row stride of one group"),
    "moe": ("double route weight", "route weight after down", "symmetric gate clamp", "no BF16 gate and up", "no BF16 activation",
            "wrong term rounding", "BF16 cast of the FP32 sum", "last pass only"),
    "cancellation": ("wrong term rounding",),
    "dispatch": ("reference rule for every plan", "0.4.0 rule for every plan", "local count in the reference rule"),
}


def codes(tr, k2, legacy=False):
    """The weights [K, N] of an I16 [K / 16, N / 16, 8 k2] trellis as FP64: urtq1_cubic, or the legacy mul1 weight."""
    words = np.ascontiguousarray(tr).view("<u4").astype(np.uint64)
    end = np.arange(1, 257) * k2 // 2
    pair = (np.roll(words, 1, -1) << np.uint64(32)) | words
    win = (pair[..., (end - 1) // 32] >> ((-end) % 32).astype(np.uint64)) & np.uint64(0xFFFF)
    h = (win * np.uint64(0x83DCD12D)) & np.uint64(0xFFFFFFFF)
    z = sum((h >> np.uint64(b)) & np.uint64(255) for b in (0, 8, 16, 24)).astype(np.int64)
    r, c = np.indices((16, 16))
    slot = 32 * (c % 8) + 8 * ((r % 8) // 2) + 4 * (c // 8) + 2 * (r // 8) + r % 2
    v = (1774 * (z - 510) - 476) / 2.0 ** 18 if legacy else BOOK[z]
    return v[..., slot].transpose(0, 2, 1, 3).reshape(16 * tr.shape[0], 16 * tr.shape[1])


def codebook():
    a, b = np.array([0x16EE, 0xC131], dtype="<u2").view("<f2").astype(np.float64)
    t = ((1024 + np.arange(1021, dtype=np.float64)) * a + b).astype("<f2").astype(np.float64)
    c = (t * (1 + t * t).astype("<f2")).astype("<f2")
    assert hashlib.sha256(c.tobytes()).hexdigest() == BOOK_SHA, "the codebook differs from the frozen urtq1_cubic table"
    return c.astype(np.float64)


BOOK = codebook()


def f32(v):
    return np.asarray(v, dtype=np.float32)


def rn_bf16(v):
    """RN_BF16 (ties to even) of FP32 values, as FP32."""
    u = f32(v).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> np.uint64(16)) & np.uint64(1))) >> np.uint64(16) << np.uint64(16)).astype(np.uint32).view(np.float32)


def rand_trellis(rng, K, N, k2):
    return rng.integers(-32768, 32768, (K // 16, N // 16, 8 * k2), dtype=np.int16)


def moe_bytes(E, M, H, I, topk, h16, max_pass=2048):
    """The workspace of one pass of a plan whose experts share one input su."""
    al, up, rows = (lambda n: -(-n // 256) * 256), (lambda n: -(-n // 128) * 128), min(M, max_pass)
    S = rows * topk
    y = al((E + 1) * 4) + al(S * 4) + al(S * 8) + al(S * up(I) * 4)
    a16 = y + al(S * H * 4)
    return max(y + al(rows * up(H) * 2), a16 + al(S * up(I) * 2)) if h16 else a16


def h16_rule(M, topk, local, total, reference, fault=None):
    if fault == "reference rule for every plan" or (reference and fault != "0.4.0 rule for every plan"):
        return M > 8 and M * topk > 3 * (local if fault == "local count in the reference rule" else total)
    return M > 8 and M * topk > 4 * local


class MoeCase:
    """E of Eg experts. Expert e passes only hidden channel e % I, so slot s of token m has one gate, one up and one activation value."""

    def __init__(self, rng, E, Eg, H, I, topk, k2, gate_codec=1):
        self.E, self.Eg, self.H, self.I, self.topk, self.k2, self.gate_codec = E, Eg, H, I, topk, k2, gate_codec
        self.tr = [rand_trellis(rng, *((I, H) if r == 2 else (H, I)), k2[r]) for _ in range(E) for r in range(3)]
        self.g2l = np.full(Eg, -1, np.int64)
        self.g2l[rng.permutation(Eg)[:E]] = np.arange(E)
        self.hot = np.arange(E) % I
        self.su = [np.ones(I if r == 2 else H, np.float32) for r in range(3)]
        self.sv = []
        for e in range(E):
            gate = np.zeros(I, np.float32)
            gate[self.hot[e]] = 16
            self.sv += [gate, gate / 2, np.ones(H, np.float32)]
        W = [codes(t, k2[i % 3], legacy=i % 3 == 0 and not gate_codec) for i, t in enumerate(self.tr)]
        self.gate, self.up = (np.stack([W[3 * e + r][:, self.hot[e]] for e in range(E)]) for r in (0, 1))      # [E, H]
        self.down = np.stack([W[3 * e + 2][self.hot[e]] for e in range(E)])                                     # [E, H]

    def draw(self, rng, M, reference=True):
        """x (one-hot, BF16 values), ids and weights. A slot whose BF16 activation depends on the last bits of SiLU gets weight 0."""
        k, a = rng.integers(0, self.H, M), 2.0 ** rng.integers(0, 2, M)
        x = np.zeros((M, self.H), np.float32)
        x[np.arange(M), k] = a
        ids = rng.integers(0, self.Eg, (M, self.topk)).astype(np.int32)
        w = rng.uniform(0.1, 1.5, (M, self.topk)).astype(np.float32)
        ids[0, 0] = -1                                                     # invalid, zero weight, remote and repeated slots
        if M > 1:
            w[0, -1], ids[M // 2, 1], ids[-1, -1] = 0, self.Eg + 3, ids[-1, 0]
        h16 = h16_rule(M, self.topk, self.E, self.Eg, reference)
        v = self.act(x, ids, w, h16)[0]
        w[rn_bf16(v * (1 - 2.0 ** -20)) != rn_bf16(v * (1 + 2.0 ** -20))] = 0
        assert ((w != 0) & (ids >= 0) & (ids < self.Eg) & (self.g2l[np.clip(ids, 0, self.Eg - 1)] >= 0)).sum() >= M, "too few active slots"
        return x, ids, w, h16

    def act(self, x, ids, w, h16, fault=None):
        k = np.abs(x).argmax(1)
        a = x[np.arange(len(k)), k].astype(np.float64)[:, None]
        e = np.where((ids >= 0) & (ids < self.Eg), self.g2l[np.clip(ids, 0, self.Eg - 1)], -1)
        W = self.gate.astype(np.float16).astype(np.float64) if h16 else self.gate                 # mode H16 reads FP16 weights
        g, u = f32(16 * a * W[e, k[:, None]]), f32(8 * a * self.up[e, k[:, None]])
        if fault != "no BF16 gate and up":
            g, u = rn_bf16(g), rn_bf16(u)
        g, u = g.astype(np.float64), np.clip(u.astype(np.float64), -LIMIT, LIMIT)
        g = np.clip(g, -LIMIT, LIMIT) if fault == "symmetric gate clamp" else np.minimum(g, LIMIT)
        v = g / (1 + np.exp(-g)) * u
        return (v if fault == "route weight after down" else v * w), e

    def want(self, x, ids, w, h16, round_expert, out_bf16, fault=None):
        """The reference order: BF16 gate and up, BF16(w act), then BF16(y) or y of each slot, summed in FP32 in slot order."""
        v, e = self.act(x, ids, w, h16, fault)
        act = f32(v) if fault == "no BF16 activation" else rn_bf16(v)
        y = f32(act.astype(np.float64)[..., None] * self.down[e])                                 # [M, topk, H]
        if round_expert != (fault == "wrong term rounding"):
            y = rn_bf16(y)
        if fault in ("double route weight", "route weight after down"):
            y = f32(y * w[..., None])
        out = np.zeros((len(x), self.H), np.float32)
        for s in range(self.topk):
            on = (e[:, s] >= 0) & (w[:, s] != 0)
            out[on] = out[on] + y[on, s]
        if fault == "last pass only":
            out[:max(0, len(x) - 512)] = 0
        return rn_bf16(out) if out_bf16 or fault == "BF16 cast of the FP32 sum" else out


class Model:
    """The contract in NumPy, with at most one fault."""

    def __init__(self, fault=None):
        self.fault = fault

    def grouped(self, tr, k2, N):
        C = [codes(t, r) for t, r in zip(tr, k2)]
        K = C[0].shape[0]

        def run(x):
            M, G = len(x), len(C)
            order = [0, 2, 1, 3] if self.fault == "swapped groups" else [0] * 4 if self.fault == "every group reads group 0" else range(G)
            stride = K if self.fault == "row stride of one group" else G * K
            row = np.arange(M)[:, None] * stride + np.arange(K)
            return np.concatenate([f32(x.reshape(-1)[row + g * K].astype(np.float64) @ c) for g, c in zip(order, C)], 1)
        return run

    def moe(self, c, round_expert):
        return lambda x, ids, w, h16, out_bf16, small=False: c.want(x, ids, w, h16, round_expert, out_bf16, self.fault)

    def dispatch(self, local, total, topk, H, I, reference):
        def run(M):
            h16 = h16_rule(M, topk, local, total, reference, self.fault)
            return moe_bytes(local, M, H, I, topk, h16), h16
        return run

    def pair(self, planes, args, round_expert):
        """Both experts of the cancellation case in one plan, and each alone on its rank: the activation is 1, so y is the scaled codeword."""
        y = [f32(codes(tr[2], 8)[args["c"], args["h"]] * float(sv[2][args["h"]])) for tr, sv in planes]
        if round_expert != (self.fault == "wrong term rounding"):
            y = [rn_bf16(v) for v in y]
        return float(y[0] + y[1]), [float(v) for v in y]


class Gpu:
    def __init__(self):
        import torch
        import pqx_ext
        self.torch, self.pqx, self.dev = torch, pqx_ext, torch.device("cuda", 0)

    def t(self, a, dtype=None):
        return self.torch.from_numpy(np.ascontiguousarray(a).copy()).to(self.dev, dtype)

    def work(self, n):
        return self.torch.full((max(n, 256),), 0xFF, dtype=self.torch.uint8, device=self.dev)

    def grouped(self, tr, k2, N):
        torch = self.torch
        ones = torch.ones(max(16 * tr[0].shape[0], N), dtype=torch.bfloat16, device=self.dev)
        su, sv = ones[:16 * tr[0].shape[0]], ones[:N]                    # every leaf shares one su and one sv
        plan = self.pqx.Urtq1LinearPlan([self.t(t) for t in tr], [su] * len(tr), [sv] * len(tr), list(k2), grouped=True)

        def run(x):
            out = torch.empty(len(x), len(tr) * N, device=self.dev)
            plan.run_into(self.t(x, torch.bfloat16), out, self.work(plan.workspace_bytes(len(x), -1)), None)
            return out.cpu().numpy()
        self.last = plan
        return run

    def plan(self, tr, su, sv, codec, k2, g2l, H, I, topk, limit, **kw):
        n, dt = len(tr), self.torch.float16
        shared = [self.t(s, dt) for s in su]
        return self.pqx.Urtq1MoePlan([self.t(t) for t in tr], [shared[i % 3] for i in range(n)], [self.t(s, dt) for s in sv], codec, k2, [0] * n,
                                     self.t(g2l), H, I, topk, "silu", limit, **kw)

    def moe(self, c, round_expert):
        plan = self.plan(c.tr, c.su, c.sv, [c.gate_codec, 1, 1] * c.E, list(c.k2) * c.E, c.g2l, c.H, c.I, c.topk, LIMIT, reference=True,
                         round_expert_bf16=round_expert)

        def run(x, ids, w, h16, out_bf16, small=False):
            torch = self.torch
            need = moe_bytes(c.E, len(x), c.H, c.I, c.topk, h16, 512 if small else 2048)
            assert small or plan.workspace_bytes(len(x)) == need, "the plan chose the other mode"
            out = torch.empty(len(x), c.H, dtype=torch.bfloat16 if out_bf16 else torch.float32, device=self.dev)
            plan.run_into(self.t(x, torch.bfloat16), self.t(ids), self.t(w), out, self.work(need))
            return out.float().cpu().numpy()
        self.last = plan
        return run

    def dispatch(self, local, total, topk, H, I, reference):
        torch = self.torch
        tr, su, sv = self.t(rand_trellis(np.random.default_rng(1), H, I, 4)), torch.ones(H, device=self.dev).half(), torch.ones(I, device=self.dev).half()
        g2l = torch.where(torch.arange(total, device=self.dev) < local, torch.arange(total, device=self.dev), -1)
        n = 3 * local
        plan = self.pqx.Urtq1MoePlan([tr] * n, [su] * n, [sv] * n, [1] * n, [4] * n, [0] * n, g2l, H, I, topk, "silu", LIMIT, reference=reference)

        def run(M):
            x, out = torch.ones(M, H, dtype=torch.bfloat16, device=self.dev), torch.empty(M, H, dtype=torch.bfloat16, device=self.dev)
            ids = torch.arange(M * topk, dtype=torch.int32, device=self.dev).view(M, topk) % total
            work = self.work(plan.workspace_bytes(M))
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                plan.run_into(x, ids, torch.ones(M, topk, device=self.dev), out, work)
                torch.cuda.synchronize()
                time.sleep(0.005)                                          # the ROCm profiler needs time to flush
            names = [e.name for e in prof.events() if "urtq_moe" in e.name]
            assert names, "the profiler saw no kernel"
            return plan.workspace_bytes(M), any("urtq_moe_gu_mma" in n for n in names)
        return run

    def pair(self, planes, args, round_expert):
        torch, dim = self.torch, args["dim"]
        x = np.zeros((1, dim), np.float32)
        x[0, args["k"]] = 1

        def run(part):
            E = len(part)
            plan = self.plan([t for p in part for t in p[0]], [np.ones(dim, np.float32)] * 3, [s for p in part for s in p[1]], [1] * 3 * E, [8] * 3 * E,
                             np.arange(E), dim, dim, E, 0.0, reference=True, round_expert_bf16=round_expert)
            out = torch.empty(1, dim, device=self.dev)
            plan.run_into(self.t(x, torch.bfloat16), torch.arange(E, device=self.dev)[None], torch.full((1, E), 0.5, device=self.dev), out,
                          self.work(plan.workspace_bytes(1)))
            return float(out[0, args["h"]])
        return run(planes), [run([p]) for p in planes]


# ---------------------------------------------------------------- the checks: each returns {case: passed}
def check_grouped(b):
    """wo_a: eight groups, four for each rank. Every group of a row has another hot channel and another input scale."""
    rng, res = np.random.default_rng(20261225), {}
    shapes = [(256, 64, (k2,) * 8, (1, 2, 3, 4, 8, 9, 16, 17, 32, 64, 128, 300, 600)) for k2 in RATES]
    shapes += [(256, 64, (2, 16, 5, 9, 8, 3, 12, 7), (1, 8, 12, 64, 300)), (4096, 128, (8,) * 8, (1, 8, 16, 64, 300))]
    for K, N, k2, Ms in shapes:
        tr = [rand_trellis(rng, K, N, r) for r in k2]
        for rank in (0, 1):
            part = slice(4 * rank, 4 * rank + 4)
            run, C = b.grouped(tr[part], k2[part], N), [codes(t, r) for t, r in zip(tr[part], k2[part])]
            for M in Ms:
                x, ch = np.zeros((M, 4, K), np.float32), np.stack([rng.permutation(K)[:4] for _ in range(M)])
                x[np.arange(M)[:, None], np.arange(4), ch] = 2.0 ** np.arange(4)
                want = np.concatenate([2.0 ** g * C[g][ch[:, g]] for g in range(4)], 1)
                res[f"K={K} k2={k2[part]} g{4 * rank}..g{4 * rank + 3} M={M}"] = bool(np.array_equal(run(x.reshape(M, 4 * K)), f32(want)))
    return res


def check_moe(b):
    """Both reference modes through the direct, fused, routed, staged, 128-column and H16 kernels, with tails beyond a 512-row pass."""
    rng, res = np.random.default_rng(41), {}
    for name, kw, Ms in (("k2 <= 8", dict(E=64, Eg=64, H=128, I=128, topk=4, k2=(5, 8, 6)), (1, 2, 4, 8, 9, 48, 49, 64, 513, 1100)),
                         ("k2 > 8, half of the experts", dict(E=16, Eg=32, H=256, I=192, topk=4, k2=(9, 12, 10)), (3, 8, 24, 25, 600)),
                         ("legacy gate", dict(E=8, Eg=8, H=128, I=128, topk=3, k2=(8, 5, 11), gate_codec=0), (4, 8, 40))):
        case = MoeCase(rng, **kw)
        for round_expert in (True, False):
            run = b.moe(case, round_expert)
            for M in Ms:
                x, ids, w, h16 = case.draw(rng, M)
                for out_bf16 in ((True, False) if round_expert else (False,)):
                    want, key = case.want(x, ids, w, h16, round_expert, out_bf16), f"{name}, round={round_expert}, M={M}, bf16={out_bf16}"
                    got = run(x, ids, w, h16, out_bf16)
                    res[key] = bool(np.array_equal(got, want))
                    if M > 512:
                        res[key + ", 512-row passes"] = bool(np.array_equal(run(x, ids, w, h16, out_bf16, small=True), want))
                    if M >= 40 and not out_bf16:                          # the data separates every fault, on the GPU too
                        for f in FAULTS["moe"]:
                            if (M > 512 or f != "last pass only"):
                                res[f"{key}: is not '{f}'"] = not np.array_equal(got, case.want(x, ids, w, h16, round_expert, out_bf16, f))
    return res


def check_cancellation(b):
    """Two terms 1 + 2^-9 and -1. RN_BF16 of each term gives 0; the FP32 terms give 2^-9, in one plan and over two ranks."""
    rng, dim = np.random.default_rng(9), 128
    while True:
        gu, dn = rand_trellis(rng, dim, dim, 8), rand_trellis(rng, dim, dim, 8)
        G, D = codes(gu, 8), codes(dn, 8)
        hit = [(k, c, h) for k, c in np.argwhere(np.abs(G) == 0.125) for h in np.flatnonzero(np.abs(D[c]) == 0.125)[:1]]
        if hit:
            break
    k, c, h = map(int, hit[0])
    planes = []
    for target in (1 + 2.0 ** -9, -1.0):                                  # gate 32, up 2^-4 and w 0.5 give the activation 1
        sv = [np.zeros(dim, np.float32) for _ in range(3)]
        sv[0][c], sv[1][c], sv[2][h] = 32 / G[k, c], 2.0 ** -4 / G[k, c], target / D[c, h]
        planes.append(([gu, gu, dn], sv))
    args, res = {"k": k, "c": c, "h": h, "dim": dim}, {}
    for round_expert, want, parts in ((True, 0.0, [1.0, -1.0]), (False, 2.0 ** -9, [1 + 2.0 ** -9, -1.0])):
        both, ranks = b.pair(planes, args, round_expert)
        res[f"round={round_expert}: one plan"] = both == want
        res[f"round={round_expert}: two ranks"] = ranks == parts and ranks[0] + ranks[1] == want
    return res


def check_dispatch(b):
    """384 experts, topk 6: reference plans change to H16 at 193 rows; plans without it at 257 (384 local) and 129 (192 local)."""
    res = {}
    for reference in (True, False):
        for local in (384, 192):
            run, first = b.dispatch(local, 384, 6, 128, 128, reference), 193 if reference else 257 if local == 384 else 129
            for M in (8, 128, 129, 192, 193, 256, 257):
                res[f"reference={reference}, local={local}, M={M}"] = run(M) == (moe_bytes(local, M, 128, 128, 6, M >= first), M >= first)
    return res


CHECKS = {"grouped": check_grouped, "moe": check_moe, "cancellation": check_cancellation, "dispatch": check_dispatch}


def refused(fn, rule):
    try:
        fn()
    except (RuntimeError, ValueError, TypeError) as e:
        return rule in str(e)
    return False


def check_binding():
    """Options that the constructors refuse before they read a tensor."""
    import torch
    import pqx_ext
    P, none = pqx_ext.Urtq1MoePlan, ([], [], [], [], [], [], torch.zeros(1, dtype=torch.int64), 128, 128, 1)
    versions = [pqx_ext, pqx_ext._urtq]
    assert all(type(m.URTQ1_ABI_VERSION) is int and m.URTQ1_ABI_VERSION == 1 and m.URTQ1_ABI_VERSIONS == (1, 2) for m in versions)
    one = torch.ones(16, dtype=torch.float16)
    tr = lambda width: torch.zeros((1, 1, width), dtype=torch.int16)
    def linear(q, width):
        return pqx_ext.Urtq1LinearPlanV2([tr(width)], [one], [one], k4=[q])
    def moe(q, width):
        return pqx_ext.Urtq1MoePlanV2([tr(16), tr(width)], [one]*2, [one]*2, [1, 1], [0, 0],
                                      none[6], 16, 16, 1, "relu2_no_mul", 0.0, k4=[4, q])
    from pqx_ext import encode
    ws = pqx_ext.urtq_trellis_search_workspace_bytes_k4
    assert ws is encode.urtq_trellis_search_workspace_bytes_k4
    assert refused(lambda: ws(1, 2), "incompatible")
    assert refused(lambda: pqx_ext.Urtq1LinearPlanV2([tr(8)], [one], [one], [2]), "incompatible")
    for q in (*range(-1, 36), 2**62):
        valid = q in (2, 3, 5, 7) or q in {2*k for k in RATES}
        for plan in (linear, moe):
            if valid:
                assert refused(lambda: plan(q, 4*q), "device tensor"), (plan, q)
                assert refused(lambda: plan(q, 4*q+1), "trellis dim 2"), (plan, q)
            else:
                assert refused(lambda: plan(q, 16), "invalid k4"), (plan, q)
        if valid:
            expected = ((64*min(q, 4)+1)*4096 if q in (2, 3, 5, 7)
                        else encode.urtq_trellis_search_workspace_bytes(1, q//2))
            assert ws(257, k4=q) == 256*expected
            assert ws(0, k4=q) == 0
        else:
            assert refused(lambda: ws(1, k4=q), "invalid k4")
            assert refused(lambda: pqx_ext.urtq_pack_k4(one, one, k4=q), "invalid k4")
            assert refused(lambda: pqx_ext.urtq_trellis_search_k4(*([one]*5), k4=q), "invalid k4")
        if q not in RATES:
            assert refused(lambda: pqx_ext.Urtq1LinearPlan([tr(16)], [one], [one], [q]), "k2 must")
            assert refused(lambda: P([tr(16)]*2, [one]*2, [one]*2, [1]*2, [2, q], [0]*2, none[6],
                                      16, 16, 1, "relu2_no_mul", 0.0), "k2 must")
            assert refused(lambda: encode.urtq_trellis_search_workspace_bytes(1, q), "k2 must")
            assert refused(lambda: encode.urtq_pack(one, q, one), "k2 must")
            assert refused(lambda: encode.urtq_trellis_search(one, one, q, one, one, one), "k2 must")
    return {"signature: grouped": "grouped: bool = False" in pqx_ext.Urtq1LinearPlan.__init__.__doc__,
            "signature: reference": "reference: bool = False, round_expert_bf16: bool = True" in P.__init__.__doc__,
            "round_expert_bf16=False without reference": refused(lambda: P(*none, "silu", 0.0, round_expert_bf16=False), "needs reference=True"),
            "reference with relu2": refused(lambda: P(*none, "relu2_no_mul", 0.0, reference=True), "need silu"),
            "accepted options reach the plane rule": all(refused(lambda kw=kw: P(*none, "silu", 10.0, **kw), "entries, R = 3") for kw in (
                {}, {"reference": True}, {"reference": True, "round_expert_bf16": False}))}


def check_refusals(gpu):
    torch = gpu.torch
    rng = np.random.default_rng(3)
    gpu.grouped([rand_trellis(rng, 256, 64, 4) for _ in range(4)], [4] * 4, 64)
    g, z = gpu.last, lambda *s, dt=torch.bfloat16: torch.zeros(*s, dtype=dt, device=gpu.dev)
    tr, one = gpu.t(rand_trellis(rng, 256, 256, 4)), torch.ones(256, dtype=torch.bfloat16, device=gpu.dev)
    plan = gpu.pqx.Urtq1LinearPlan
    grouped = plan([tr], [one], [one], [4], grouped=True)
    multi = plan([tr, tr], [one, one], [one, one], [4, 4])
    columns = lambda p: p.columns_into(z(1, 256), z(4, dt=torch.int32), z(1, 4), gpu.work(256), None)
    case = MoeCase(rng, 2, 2, 128, 128, 2, (4, 4, 4))
    x, ids, w, _ = case.draw(rng, 4)
    gpu.moe(case, False)
    p = gpu.last
    call = lambda dt: p.run_into(gpu.t(x, torch.bfloat16), gpu.t(ids), gpu.t(w), z(4, 128, dt=dt), gpu.work(p.workspace_bytes(4)))
    call(torch.float32)
    return {"partial sums into BF16": refused(lambda: call(torch.bfloat16), "out has dtype"),
            "grouped: x of one leaf": refused(lambda: g.run_into(z(2, 256), z(2, 256), gpu.work(1 << 16), None), "x dim 1 is 256, want 1024"),
            "grouped: low-bit activation": refused(lambda: plan([tr], [one], [one], [4], act=["fp8_e4m3"], grouped=True), "runs A16"),
            "grouped: selected columns": refused(lambda: columns(grouped), "not supported on a grouped plan"),
            "grouped: column workspace": refused(lambda: grouped.workspace_bytes(1, 4), "not supported on a grouped plan"),
            "multi-leaf: selected columns": refused(lambda: columns(multi), "single-leaf plan"),
            "multi-leaf: column workspace": refused(lambda: multi.workspace_bytes(1, 4), "single-leaf plan")}


def check_k4():
    oracle = runpy.run_path(str(Path(__file__).with_name("urtq_oracle.py")))
    golden = json.loads(Path(__file__).with_name("urtq_k4_vectors.json").read_text())
    result = {}
    for q in oracle["K4_RATES"]:
        vector = oracle["vector_k4"](q)
        if str(q) in golden:
            assert vector == golden[str(q)], (q, vector)
        wire = np.frombuffer(bytes.fromhex(vector["encoded_hex"]), "<u4")
        if q not in oracle["K4_NEW"]:
            legacy = codes(wire.view("<i2").reshape(1, 1, -1), q//2).astype("<f2")
            assert hashlib.sha256(legacy.tobytes()).hexdigest() == vector["roundtrip_f16"]
        result[f"k4={q}"] = True
    search = oracle["search_k4"]
    zero = np.zeros(256, dtype="f")
    assert not search(zero, zero, 2).any()
    for value in (np.nan, np.inf, -np.inf):
        assert refused(lambda: search(zero + value, zero, 2), "invalid input")
    assert refused(lambda: search(zero, zero-1, 3), "gain")
    print("PQX 1.1 passed 18 rates and all five Gate 0 vectors")
    return result


def self_test():
    """Every check passes on the contract, and fails on each of its faults."""
    res = check_k4()
    for name, check in CHECKS.items():
        good = check(Model())
        res[f"{name}: the contract passes"] = all(good.values())
        for fault in FAULTS[name]:
            res[f"{name}: finds '{fault}'"] = not all(check(Model(fault)).values())
        print(f"{name}: {len(good)} cases, {len(FAULTS[name])} faults; failed: {[k for k, v in good.items() if not v][:5]}", flush=True)
    return res


def test_model():
    assert all(self_test().values())


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--binding", action="store_true")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.self_test:
        tests = {"self_test": self_test()}
    elif a.binding:
        tests = {"binding": check_binding()}
    else:
        gpu = Gpu()
        with gpu.torch.inference_mode():
            tests = {"binding": check_binding(), "refusals": check_refusals(gpu), **{n: c(gpu) for n, c in CHECKS.items()}}
    bad = {n: [k for k, v in t.items() if v is not True] for n, t in tests.items()}
    ok = all(tests.values()) and not any(bad.values())
    for n, t in tests.items():
        print(("PASS " if t and not bad[n] else "FAIL ") + f"{n}: {len(t) - len(bad[n])} of {len(t)}", *bad[n][:20], sep="\n  ")
    if a.out:
        with open(a.out, "w") as f:
            json.dump({"tests": tests, "all_pass": ok}, f, indent=1)
    print("URTQ_REFERENCE_" + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
