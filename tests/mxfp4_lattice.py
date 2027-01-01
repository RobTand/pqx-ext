"""MXL1 ring oracle. Run with --gpu on a native wheel for exact checks of the plans, and of the encoder on SM121."""
# SPDX-License-Identifier: MIT
import argparse
from pathlib import Path
import runpy

import numpy as np

oracle = runpy.run_path(str(Path(__file__).with_name("urtq_oracle.py")))
slots = oracle["slot_map"]()
columns = np.argsort(slots.ravel()) % 16
RATES = oracle["MXL1_WIDTHS"]


def source(rng, k, n):
    scales = rng.integers(120, 122, (n, k//32), dtype="u1")
    for t in {0, 5, 31, 32, 34, 39, *range(61, k*n//512, 137)}.intersection(range(k*n//512)):
        col, row = divmod(t, n//16)
        scales[row*16:row*16+2, col] = 119, 123
    packed = rng.integers(0, 256, (n, k//2), dtype="u1")
    # Give exponent 123 a low RMS. Only the reach floor can emit both extremes.
    packed.reshape(n, k//32, 16)[scales == 123] = 0x80
    stretches = oracle["mxfp4_stretches"](packed, scales)
    assert stretches[123] == 3.53125/16
    assert set(oracle["mxfp4_book"](123, stretches[123])*16) == set(np.r_[oracle["E2M1"], -oracle["E2M1"]])
    return scales, packed, stretches


def make_plane(scales, packed, stretches):
    import pqx_ext as pq
    import torch
    plane = pq.mxfp4_plane(torch.from_numpy(scales), torch.from_numpy(packed.view("i1")))
    table = plane[8:8+2*(max(stretches)-min(stretches)+1)].numpy().view("<f4")
    np.testing.assert_array_equal(table, [stretches.get(e, 0) for e in range(min(stretches), max(stretches)+1)])
    return plane


def reference(x, gain, exponents, stretches, q):
    """Independent FP32 two-pass search for the dyadic test vectors. Return the wire and its decoded slots."""
    widths = RATES[q] * 64
    exp = exponents[columns]
    books = {e: oracle["mxfp4_book"](e, stretches[e]) for e in np.unique(exp)}
    history = [None] * 256
    raw = np.empty(256, "u2")
    boundary = None
    for roll in (128, 0):
        prev = np.zeros(65536 >> widths[0], "f")
        if boundary is not None:
            prev.fill(np.inf)
            prev[boundary] = 0
        for i in range(256):
            r = (i + roll) % 256
            delta = (books[exp[r]].astype("d") * gain[r] - np.float32(x[r]*gain[r])).astype("f")
            loss = (np.repeat(prev, 1 << widths[r]) + delta.astype("d")**2).astype("f")
            candidates = loss.reshape(1 << widths[(r+1) % 256], -1)
            history[r] = candidates.argmin(0).astype("u1")
            prev = candidates.min(0)
        if roll:
            def key(s):
                rev = lambda v: int(f"{v & 31:05b}"[::-1], 2)
                return rev(s >> 5), rev(s), s >> 10
            end = min(map(int, np.flatnonzero(prev == prev.min())), key=key)
        else:
            end = boundary
        for r in reversed(range(256-roll)):
            raw[r] = end | (int(history[r][end]) << (16-widths[(r+1) % 256]))
            end = int(raw[r]) >> widths[r]
        assert roll or end == boundary
        boundary = end
    bits = "".join(f"{int(s) % (1 << w):0{w}b}" for s, w in zip(raw, widths))
    wire = np.frombuffer(int(bits, 2).to_bytes(8*q, "big"), ">u4").astype("<u4")
    circle = bits[-16:] + bits
    recovered = [int(circle[i:i+16], 2) for i in np.cumsum(widths)]
    np.testing.assert_array_equal(recovered, raw)
    return wire, np.array([books[e][s] for e, s in zip(exp, recovered)], "f")


def check_plan(tr, plane, expected):
    import torch
    import pqx_ext as pq
    plan = pq.Mxfp4LatticePlan(tr, plane)
    n, k = expected.shape
    # Integer combinations of the dyadic levels at exponents 119..123 are exact in FP32.
    top = 2048 if n*k < 1 << 17 else 130
    act = (np.arange(top*k).reshape(top, k) % 5 - 2).astype("f")
    product = act.astype("d") @ expected.T
    noise = torch.randn(top, k, device="cuda", generator=torch.Generator("cuda").manual_seed(44))
    for dtype in (torch.float16, torch.bfloat16):
        out = torch.full((n, k), torch.nan, device="cuda", dtype=dtype)
        plan.decode_into(out)
        assert out.float().cpu().numpy().tobytes() == expected.tobytes()
        x = torch.tensor(act, device="cuda", dtype=dtype)
        inexact = None
        for m in sorted({top, min(top, 1000), 130, 128, 33, 32, 17, 16, 7, 1}, reverse=True):
            y = torch.full((m, n), torch.nan, device="cuda")
            plan.run_into(x[:m], y)
            np.testing.assert_array_equal(y.cpu().numpy(), product[:m])
            # Each output has one accumulator chain in K order, so inexact sums do not depend on the rows of a call.
            plan.run_into(noise[:m].to(dtype), y)
            inexact = y if inexact is None else inexact
            assert y.isfinite().all() and torch.equal(y, inexact[:m])
    return plan


def refuse(calls):
    for call, rule in calls:
        assert oracle["refused"](call, rule), rule


def check_bound(tensors, build, run, owned):
    """A plan keeps its memory when a caller rebinds the tensors of build or those of resident_tensors(), and refuses a resized storage.
    The last owned resident tensors belong to the plan alone, and nobody can resize them."""
    import torch
    again, tensors = ([t.clone() for t in tensors] for _ in range(2))
    plan = build(*tensors)
    want = run(plan)
    for group in (plan.resident_tensors(), tensors):
        for t in group:
            try:
                t.set_(t.clone())
            except RuntimeError:                                        # a detached tensor refuses set_, but it takes other data
                t.data = t.data.clone()
        junk = [torch.full_like(t, 0x55) for t in group for _ in range(4)]       # these take every block that a rebind frees
        assert same(run(plan), want) and len(junk)
    plan = build(*again)
    kept = plan.resident_tensors()
    refuse([(lambda t=t: t.untyped_storage().resize_(0), "not resizable") for t in kept[len(kept) - owned:]])
    again[0].untyped_storage().resize_(2*again[0].nbytes)
    refuse([(lambda: run(plan), "was resized")])


def check_search(q, plane, x, gain, exps, refs, decode):
    """The encoder against the host reference. Return the packed words of all tiles."""
    import torch
    from pqx_ext import encode
    work = torch.full((encode.mxfp4_workspace_bytes(len(x), q),), 0xa5, dtype=torch.uint8, device="cuda")
    args = [torch.from_numpy(v).cuda() for v in (x, gain, exps)]
    args.extend([plane.cuda(), q, work])
    status = torch.zeros(1, device="cuda", dtype=torch.int32)
    codes, values = encode.mxfp4_search(*args, status=status)
    assert status.item() == 0
    for i, (bits, slots_out) in refs.items():
        assert codes[i].cpu().numpy().tobytes() == bits.tobytes()
        assert values[i].cpu().numpy().tobytes() == slots_out.tobytes()
    # Compare every tile across the 64-block cap with independent launches in reverse batch order.
    for i in reversed(range(0, len(x), 16)):
        work.fill_(0x5a)
        a, b = encode.mxfp4_search(*(v[i:i+16] for v in args[:3]), *args[3:])
        assert torch.equal(a, codes[i:i+16]) and torch.equal(b, values[i:i+16])
    expected = decode(codes)
    by_slot = values.cpu().numpy()[:, slots].reshape(expected.shape[1]//16, -1, 16, 16)
    assert by_slot.transpose(1, 3, 0, 2).tobytes() == expected.tobytes()
    for call in (lambda: encode.mxfp4_search(*args[:-1], work[:-1]),
                 lambda: encode.mxfp4_search(*args, status=work[:4].view(torch.int32)),
                 lambda: encode.mxfp4_search(*args[:3], work[:64].view(torch.int16), q, work)):
        try:
            call()
        except RuntimeError:
            continue
        raise AssertionError("accepted invalid size or alias")
    # The device validates each table lookup before it reads the entry.
    for bad in (args[3][:8], args[3].clone()):
        if bad.numel() > 8:
            bad[8:].zero_()
        status.fill_(16)
        a, b = encode.mxfp4_search(*args[:3], bad, q, work, status)
        assert status.item() == 17 and not a.any() and b.isnan().all()
    # One block searches several tiles, first all first passes. Bad tiles between them change nothing.
    many, bad = [v.repeat(3, 1) for v in args[:3]], torch.arange(3*len(x), device="cuda") * 7 % 5 < 2
    many[2][bad, 3] = 255
    status.zero_()
    a, b = encode.mxfp4_search(*many, *args[3:5], work.new_empty(encode.mxfp4_workspace_bytes(len(bad), q)), status)
    assert status.item() == 1 and not a[bad].any() and b[bad].isnan().all()
    assert torch.equal(a[~bad], codes.repeat(3, 1)[~bad]) and torch.equal(b[~bad], values.repeat(3, 1)[~bad])
    args[2][0, 0] = 255
    status.zero_()
    _, y = encode.mxfp4_search(*args, status=status)
    assert status.item() == 1 and y[0].isnan().all() and torch.equal(y[1:], values[1:])
    return codes


def device(q, scales, packed, stretches, x, gain, exps, refs):
    import torch
    import pqx_ext as pq
    target = pq.urtq1_target(0)
    assert target, "no native code for this device"
    n, k = len(scales), scales.shape[1]*32
    plane = make_plane(scales, packed, stretches)
    def decode(codes):
        return oracle["mxfp4_decode"](codes.view(k//16, n//16, 4*q).cpu().numpy().view("<u4"), q, scales, stretches)
    if target == "sm_121a":
        codes = check_search(q, plane, x, gain, exps, refs, decode)
    else:
        codes = torch.randint(-32768, 32768, (len(x), 4*q), dtype=torch.int16, device="cuda")
    tr = codes.view(k//16, n//16, 4*q)
    plan = check_plan(tr, plane, decode(codes))
    kept = plan.resident_tensors()
    assert len(kept) == 2 and kept[0].data_ptr() == tr.data_ptr() and kept[1].is_cuda and torch.equal(kept[1].cpu(), plane)
    def run(plan):
        y = torch.empty((3, n), device="cuda")
        plan.run_into(torch.eye(3, k, dtype=torch.bfloat16, device="cuda"), y)
        return y
    check_bound([tr], lambda t: pq.Mxfp4LatticePlan(t, plane), run, 1)
    alias = torch.empty((8, n), device="cuda")
    refuse([(lambda: pq.Mxfp4LatticePlan(tr, plane[:-1]), "invalid MXL1 plane"),
            (lambda: pq.Mxfp4LatticePlan(tr[:1, :1, :1].expand(16384, 16384, 32), plane), "exceeds one launch"),
            (lambda: pq.Mxfp4LatticePlan(tr, plane.clone().zero_()), "invalid MXL1 plane"),
            (lambda: pq.mxfp4_plane(torch.from_numpy(scales), torch.from_numpy(packed[:, :-1].copy())), "packed CPU I8 or U8"),
            (lambda: plan.decode_into(torch.empty((k, n), dtype=torch.float16, device="cuda").T), "contiguous"),
            (lambda: plan.run_into(alias.view(torch.float16).flatten()[:8*k].view(8, k), alias), "overlaps an input")])


def slot_act(gate, up, w, limit):
    """RN_BF16(w silu(min(RN_BF16(gate), limit)) clamp(RN_BF16(up))) in the FP32 operations of pqx_bf16_math.cuh. torch.silu has other bits."""
    import torch
    g, u = (v.bfloat16().float() for v in (gate, up))
    if limit:
        g, u = g.clamp(max=limit), u.clamp(-limit, limit)
    t = -g
    shifted = t * 1.44269502162933349609375 + 12582912.
    n = shifted - 12582912.
    r = (t - n * .693359375) - n * float(np.float32(-2.12194440e-4))
    p = torch.full_like(r, 1.98412701e-4)
    for c in (1.38888892e-3, 8.33333377e-3, 4.16666679e-2, 1.66666672e-1, .5, 1., 1.):
        p = p * r + float(np.float32(c))
    n = n.int()
    for half in (n >> 1, n - (n >> 1)):
        p = p * (half + 127 << 23).view(torch.float32)
    e = torch.where(t > 88.72283, torch.inf, p)
    silu = torch.where(g >= float(np.uint32(0x41851592).view("f4")), g, g / (1 + e))       # from 24 ln 2 on, 1 + exp(-g) is 1
    return (w * (silu * u)).bfloat16()


class Experts:
    """Random experts. Every matrix has its own rate, and the dense plans of the matrices give the reference terms."""

    def __init__(self, rng, e, total, h, i, topk):
        import torch
        import pqx_ext as pq
        self.e, self.total, self.h, self.i, self.topk = e, total, h, i, topk
        rates = [q for _ in range(e) for q in rng.permutation(list(RATES))][:3*e]
        self.tr, self.planes = [], []
        for j, q in enumerate(rates):
            k, n = (i, h) if j % 3 == 2 else (h, i)
            self.planes.append(make_plane(*source(rng, k, n)))
            self.tr.append(torch.from_numpy(rng.integers(0, 1 << 32, (k//16, n//16, 2*q), dtype="<u4").view("<i2")).cuda())
        self.map = np.full(total, -1)
        self.map[rng.permutation(total)[:e]] = np.arange(e)
        self.g2l = torch.from_numpy(self.map).cuda()
        self.random = torch.Generator("cuda").manual_seed(44)
        self.dense = [pq.Mxfp4LatticePlan(*m) for m in zip(self.tr, self.planes)]

    def plan(self, **kw):
        import pqx_ext as pq
        return pq.Mxfp4MoePlan(self.tr, self.planes, self.g2l, self.h, self.i, self.topk, **kw)

    def draw(self, rng, m, dtype, ids_type, w_type, kind="any"):
        """x, ids and weights. Every kind of inactive slot occurs: negative, past the map, remote, and the weights 0 and -0."""
        import torch
        x = rng.normal(size=(m, self.h)) * rng.choice([1, 40], (m, 1))
        ids = rng.integers(-1, self.total + 2, (m, self.topk))
        if kind == "one":
            ids[rng.random(ids.shape) < .9] = np.flatnonzero(self.map == 0)[0]
        if ids_type == torch.int64:
            ids[rng.random(ids.shape) < .05] = -1 << 40
            ids[rng.random(ids.shape) < .05] = (1 << 32) + np.flatnonzero(self.map == 0)[0]
        w = rng.uniform(-.2, 1.5, ids.shape) * (rng.random(ids.shape) > .1)
        return [torch.from_numpy(v).cuda().to(t) for v, t in ((x, dtype), (ids, ids_type), (w, w_type))]

    def terms(self, x, ids, w, before, limit, rounded):
        """The terms of the active slots from the dense products, and the old words of the others. Also the number of active slots."""
        import torch
        ids = ids.cpu().numpy().ravel()
        inside = (ids >= 0) & (ids < self.total)
        local = np.where(inside, self.map[np.where(inside, ids, 0)], -1)
        w = w.cpu().float().ravel()
        local[(w == 0).numpy()] = -1
        out = before.clone()
        def product(j, rows, n):
            y = torch.empty((len(rows), n), device="cuda")
            self.dense[j].run_into(rows, y)
            return y
        for e in np.unique(local[local >= 0]):
            s = torch.from_numpy(np.flatnonzero(local == e))
            rows = x[(s // self.topk).cuda()]
            gate, up = (product(3*e + role, rows, self.i).cpu() for role in (0, 1))
            y = product(3*e + 2, slot_act(gate, up, w[s, None], limit).cuda(), self.h)
            out[s.cuda()] = y.bfloat16().float() if rounded else y
        return out, int((local >= 0).sum())

    def words(self, m):
        """Arbitrary old words, many of them NaNs, for m rows of terms"""
        import torch
        return torch.randint(-1 << 31, 1 << 31, (m*self.topk, self.h), dtype=torch.int32, device="cuda", generator=self.random).view(torch.float32)


def same(a, b):
    import torch
    return torch.equal(a.view(torch.int32), b.view(torch.int32))


def check_moe(rng, rows, variants, *shape):
    import itertools
    import torch
    x = Experts(rng, *shape)
    types = itertools.cycle(itertools.product((torch.int32, torch.int64), (torch.float32, torch.bfloat16, torch.float16)))
    align = lambda b: -(-b // 256) * 256
    for limit, rounded in variants:
        plan = x.plan(limit=limit, round_expert_bf16=rounded)
        for m, dtype, kind in itertools.product(rows, (torch.bfloat16, torch.float16), ("any", "one")):
            inputs = x.draw(rng, m, dtype, *next(types), kind)
            s = min(m, 2048) * x.topk
            need = align((s//32 + min(s, x.e)) * 128) + align(2*s*x.i)
            assert plan.workspace_bytes(m) == need
            work = torch.full((need + 256,), 0xa5, dtype=torch.uint8, device="cuda")
            old = x.words(m + 1)                                        # one token more, which no call may change
            want, active = x.terms(*inputs, old[:m*x.topk], limit, rounded)
            got = old.clone()
            plan.run_into(*inputs, got[:m*x.topk], work[:need])
            assert same(got[:m*x.topk], want) and same(got[m*x.topk:], old[m*x.topk:]) and (work[need:] == 0xa5).all(), (shape, m, dtype, kind)
            assert active or m < 7
    print("PASS routed experts", shape, "rows", rows)
    return x


def check_nan_routes(rng):
    """A slot with a NaN weight is active. A slot with the weight 0 or -0, or with the id -1, is not."""
    import torch
    x = Experts(rng, 1, 1, 32, 32, 4)
    plan = x.plan()
    for m in (1, 2):                                                    # a block for each slot, then sorted chunks
        ids = torch.full((m, 4), -1, device="cuda")
        ids[0, :3] = 0
        for dtype in (torch.float32, torch.bfloat16, torch.float16):
            w = torch.tensor([[torch.nan, 0., -0., torch.nan]]*m, device="cuda", dtype=dtype)
            old, work = x.words(m), torch.empty(plan.workspace_bytes(m), dtype=torch.uint8, device="cuda")
            got = old.clone()
            plan.run_into(torch.ones((m, 32), device="cuda", dtype=torch.bfloat16), ids, w, got, work)
            assert got[0].isnan().all() and same(got[1:], old[1:]), (m, dtype)
    print("PASS routed NaN and zero weights")


def check_urtq_bound(x, routed):
    """The URTQ1 plans bind their tensors in the same way. Urtq1MoePlan keeps the map of its caller. All matrices share scales of ones here."""
    import torch
    import pqx_ext as pq
    words = [torch.randint(-1 << 15, 1 << 15, (*t.shape[:2], 48), dtype=torch.int16, device="cuda", generator=x.random) for t in x.tr]
    def build(ones, g2l, *tr):
        su, sv = ([ones[:16*t.shape[side]] for t in tr] for side in (0, 1))
        return pq.Urtq1MoePlanV2(tr, su, sv, [1]*len(tr), [0]*len(tr), g2l, x.h, x.i, x.topk, "silu", 10., True, False, k4=[12]*len(tr))
    def run(plan):
        y = torch.empty((len(routed[0]), x.h), device="cuda")
        plan.run_into(*routed, y, torch.empty(plan.workspace_bytes(len(y)), dtype=torch.uint8, device="cuda"))
        return y
    ones = torch.ones(max(x.h, x.i), dtype=torch.float16, device="cuda")
    check_bound([ones, x.g2l, *words], build, run, 1)
    def linear(plan):
        y = torch.empty((5, x.i), device="cuda")
        plan.run_into(routed[0], y, torch.empty(plan.workspace_bytes(5, -1), dtype=torch.uint8, device="cuda"))
        return y
    check_bound([ones, words[0]], lambda ones, t: pq.Urtq1LinearPlanV2([t], [ones[:x.h]], [ones[:x.i]], k4=[12]), linear, 0)


def check_moe_calls(rng, x):
    """Resident tensors, graph replays and refused calls of one group of experts"""
    import torch
    import pqx_ext as pq
    plan, e, n = x.plan(), x.e, 3*x.e
    wide = torch.cat([x.g2l, x.g2l])                                    # the plan charges 8 bytes for each global id, also for a view of more
    for p in (plan, pq.Mxfp4MoePlan(x.tr, x.planes, wide[:x.total], x.h, x.i, x.topk)):
        kept = p.resident_tensors()
        size = [t.untyped_storage().nbytes() for t in kept]
        assert [t.data_ptr() for t in kept[:n]] == [t.data_ptr() for t in x.tr] and size[:n] == [t.nbytes for t in x.tr]
        assert all(a.is_cuda and torch.equal(a.cpu(), b) for a, b in zip(kept[n:2*n], x.planes)) and size[n:2*n] == [p.nbytes for p in x.planes]
        assert torch.equal(kept[-2], x.g2l) and size[2*n:] == [8*x.total, 192*e] and len({t.untyped_storage().data_ptr() for t in kept}) == len(kept)
    routed, before = x.draw(rng, 5, torch.bfloat16, torch.int64, torch.float32), x.words(5)
    def run(plan):
        got = before.clone()
        plan.run_into(*routed, got, torch.empty(plan.workspace_bytes(5), dtype=torch.uint8, device="cuda"))
        return got
    check_bound([*x.tr, x.g2l], lambda *t: pq.Mxfp4MoePlan(t[:-1], x.planes, t[-1], x.h, x.i, x.topk), run, n + 2)
    check_urtq_bound(x, routed)
    for m in (1, 2, 40, 2050):                                          # a block for each slot, chunks, and two passes
        for dtype in (torch.bfloat16, torch.float16):
            inputs = x.draw(rng, m, dtype, torch.int64, torch.float32)
            got, work = x.words(m), torch.empty(plan.workspace_bytes(m), dtype=torch.uint8, device="cuda")
            plan.run_into(*inputs, got, work)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                plan.run_into(*inputs, got, work)
                refuse([(x.plan, "outside graph capture"), (lambda: pq.Mxfp4LatticePlan(x.tr[0], x.planes[0]), "outside graph capture")])
            for replay in range(4):
                for old, new in zip(inputs, x.draw(rng, m, dtype, torch.int64, torch.float32, "one" if replay == 2 else "any")):
                    old.copy_(new)
                before = x.words(m)
                got.copy_(before)
                work.fill_(0x5a)
                graph.replay()
                torch.cuda.synchronize()
                eager = before.clone()
                plan.run_into(*inputs, eager, torch.empty_like(work))
                assert same(got, eager) and same(got, x.terms(*inputs, before, 10., True)[0]), (m, dtype, replay)
    m = 9
    a, ids, w = x.draw(rng, m, torch.bfloat16, torch.int32, torch.float32)
    got, work = x.words(m), torch.empty(plan.workspace_bytes(m) + 256, dtype=torch.uint8, device="cuda")
    assert not oracle["quiet_call"](lambda: plan.run_into(a, ids, w, got, work))["allocations"]
    assert oracle["quiet_call"](lambda: plan.run_into(a[:0], ids[:0], w[:0], got[:0], work[:0]))["quiet"] and plan.workspace_bytes(0) == 0
    need = plan.workspace_bytes(m)
    run = lambda *new: plan.run_into(*(new + (a, ids, w, got, work)[len(new):]))
    shared = torch.empty(got.numel() + work.numel()//4, device="cuda")
    slab = torch.empty(work.numel() + x.tr[0].nbytes, dtype=torch.uint8, device="cuda")       # a work buffer with a trellis in it
    inner = pq.Mxfp4MoePlan([slab[work.numel():].view(torch.int16).view_as(x.tr[0]), *x.tr[1:]], x.planes, x.g2l, x.h, x.i, x.topk)
    make = lambda tr=x.tr, planes=x.planes, g2l=x.g2l, h=x.h, i=x.i, topk=x.topk, **kw: pq.Mxfp4MoePlan(tr, planes, g2l, h, i, topk, **kw)
    twice, past, low, lost = (x.g2l.clone() for _ in range(4))
    twice[(x.g2l < 0).nonzero()[0]], past[0], low[0], lost[(x.g2l == e-1).nonzero()[0]] = 0, e, -2, -1
    refuse([(lambda: plan.workspace_bytes(-1), "rows must be >= 0"),
            (lambda: run(a, ids, w, got, work[:need-1]), "the call needs"), (lambda: run(a, ids, w, got, work[16:]), "256 B aligned"),
            (lambda: run(a, ids, w, got, work[:need].view(2, -1)), "dims"), (lambda: run(a, ids, w, got, work.cpu()), "must be on cuda"),
            (lambda: run(shared.view(torch.bfloat16)[:a.numel()].view_as(a), ids, w, shared[:got.numel()].view_as(got)), "overlaps an input"),
            (lambda: run(a, ids, w, shared[:got.numel()].view_as(got), shared.view(torch.uint8)[:work.numel()]), "written buffers overlap"),
            (lambda: inner.run_into(a, ids, w, got, slab), "overlaps an input"),
            (lambda: run(a.float()), "x has dtype"), (lambda: run(a[:, :-32]), "x dim 1"), (lambda: run(a, ids.float()), "ids has dtype"),
            (lambda: run(a.T.contiguous().T), "contiguous"),
            (lambda: run(a, ids[:-1]), "ids dim 0"), (lambda: run(a, ids, w.double()), "weights has dtype"),
            (lambda: run(a, ids, w, got.half()), "terms has dtype"), (lambda: run(a, ids, w, got[:-1]), "terms dim 0"),
            (lambda: make(x.tr[:-1]), "give (w1, w3, w2)"), (lambda: make(planes=x.planes[1:]), "give (w1, w3, w2)"), (lambda: make([], []), "give (w1, w3, w2)"),
            (lambda: make(h=x.h + 16), "multiples of 32"), (lambda: make(i=0), "multiples of 32"), (lambda: make(h=x.h + 32), "trellis dim"),
            (lambda: make(h=32, i=2147483616), "exceeds one launch"), (lambda: make(h=2147483616, i=32), "exceeds one launch"),
            (lambda: make(topk=0), "topk must"), (lambda: make(topk=33), "topk must"),
            *((lambda v=v: make(limit=v), "limit must") for v in (-1., -1e-60, 1e-60, 1e39, float("inf"), float("nan"))),
            (lambda: make(g2l=twice), "appears twice"), (lambda: make(g2l=past), "not -1 or a local"), (lambda: make(g2l=low), "not -1 or a local"),
            (lambda: make(g2l=x.g2l.int()), "g2l has dtype"), (lambda: make(g2l=x.g2l.cpu()), "must be on cuda"),
            (lambda: make(g2l=x.g2l[:0]), "leaves out a local"), (lambda: make(g2l=lost), "leaves out a local"),
            (lambda: make(x.tr[:3]*2, x.planes[:3]*2, torch.tensor([0, -1], device="cuda")), "leaves out a local"),
            (lambda: make([t[..., :-4] if t is x.tr[0] else t for t in x.tr]), "MXL1" if x.tr[0].shape[2] in (32, 40, 48) else "contiguous"),
            (lambda: make(planes=[x.planes[0][:-1], *x.planes[1:]]), "invalid MXL1 plane"),
            (lambda: make(planes=[x.planes[0].cuda(), *x.planes[1:]]), "CPU I16 plane")])
    print("PASS routed resident tensors, graph replays and refusals")


def main(gpu):
    rng = np.random.default_rng(44)
    k, n = 128, 160
    scales, packed, stretches = source(rng, k, n)
    exps = scales.T.repeat(2, axis=0).reshape(-1, 16).copy()
    for q in RATES:
        x = rng.integers(-24, 25, (len(exps), 256)).astype("f") / 256
        gain = rng.integers(1, 9, x.shape).astype("f") / 8
        gain[-1] = 0
        refs = {i: reference(x[i], gain[i], exps[i], stretches, q) for i in (0, 5, 61, 64, 66, 79)}
        assert not refs[79][0].any()
        words = np.zeros((k//16, n//16, 2*q), "<u4")
        for i, (wire, _) in refs.items():
            words.reshape(-1, 2*q)[i] = wire
        decoded = oracle["mxfp4_decode"](words, q, scales, stretches)
        for i, (_, values) in refs.items():
            r, c = divmod(i, n//16)
            np.testing.assert_array_equal(decoded[16*c:16*c+16, 16*r:16*r+16], values[slots].T)
        if gpu:
            device(q, scales, packed, stretches, x, gain, exps, refs)
        print("PASS", q, "GPU" if gpu else "CPU")
    if gpu:
        import torch
        # The small shapes end inside a K step and inside a group of four N tiles. check_plan ends inside a row block.
        for k, n in ((5120, 2304), (2304, 5120), *((k, n) for k in (32, 96, 416) for n in (16, 80))):
            scales, packed, stretches = source(rng, k, n)
            plane = make_plane(scales, packed, stretches)
            for q in RATES:
                words = rng.integers(0, 1 << 32, (k//16, n//16, 2*q), dtype="<u4")
                expected = oracle["mxfp4_decode"](words, q, scales, stretches)
                check_plan(torch.from_numpy(words.view("<i2")).cuda(), plane, expected)
                print("PASS", k, n, q, "FP16 and BF16")
        every = [(10., True), (10., False), (0., True), (0., False)]
        rows = (0, 1, 2, 7, 16, 33, 128, 2050)
        x = check_moe(rng, rows, every, 6, 9, 128, 96, 3)               # the inputs end inside a K step, the outputs inside a group of 64
        check_moe(rng, (1, 7, 16, 33), every[:2], 64, 70, 96, 32, 2)    # 7 rows give each slot its own block, 16 rows share chunks
        check_moe(rng, (1, 2, 33), every[1:3], 1, 1, 32, 160, 1)
        check_moe(rng, (1, 40), every[:1], 2, 4, 416, 1056, 8)
        check_moe_calls(rng, x)
        check_nan_routes(rng)
        import pqx_ext as pq
        if pq.urtq1_target(0) == "sm_121a":
            assert oracle["v9q"](None, None)["pass"]
            print("PASS ABI 2 V9q")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    main(parser.parse_args().gpu)
