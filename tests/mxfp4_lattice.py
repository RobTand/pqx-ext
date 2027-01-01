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
    act = (np.arange(130*k).reshape(130, k) % 5 - 2).astype("f")
    product = act.astype("d") @ expected.T
    noise = torch.randn(130, k, device="cuda", generator=torch.Generator("cuda").manual_seed(44))
    for dtype in (torch.float16, torch.bfloat16):
        out = torch.full((n, k), torch.nan, device="cuda", dtype=dtype)
        plan.decode_into(out)
        assert out.float().cpu().numpy().tobytes() == expected.tobytes()
        x = torch.tensor(act, device="cuda", dtype=dtype)
        inexact = None
        for m in (130, 128, 33, 32, 17, 16, 7, 1):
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
    alias = torch.empty((8, n), device="cuda")
    refuse([(lambda: pq.Mxfp4LatticePlan(tr, plane[:-1]), "invalid MXL1 plane"),
            (lambda: pq.Mxfp4LatticePlan(tr, plane.clone().zero_()), "invalid MXL1 plane"),
            (lambda: pq.mxfp4_plane(torch.from_numpy(scales), torch.from_numpy(packed[:, :-1].copy())), "packed CPU I8 or U8"),
            (lambda: plan.decode_into(torch.empty((k, n), dtype=torch.float16, device="cuda").T), "contiguous"),
            (lambda: plan.run_into(alias.view(torch.float16).flatten()[:8*k].view(8, k), alias), "overlaps an input")])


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
        import pqx_ext as pq
        if pq.urtq1_target(0) == "sm_121a":
            assert oracle["v9q"](None, None)["pass"]
            print("PASS ABI 2 V9q")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    main(parser.parse_args().gpu)
