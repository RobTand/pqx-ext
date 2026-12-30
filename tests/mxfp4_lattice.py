"""MXL1 ring oracle. Run with --gpu on a native SM121 wheel for exact device checks."""
# SPDX-License-Identifier: MIT
import argparse
from pathlib import Path
import runpy

import numpy as np

RATES = {8: (2, 2, 2, 2), 10: (2, 3, 2, 3), 12: (3, 3, 3, 3),
         13: (4, 3, 3, 3), 14: (3, 4, 3, 4), 15: (4, 4, 4, 3)}
oracle = runpy.run_path(str(Path(__file__).with_name("urtq_oracle.py")))
slots = oracle["slot_map"]()
columns = np.argsort(slots.ravel()) % 16
cubic = oracle["cubic_k4"]()[0].astype("f")
levels = np.array([0, .5, 1, 1.5, 2, 3, 4, 6], "f")


def table(exponent, stretch):
    scale = 2. ** (int(exponent) - 127)
    signed = cubic * np.float16(stretch)
    # Visit even significands first so argmin breaks exact ties to even.
    grid = levels[[0, 2, 4, 6, 1, 3, 5, 7]] * scale
    v = grid[np.abs(np.abs(signed[:, None]) - grid).argmin(1)]
    return np.where(v == 0, 0, np.copysign(v, signed))


def reference(x, gain, exponents, stretch, q):
    """Independent FP32 two-pass search for the dyadic test vectors. Return the wire and its decoded slots."""
    widths = RATES[q] * 64
    exp = exponents[columns]
    books = {e: table(e, stretch) for e in np.unique(exp)}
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


def device(q, x, gain, exps, stretch, wire, decoded):
    import torch
    import pqx_ext as pq
    from pqx_ext import encode
    assert pq.urtq1_target(0) == "sm_121a"
    to_gpu = lambda a: torch.from_numpy(a).cuda()
    plane = pq.mxfp4_plane(torch.from_numpy(exps[:2].reshape(32, 1)), stretch)
    work = torch.empty(encode.mxfp4_workspace_bytes(len(x), q), dtype=torch.uint8, device="cuda")
    args = [to_gpu(x), to_gpu(gain), to_gpu(exps), stretch, q, work]
    packed, values = encode.mxfp4_search(*args)
    assert packed.cpu().numpy().tobytes() == wire.tobytes()
    assert values.cpu().numpy().tobytes() == decoded.tobytes()
    tr = packed.view(2, -1, 4*q)
    plan = pq.Mxfp4LatticePlan(tr, plane)
    expected = decoded[:, slots].reshape(2, -1, 16, 16).transpose(1, 3, 0, 2).reshape(-1, 32)
    for dtype in (torch.float16, torch.bfloat16):
        out = torch.empty(expected.shape, device="cuda", dtype=dtype)
        plan.decode_into(out)
        assert out.float().cpu().numpy().tobytes() == expected.tobytes()
        eye = torch.eye(32, device="cuda", dtype=dtype)
        for m in (1, 9, 16, 17, 32):
            y = torch.empty((m, 32), device="cuda", dtype=torch.float32)
            plan.run_into(eye[:m], y)
            assert torch.equal(y, out.T[:m].float())
        # Integer linear combinations of these dyadic weights are exact in FP32.
        a = (torch.arange(17*32, device="cuda").reshape(17, 32) % 5 - 2).to(dtype)
        plan.run_into(a, y[:17])
        np.testing.assert_array_equal(y[:17].cpu().numpy(), a.float().cpu().numpy().astype("d") @ expected.T)
    for corrupt in (plane[:-1], plane.clone().zero_()):
        try:
            pq.Mxfp4LatticePlan(tr, corrupt)
        except RuntimeError:
            continue
        raise AssertionError("accepted corrupt plane")
    status = torch.zeros(1, device="cuda", dtype=torch.int32)
    # Cross the 64-block workspace cap. A reused block must start with fresh costs and history.
    repeat = 17
    many = [v.repeat(repeat, 1) for v in args[:3]]
    space = torch.empty(encode.mxfp4_workspace_bytes(len(x)*repeat, q), dtype=torch.uint8, device="cuda")
    codes, y = encode.mxfp4_search(*many, stretch, q, space, status)
    assert status.item() == 0 and torch.equal(codes, packed.repeat(repeat, 1))
    assert torch.equal(y, values.repeat(repeat, 1))
    for call in (lambda: encode.mxfp4_search(*args[:-1], work[:-1]),
                 lambda: encode.mxfp4_search(*args, status=work[:4].view(torch.int32)),
                 lambda: plan.decode_into(eye.T),
                 lambda: plan.run_into(eye[:16], eye.view(torch.float32).reshape(16, 32))):
        try:
            call()
        except RuntimeError:
            continue
        raise AssertionError("accepted invalid size, stride or alias")
    args[2][0, 0] = 255
    _, y = encode.mxfp4_search(*args, status=status)
    assert status.item() == 1 and y[0].isnan().all() and torch.equal(y[1:], values[1:])


def main(gpu):
    rng = np.random.default_rng(44)
    stretch = 1.125
    for q in RATES:
        x = rng.integers(-24, 25, (4, 256)).astype("f") / 8
        gain = rng.integers(1, 9, x.shape).astype("f") / 8
        gain[-1] = 0
        pair = np.tile(np.array([126, 127], "u1"), (2, 8))
        pair[1, :4] = [114, 125, 128, 140]
        exps = np.tile(pair, (2, 1))
        wire, y = map(np.stack, zip(*(reference(a, g, e, stretch, q) for a, g, e in zip(x, gain, exps))))
        assert wire.shape == (4, 2*q) and not wire[-1].any()
        assert np.isfinite(y).all() and np.array_equal(y.astype("e"), y)
        if gpu:
            device(q, x, gain, exps, stretch, wire, y)
        print("PASS", q, "GPU" if gpu else "CPU")
    if gpu:
        assert oracle["v9q"](None, None)["pass"]
        print("PASS ABI 2 V9q")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", action="store_true")
    main(parser.parse_args().gpu)
