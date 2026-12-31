"""SM121 materialization and search benchmark. Each window records the work for external power integration."""
# SPDX-License-Identifier: MIT
import argparse
import json
import time
from pathlib import Path

import numpy as np
import runpy
import torch
import pqx_ext as pq
from pqx_ext import encode


mx_test = runpy.run_path(str(Path(__file__).with_name("mxfp4_lattice.py")))
oracle = mx_test["oracle"]


def measure(path, name, run, check, weights, seconds):
    run()
    torch.cuda.synchronize()
    check()
    for _ in range(3):
        run()
    torch.cuda.synchronize()
    check()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]) as profile:
        run()
        torch.cuda.synchronize()
    profile.export_chrome_trace(str(path / f"{name}.json"))
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    calls = 0
    t0 = time.time()
    start.record()
    while time.time() - t0 < seconds:
        for _ in range(8):
            run()
        calls += 8
        end.record()
        end.synchronize()
    t1 = time.time()
    check()
    return dict(name=name, weights_per_call=weights, ms=start.elapsed_time(end)/calls,
                _window=dict(t0=t0, t1=t1, calls=calls))


def main(out, q, seconds, counts, search):
    assert pq.urtq1_target(0) == "sm_121a"
    rng = np.random.default_rng(44)
    torch.manual_seed(44)
    rows = []

    def record(name, run, check, weights, **metadata):
        rows.append(dict(measure(out, name, run, check, weights, seconds), **metadata))
        tmp = out / "timing.tmp"
        tmp.write_text(json.dumps(dict(k4=q, rows=rows), indent=1))
        tmp.replace(out / "timing.json")
        print("PASS", name, rows[-1]["ms"], flush=True)

    def checked(name, run, dest, expected, **metadata):
        dest.fill_(torch.nan)
        def check():
            assert dest.float().cpu().numpy().tobytes() == expected.astype("f", copy=False).tobytes(), name
        record(name, run, check, n*k, **metadata)

    for k, n in [(5120, 2304), (2304, 5120)]:
        tag = f"k{k}_n{n}_q{q}"
        scales, packed, stretches = mx_test["source"](rng, k, n)
        words = rng.integers(0, 1 << 32, (k//16, n//16, 2*q), dtype="<u4")
        tr = torch.from_numpy(words.view("<i2")).cuda()
        plane = mx_test["make_plane"](scales, packed, stretches)
        mx = pq.Mxfp4LatticePlan(tr, plane)
        y = torch.empty((n, k), device="cuda", dtype=torch.float16)
        expected = oracle["mxfp4_decode"](words, q, scales, stretches)
        if q % 2 == 0:
            su, sv = (torch.ones(v, device="cuda", dtype=y.dtype) for v in (k, n))
            plan = pq.Urtq1LinearPlanV2([tr], [su], [sv], k4=[q])
            ids = torch.arange(n//16, dtype=torch.int32, device="cuda")
            tiles = oracle["ref_tiles"](None, words.view("<i2"), q//2)
            checked(tag+"_cubic_unscaled", lambda: plan.decode_tiles_into(ids, y.view(-1, k, 16)), y, tiles)
        checked(tag+"_lattice", lambda: mx.decode_into(y), y, expected, plane_bytes=plane.nbytes, trellis_bytes=tr.nbytes)
        for m in counts:
            # Select columns throughout K. Both paths have exact FP32 dot products.
            pick = np.linspace(0, k-1, m, dtype=int)
            act = torch.zeros((m, k), device="cuda", dtype=y.dtype)
            act[torch.arange(m), torch.from_numpy(pick)] = 1
            z = torch.empty((m, n), device="cuda", dtype=torch.float32)
            if q % 2 == 0:
                scratch = torch.empty(max(1, plan.workspace_bytes(m, -1)), dtype=torch.uint8, device="cuda")
                checked(f"{tag}_cubic_m{m}", lambda: plan.run_into(act, z, scratch), z, tiles[:, pick].transpose(1, 0, 2).reshape(m, n))
            checked(f"{tag}_lattice_m{m}", lambda: mx.run_into(act, z), z, expected[:, pick].T)

    if not search:
        return
    t = 64
    status = torch.zeros(1, device="cuda", dtype=torch.int32)
    x = torch.randn(t, 256, device="cuda")
    gain = torch.ones_like(x)
    exp = torch.full((t, 16), 120, dtype=torch.uint8, device="cuda")
    if q % 2 == 0:
        work = torch.empty(encode.urtq_trellis_search_workspace_bytes_k4(t, k4=q), dtype=torch.uint8, device="cuda")
        codes = torch.full_like(x, -1, dtype=torch.int16)
        values = torch.full_like(x, torch.nan)
        wire = torch.full((t, 4*q), -1, dtype=torch.int16, device="cuda")
        trace = oracle["search_k4"](x[0].cpu().numpy(), np.ones(256), q)
        def cubic():
            encode.urtq_trellis_search_k4(x, gain16, codes, values, work, k4=q, status=status)
            encode.urtq_pack_k4(codes, wire, k4=q, status=status)
        def cubic_check():
            assert status.item() == 0 and values.isfinite().all()
            assert wire[0].cpu().numpy().tobytes() == oracle["pack_k4"](trace, q).tobytes()
            np.testing.assert_array_equal(values[0].cpu().numpy(), oracle["cubic_k4"]()[0][trace])
        gain16 = gain.half()
        record("cubic_search", cubic, cubic_check, x.numel())
    target = x * .015625
    work = torch.empty(encode.mxfp4_workspace_bytes(t, q), dtype=torch.uint8, device="cuda")
    plane_device = plane.cuda()
    bits, ref = mx_test["reference"](target[0].cpu().numpy(), np.ones(256, "f"), exp[0].cpu().numpy(), stretches, q)
    def lattice():
        nonlocal wire_mx, values_mx
        wire_mx, values_mx = encode.mxfp4_search(target, gain, exp, plane_device, q, work, status)
    def lattice_check():
        assert status.item() == 0 and values_mx.isfinite().all()
        assert wire_mx[0].cpu().numpy().tobytes() == bits.tobytes()
        np.testing.assert_array_equal(values_mx[0].cpu().numpy(), ref)
    wire_mx = values_mx = None
    record("lattice_search", lattice, lattice_check, x.numel())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k4", type=int, required=True, choices=(8, 10, 12, 13, 14, 15))
    ap.add_argument("--seconds", type=float, default=45)
    ap.add_argument("--rows", type=int, nargs="+", default=[16], help="activation rows of the timed products")
    ap.add_argument("--no-search", dest="search", action="store_false")
    args = ap.parse_args()
    main(args.out, args.k4, args.seconds, args.rows, args.search)
