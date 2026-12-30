"""SM121 materialization and search benchmark. Each window records the work for external power integration."""
# SPDX-License-Identifier: MIT
import argparse
import json
import time
from pathlib import Path

import torch
import pqx_ext as pq
from pqx_ext import encode


def measure(path, name, run, check, weights, seconds):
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


def main(out, q, seconds):
    assert pq.urtq1_target(0) == "sm_121a"
    torch.manual_seed(44)
    rows = []
    for k, n in [(5120, 2304), (2304, 5120)]:
        tag = f"k{k}_n{n}_q{q}"
        scales = torch.randint(120, 122, (n, k//32), dtype=torch.uint8)
        scales.view(-1)[::733] = 119
        tr = torch.randint(-32768, 32768, (k//16, n//16, 4*q), dtype=torch.int16, device="cuda")
        plane = pq.mxfp4_plane(scales, .015625)
        mx = pq.Mxfp4LatticePlan(tr, plane)
        y = torch.empty((n, k), device="cuda", dtype=torch.float16)
        act = torch.randn(16, k, device="cuda", dtype=y.dtype)
        z = torch.empty((16, n), device="cuda", dtype=torch.float32)
        valid = lambda: torch._assert(torch.isfinite(z).all(), "nonfinite product")
        finite = lambda: torch._assert(torch.isfinite(y).all(), "nonfinite decode")
        if q % 2 == 0:
            su, sv = (torch.ones(v, device="cuda", dtype=y.dtype) for v in (k, n))
            plan = pq.Urtq1LinearPlanV2([tr], [su], [sv], k4=[q])
            ids = torch.arange(n//16, dtype=torch.int32, device="cuda")
            rows.append(measure(out, tag+"_cubic_unscaled", lambda: plan.decode_tiles_into(ids, y.view(-1, k, 16)),
                                finite, n*k, seconds))
            scratch = torch.empty(max(1, plan.workspace_bytes(16, -1)), dtype=torch.uint8, device="cuda")
            rows.append(measure(out, tag+"_cubic_m16", lambda: plan.run_into(act, z, scratch), valid, n*k, seconds))
        rows.append(measure(out, tag+"_lattice", lambda: mx.decode_into(y), finite, n*k, seconds))
        rows[-1].update(plane_bytes=plane.nbytes, trellis_bytes=tr.nbytes)
        rows.append(measure(out, tag+"_lattice_m16", lambda: mx.run_into(act, z), valid, n*k, seconds))
    # A fixed batch of 64 tiles for one LDLQ step. Include the final pack in both arms.
    t = 64
    status = torch.zeros(1, device="cuda", dtype=torch.int32)
    check = lambda: torch._assert(status.item() == 0, "search status")
    x = torch.randn(t, 256, device="cuda")
    gain = torch.ones_like(x)
    exp = torch.full((t, 16), 120, dtype=torch.uint8, device="cuda")
    work = torch.empty(encode.mxfp4_workspace_bytes(t, q), dtype=torch.uint8, device="cuda")
    if q % 2 == 0:
        codes, values = torch.empty_like(x, dtype=torch.int16), torch.empty_like(x)
        wire = torch.empty((t, 4*q), dtype=torch.int16, device="cuda")
        h = gain.half()
        def cubic():
            encode.urtq_trellis_search_k4(x, h, codes, values, work, k4=q, status=status)
            encode.urtq_pack_k4(codes, wire, k4=q, status=status)
        rows.append(measure(out, "cubic_search", cubic, check, x.numel(), seconds))
    target = x * .015625
    rows.append(measure(out, "lattice_search", lambda: encode.mxfp4_search(target, gain, exp, .015625, q, work, status),
                        check, x.numel(), seconds))
    (out / "timing.json").write_text(json.dumps(dict(k4=q, rows=rows), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--k4", type=int, required=True, choices=(8, 10, 12, 13, 14, 15))
    ap.add_argument("--seconds", type=float, default=45)
    args = ap.parse_args()
    main(args.out, args.k4, args.seconds)
