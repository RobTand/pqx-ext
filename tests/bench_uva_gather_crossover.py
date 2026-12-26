#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare UVA with CPU gather and asynchronous H2D on one discrete GPU.

Use --out FILE to measure. To add power data later without a GPU, use
--input FILE --power-samples JSONL --out ANNOTATED. Each sample has epoch
seconds in 'ts' and power in 'watts' for the interval ending at that time.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import time

BATCHES = (1, 4, 8, 16, 32, 64, 128, 256, 512)
WORKLOADS = (("embed_tokens", 129280, 7168, 1), ("engram", 2000000, 256, 24))


def stats(samples):
    return dict(median_us=statistics.median(samples), p95_us=sorted(samples)[math.ceil(.95 * len(samples)) - 1],
                mean_us=statistics.fmean(samples))


def measure(torch, call, rows, row_bytes, seconds, samples):
    stream = torch.cuda.current_stream()
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for i in range(12):
        call(i)
    stop.record()
    stop.synchronize()
    events, wall = [], []
    for i in range(samples):
        begin = time.perf_counter_ns()
        start.record()
        call(i)
        stop.record()
        stop.synchronize()
        wall.append((time.perf_counter_ns() - begin) / 1000)
        events.append(start.elapsed_time(stop) * 1000)
    # Drain bounded batches. Exclude warmup and individual latency fences from power windows.
    iters = 0
    t0 = time.time()
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        for _ in range(32):
            call(iters)
            iters += 1
        stream.synchronize()
    t1 = time.time()
    summary = stats(events)
    return dict(**summary, wall=stats(wall), t0=t0, t1=t1, total_rows=iters * rows,
                rows_per_second=iters * rows / (t1 - t0), rows_per_call=rows, row_bytes=row_bytes,
                effective_pcie_read_gbps=rows * row_bytes / (1000 * summary["median_us"]),
                steady_payload_gbps=iters * rows * row_bytes / (1e9 * (t1 - t0)))


def compare(torch, name, m, heads, plan, planes, seconds, samples):
    n, d = m * heads, plan.dim
    row_bytes = sum(t.size(1) * t.element_size() for t in planes)
    # Change the requests on every call. Use the same seeded sequence for all four methods.
    batches = max(32, math.ceil(plan.num_rows / n))
    host_ids = torch.randint(plan.num_rows, (batches, n), dtype=torch.int64, pin_memory=True)
    gpu_ids = host_ids.cuda()
    ids_in = torch.empty(n, device="cuda", dtype=torch.int64)
    ids_back = torch.empty(n, dtype=torch.int64, pin_memory=True)
    out = torch.empty(n, d, dtype=torch.bfloat16, device="cuda")
    staging = [[torch.empty(n, t.size(1), dtype=t.dtype, pin_memory=True) for t in planes] for _ in range(2)]
    fences = [torch.cuda.Event(), torch.cuda.Event()]
    for event in fences:
        event.record()
    engram = len(planes) == 2
    if engram:
        device_planes = [torch.empty_like(t, device="cuda") for t in staging[0]]
        lut = torch.tensor([0., *(2. ** (e - 127) for e in range(1, 255)), float("nan")], device="cuda")
        idx = torch.empty(n, d // 32, device="cuda", dtype=torch.int64)
        scales = torch.empty(idx.numel(), device="cuda", dtype=torch.float32)
        values = torch.empty(n, d, device="cuda", dtype=torch.float32)
    else:
        device_planes = [out]
    stream = torch.cuda.current_stream()

    def native_gpu(i):
        plan.gather_into(gpu_ids[i % batches], out)

    def native_host(i):
        ids_in.copy_(host_ids[i % batches], non_blocking=True)
        plan.gather_into(ids_in, out)

    def staged(i, ids):
        slot = i & 1
        # Reuse each pinned slab only after its previous transfer completes.
        fences[slot].synchronize()
        for src, dst in zip(planes, staging[slot]):
            torch.index_select(src, 0, ids, out=dst)
        for buf, dst in zip(staging[slot], device_planes):
            dst.copy_(buf, non_blocking=True)
        fences[slot].record()
        if engram:
            # Transfer the same 264 bytes per row and finish with the same BF16 output.
            weight, scale = device_planes
            idx.copy_(scale)
            torch.index_select(lut, 0, idx.flatten(), out=scales)
            values.copy_(weight.view(torch.float8_e4m3fn))
            values.view(-1, 32).mul_(scales[:, None])
            out.copy_(values)

    def staged_gpu(i):
        ids_back.copy_(gpu_ids[i % batches], non_blocking=True)
        stream.synchronize()
        staged(i, ids_back)

    def staged_host(i):
        staged(i, host_ids[i % batches])

    records = []
    native_gpu(0)
    expected = out.cpu().view(torch.int16)
    for origin, native, baseline in (("gpu", native_gpu, staged_gpu), ("host", native_host, staged_host)):
        for method, call in (("uva", native), ("cpu_gather_h2d", baseline)):
            call(0)
            if not torch.equal(out.cpu().view(torch.int16), expected):
                raise RuntimeError(f"{name} M={m} {origin} {method} output mismatch")
            result = measure(torch, call, n, row_bytes, seconds, samples)
            records.append(dict(workload=name, M=m, method=method, id_origin=origin, **result))
    return records


def sweep(args):
    import torch
    import pqx_ext as pq

    torch.set_num_threads(1)
    torch.manual_seed(21)
    device = torch.cuda.current_device()
    caps = pq.uva_device_capabilities(device)
    pq.validate_discrete_uva_topology(caps)
    seconds = 1.2 if args.power_window_s is None else max(1.5, args.power_window_s)
    report = dict(device=caps, torch=torch.__version__, seed=21, samples=args.samples, power_window_s=seconds,
                  sha256=hashlib.sha256(Path(pq._uva_gather.__file__).read_bytes()).hexdigest(), records=[])
    for name, v, d, heads in WORKLOADS:
        if heads == 1:
            planes = [torch.empty(v, d, dtype=torch.bfloat16, pin_memory=True).random_(-128, 128)]
            plan = pq.UvaRowTablePlan.from_raw16(*planes, device)
        else:
            planes = [torch.empty(v, d, dtype=torch.uint8, pin_memory=True).random_(0, 127),
                      torch.empty(v, d // 32, dtype=torch.uint8, pin_memory=True).random_(120, 132)]
            plan = pq.UvaRowTablePlan.from_fp8_e8m0(*planes, device)
        try:
            for m in BATCHES:
                report["records"].extend(compare(torch, name, m, heads, plan, planes, seconds, args.samples))
                print(f"Measured {name} M={m}", flush=True)
        finally:
            plan.close()
            del planes
    return report


def sample(line):
    record = json.loads(line)
    if isinstance(record, dict):
        t = next(record[k] for k in ("ts", "t", "epoch_s", "timestamp") if k in record)
        w = next(record[k] for k in ("watts", "power_w", "power_W", "w", "W") if k in record)
    else:
        t, w = record
    t, w = float(t), float(w)
    if not math.isfinite(t) or not math.isfinite(w) or w < 0:
        raise ValueError("Invalid power sample")
    return t, w


def annotate(report, path):
    series = [sample(line) for line in path.read_text().splitlines() if line.strip()]
    if len(series) < 2 or any(a[0] >= b[0] for a, b in zip(series, series[1:])):
        raise ValueError("Supply at least two power samples with increasing epoch times")
    for row in report["records"]:
        start, end = row["t0"], row["t1"]
        # A sample at t represents (previous_t, t]. Do not extrapolate at either edge.
        if not series[0][0] <= start < end <= series[-1][0]:
            raise ValueError(f"Power samples do not cover [{start}, {end}]")
        joules = sum(w * max(0., min(t, end) - max(prev, start))
                     for (prev, _), (t, w) in zip(series, series[1:]))
        if not joules:
            raise ValueError("No measured energy in the window")
        row.update(mean_watts=joules / (end - start), joules=joules, rows_per_joule=row["total_rows"] / joules)


def summarize(report):
    print("workload      IDs      M method           median_us    p95_us   mean_us   GB/s     watts       J       rows/J")
    groups = {}
    for r in report["records"]:
        power = (f"{r['mean_watts']:8.2f} {r['joules']:8.2f} {r['rows_per_joule']:12.2f}"
                 if "joules" in r else "       -        -            -")
        print(f"{r['workload']:13} {r['id_origin']:5} {r['M']:4} {r['method']:16} {r['median_us']:9.2f}"
              f" {r['p95_us']:9.2f} {r['mean_us']:9.2f} {r['effective_pcie_read_gbps']:6.2f} {power}")
        groups.setdefault((r["workload"], r["id_origin"]), {}).setdefault(r["M"], {})[r["method"]] = r
    report["crossovers"] = []
    for (name, origin), group in groups.items():
        wins = [m for m, p in sorted(group.items()) if p["cpu_gather_h2d"]["median_us"] < p["uva"]["median_us"]]
        first = wins[0] if wins else None
        print(f"{name} {origin} IDs, first lower CPU gather median M*={first}, all measured wins {wins}")
        report["crossovers"].append(dict(workload=name, id_origin=origin, M_star=first, staged_wins=wins))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--power-samples", type=Path)
    parser.add_argument("--power-window-s", type=float, nargs="?", const=1.5)
    parser.add_argument("--samples", type=int, default=100)
    args = parser.parse_args()
    if args.samples < 1 or (args.power_window_s is not None and not 0 < args.power_window_s < math.inf):
        parser.error("Sample count and window length must be positive and finite")
    report = json.loads(args.input.read_text()) if args.input else sweep(args)
    if args.power_samples:
        annotate(report, args.power_samples)
    summarize(report)
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
