#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check pinned row tables on a discrete CUDA or HIP GPU. Use one CPU thread."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
import pqx_ext as pq

Plan = pq.UvaRowTablePlan
FORWARD = (pq.uva_embed_gather_fwd, pq.uva_fp8_e8m0_gather_dequant_fwd, pq.uva_fp8_rowscale_gather_dequant_fwd)
SCALES = (0, 1, 2, 0x7fff, 0x8000, 0x8001, 0x18000, 0x3fffff, 0x400000, 0x7fffff,
          0x800000, 0x800001, 0x1000001, 0x47fffff, 0x4ffffff, 0x5000000, 0x3eaaaaab, 0x3f800000,
          0x3f808000, 0x3f818000, 0x3f818001, 0x7f7f7fff, 0x7f7f8000, 0x7f7fffff, 0x7f800000,
          0x7f800001, 0x7fc12345)


def refused(fn, *args, match=None):
    try:
        fn(*args)
    except (RuntimeError, ValueError, TypeError) as exc:
        if match and match not in str(exc):
            raise
        return
    raise AssertionError(f"{fn} accepted an invalid call")


def decoded(w, s):
    if s.dtype == torch.uint8:
        lut = torch.tensor([0., *(2. ** (e - 127) for e in range(1, 255)), float("nan")], dtype=torch.float32)
        scale = lut[s.long()].repeat_interleave(32, 1)
    else:
        scale = s[:, None]
    product = w.view(torch.float8_e4m3fn).float() * scale
    result = product.bfloat16()
    # Vector casts can choose another NaN payload. The ABI fixes the exact output bits.
    result.view(torch.int16)[product.isnan()] = 0x7fc0
    return result


def exact(actual, expected, label):
    a, b = actual.cpu().view(torch.int16), expected.view(torch.int16)
    if not torch.equal(a, b):
        index = tuple((a != b).nonzero()[0].tolist())
        raise AssertionError(f"{label} at {index}, got {int(a[index]) & 65535:04x}, expected {int(b[index]) & 65535:04x}")


def reference(ids, table, offset, policy):
    valid = (ids >= offset) & (ids <= offset + len(table) - 1)
    expected = torch.zeros((*ids.shape, table.size(1)), dtype=table.dtype)
    expected[valid] = table[ids[valid].long() - offset]
    bad = ~valid
    if policy == pq.OOB_SENTINEL_MINUS1:
        bad &= ids != -1
    return expected, int(bad.sum())


def verify(plan, table, label, *, unaligned=False):
    v, d = table.shape
    off = plan.row_offset
    assert (plan.num_rows, plan.dim) == (v, d) and not plan.is_closed
    assert plan.device_index == torch.cuda.current_device()
    assert plan.weight_nbytes == v * d * (2 if plan.codec == pq.CODEC_RAW16 else 1)
    assert plan.scale_nbytes == (0, v * d // 32, 4 * v)[plan.codec]
    fwd = FORWARD[plan.codec]
    for dtype in (torch.int32, torch.int64):
        limit = torch.iinfo(dtype)
        if off + v - 1 > limit.max:
            continue
        invalid = [-1, -999999, limit.min, limit.max]
        if off + v + 1000000 <= limit.max:
            invalid += [off + v, off + v + 1000000]
        if off:
            invalid += [off - 1]
        mixed = torch.tensor([off, off + v - 1, off, *invalid], dtype=dtype)
        full = torch.arange(v, dtype=dtype) + off
        for cpu in (full, mixed[None, :], mixed.view(1, -1, 1), mixed[:0]):
            ids = cpu.cuda()
            out = torch.empty(cpu.numel() * d + int(unaligned), device="cuda", dtype=table.dtype)
            out = out[int(unaligned):].view(*cpu.shape, d)
            for policy in (pq.OOB_ZERO_MASK, pq.OOB_SENTINEL_MINUS1):
                count = torch.full((), 3, dtype=torch.int32, device="cuda")
                out.fill_(7)
                result = fwd(ids, plan, out, oob_policy=policy, oob_count=count)
                assert result is out
                expected, bad = reference(cpu, table, off, policy)
                exact(out, expected, label)
                assert int(count.cpu()) == bad + 3, (label, cpu, policy, count)
    plan.close()
    assert plan.is_closed
    refused(plan.gather_into, ids, out, match="closed")
    plan.close()
    return label


def parity(device):
    cases = []
    for dtype in (torch.bfloat16, torch.float16, torch.int16):
        for d in (4096, 7168, 256, 33, 65, 1):
            # Cover every 16-bit pattern, including signed zero and NaN payloads.
            w = torch.arange(19 * d).short().view(dtype).reshape(19, d).pin_memory()
            cases.append(verify(Plan.from_raw16(w, device, row_offset=0 if d == 4096 else 7), w, f"{dtype}-{d}"))
    w = torch.arange(1 + 5 * 256).short().pin_memory()[1:].view(5, 256)
    cases.append(verify(Plan.from_raw16(w, device, row_offset=2**63 - 5), w, "unaligned-high-id", unaligned=True))
    for d in (32, 64, 128, 256, 512, 4096, 7168):
        w = torch.randint(256, (41, d), dtype=torch.uint8, pin_memory=True)
        s = torch.randint(256, (41, d // 32), dtype=torch.uint8, pin_memory=True)
        plan = Plan.from_fp8_e8m0(w.view(torch.float8_e4m3fn), s, device, row_offset=11)
        cases.append(verify(plan, decoded(w, s), f"e8m0-{d}", unaligned=d == 128))
    for d in (256, 512):
        w = torch.arange(256).byte().repeat(256, d // 256).pin_memory()
        s = torch.arange(256).byte()[:, None].repeat(1, d // 32).pin_memory()
        cases.append(verify(Plan.from_fp8_e8m0(w, s, device), decoded(w, s), f"all-pairs-{d}"))
    s = torch.tensor([b | sign for sign in (0, 1 << 31) for b in SCALES]).int().view(torch.float32).pin_memory()
    for d in (1, 15, 16, 33, 65, 256, 257, 4096):
        w = torch.arange(d).byte().repeat(len(s), 1).pin_memory()
        plan = Plan.from_fp8_rowscale(w, s, device, row_offset=0 if d == 256 else 3)
        cases.append(verify(plan, decoded(w, s), f"rowscale-{d}"))
    return cases


def validation(device):
    caps = pq.uva_device_capabilities(device)
    pq.validate_discrete_uva_topology(caps)
    for key, value in (("is_uma", True), ("integrated", 1), ("can_map_host_memory", 0), ("discrete_uva_eligible", False)):
        refused(pq.validate_discrete_uva_topology, dict(caps, **{key: value}))
    refused(pq.validate_discrete_uva_topology, dict(caps, is_hip=False, unified_addressing=0))
    refused(pq.validate_discrete_uva_topology, dict(caps, is_hip="yes"))
    w = torch.ones(4, 32, dtype=torch.bfloat16, pin_memory=True)
    b = torch.ones(4, 32, dtype=torch.uint8, pin_memory=True)
    s = torch.ones(4, 1, dtype=torch.uint8, pin_memory=True)
    for bad in (torch.ones(w.shape, dtype=w.dtype), w.cuda(), w.t(), w.float(), w[0], w[:0], torch._neg_view(w)):
        refused(Plan.from_raw16, bad, device)
    refused(Plan.from_raw16, w, device, -1)
    refused(Plan.from_raw16, w, device, 2**63 - 1)
    for bad in (s.cuda(), torch.zeros(4, 1, dtype=torch.uint8), s.float(), s.flatten(), s[:2]):
        refused(Plan.from_fp8_e8m0, b, bad, device)
    refused(Plan.from_fp8_e8m0, b.flatten()[:124].view(4, 31), s, device)
    refused(Plan.from_fp8_rowscale, b, s, device)
    refused(Plan.from_fp8_rowscale, b, torch.ones(4), device)
    plan = Plan.from_raw16(w, device, run_canary=False)
    ids = torch.zeros(4, dtype=torch.int32, device="cuda")
    out = torch.empty_like(w, device="cuda")
    alias = out.view(torch.int32).flatten()[:4]
    for bad in (ids.cpu(), ids.short(), ids.float(), alias, alias.repeat(2)[::2]):
        refused(plan.gather_into, bad, out)
    for bad in (out.cpu(), out.half(), out[:3], out.flatten(), out.repeat(1, 2)[:, ::2]):
        refused(plan.gather_into, ids, bad)
    for bad in (ids, ids[:1].long(), ids[:1].cpu(), ids[:1], alias[:1]):
        refused(plan.gather_into, ids, out, 0, bad)
    refused(plan.gather_into, ids, out, 2)
    refused(pq.uva_fp8_e8m0_gather_dequant_fwd, ids, plan, out)
    refused(pq.uva_embed_gather_fwd, ids, None, out)
    retained = Plan.from_raw16(torch.full(w.shape, 7, dtype=w.dtype, pin_memory=True), device)
    retained.gather_into(ids, out)
    exact(out, torch.full_like(w, 7), "retained pinned owner")
    retained.close()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        refused(Plan.from_raw16, w, device, match="capture")
        refused(plan.close, match="capture")
        plan.gather_into(ids, out)
    graph.replay()
    exact(out, w, "capture refusals")
    del graph
    w.set_(torch.zeros(w.shape, dtype=w.dtype, pin_memory=True))
    refused(plan.gather_into, ids, out, match="changed")
    plan.close()
    plan = Plan.from_fp8_e8m0(b, s, device)
    s.set_(torch.zeros(s.shape, dtype=s.dtype, pin_memory=True))
    refused(plan.gather_into, ids, out, match="changed")
    plan.close()


def allocations():
    stats = torch.cuda.memory_stats()
    return stats["allocated_bytes.all.current"], stats["allocated_bytes.all.allocated"]


def replay(plan, table, m, heads):
    shape = (m, heads) if heads > 1 else (m,)
    ids = torch.zeros(shape, dtype=torch.int64 if heads > 1 else torch.int32, device="cuda")
    out = torch.empty((*shape, plan.dim), dtype=table.dtype, device="cuda")
    count = torch.zeros(1, dtype=torch.int32, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    fwd = FORWARD[plan.codec]
    policy = pq.OOB_SENTINEL_MINUS1
    with torch.cuda.stream(stream):
        fwd(ids, plan, out, oob_policy=policy, oob_count=count)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            prior = allocations()
            count.zero_()
            fwd(ids, plan, out, oob_policy=policy, oob_count=count)
            assert allocations() == prior, "allocation during graph capture"
        before = allocations()
        for step in range(50):
            cpu = (torch.arange(ids.numel(), dtype=ids.dtype) + 13 * step).remainder(len(table)).reshape(shape)
            if step % 3 == 1:
                cpu.flatten()[::7] = -1
            if step % 3 == 2:
                cpu.flatten()[::11] = len(table)
            ids.copy_(cpu)
            graph.replay()
            expected, bad = reference(cpu, table, 0, policy)
            exact(out, expected, (m, heads, step))
            assert int(count.cpu()[0]) == bad
            assert allocations() == before, f"device allocation on replay {step}"
        after = allocations()
    return dict(tokens=m, heads=heads, replays=50, live_delta_bytes=after[0] - before[0],
                allocated_delta_bytes=after[1] - before[1], bit_diff=0)


def graphs(device):
    w = torch.randint(-32768, 32768, (101, 4096), dtype=torch.int16).view(torch.bfloat16).pin_memory()
    b = torch.randint(256, (101, 256), dtype=torch.uint8, pin_memory=True)
    s = torch.randint(256, (101, 8), dtype=torch.uint8, pin_memory=True)
    results = []
    for plan, table, heads in ((Plan.from_raw16(w, device), w, 1), (Plan.from_fp8_e8m0(b, s, device), decoded(b, s), 24)):
        for m in (1, 4, 16, 64):
            results.append(replay(plan, table, m, heads))
        plan.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report = {"ok": False, "seed": 21}
    try:
        torch.set_num_threads(1)
        torch.set_flush_denormal(False)
        torch.manual_seed(report["seed"])
        device = torch.cuda.current_device()
        assert pq.UVA_GATHER_ABI_VERSION == 1 and pq.info()["uva_gather"]["abi_version"] == 1
        report.update(device=pq.uva_device_capabilities(device), torch=torch.__version__,
                      sha256=hashlib.sha256(Path(pq._uva_gather.__file__).read_bytes()).hexdigest())
        validation(device)
        report.update(validation=True, cases=parity(device), e8m0_pairs=65536, bit_diff=0)
        report["graphs"] = graphs(device)
        report["ok"] = True
    except Exception as exc:
        report["error"] = str(exc)
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2) + "\n")
    print("UVA gather PASS", len(report["cases"]), "cases and 400 graph replays")


if __name__ == "__main__":
    main()
