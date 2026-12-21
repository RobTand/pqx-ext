#!/usr/bin/env python3
"""Strict ROCm resource gate for one pqx_ext HIP module (not part of the package); the ROCm twin of ptxas_gate.py.
Usage: hip_resource_gate.py --so MODULE.so --build-log LOG --expected-kernels N --expected-arch ARCHES
       [--entry-token TOKEN ...] [--tools DIR] --out GATE.json
       hip_resource_gate.py --unit-test
ARCHES is one PYTORCH_ROCM_ARCH value ("gfx1201" or "gfx1201;gfx1151"). For every arch the gate unbundles the code object
from the .hip_fatbin section of the .so (clang-offload-bundler; compressed bundles too), reads the amdhsa.kernels of its
NT_AMDGPU_METADATA note (llvm-readelf --notes) and disassembles it (llvm-objdump -d). It refuses unless every arch has
exactly N kernels, every token matches one of them, and every kernel has 0 VGPR and SGPR spills, 0 private segment
(scratch), no dynamic stack and wave32, with no scratch_load/scratch_store instruction. The -Rpass-analysis=
kernel-resource-usage remarks of the build log must give N blocks per arch, each with ScratchSize, VGPRs Spill and
SGPRs Spill of 0. Exit 0 when the gate passes, 1 when it refuses, 2 on bad arguments."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_REMARK = re.compile(r"remark:\s+(Function Name|ScratchSize \[bytes/lane\]|VGPRs Spill|SGPRs Spill|VGPRs|TotalSGPRs|"
                     r"Dynamic Stack|LDS Size \[bytes/block\]|Occupancy \[waves/SIMD\]):\s+(\S+)")
_FIELDS = (".name", ".vgpr_count", ".sgpr_count", ".vgpr_spill_count", ".sgpr_spill_count", ".private_segment_fixed_size",
           ".uses_dynamic_stack", ".wavefront_size", ".group_segment_fixed_size")
_SCRATCH_INSN = re.compile(r"\bscratch_(load|store)\w*")


def parse_remarks(text: str) -> list[dict]:
    """-Rpass-analysis=kernel-resource-usage remarks -> one dict per 'Function Name' block (fail-closed: None if absent)."""
    blocks: list[dict] = []
    for line in text.splitlines():
        m = _REMARK.search(line)
        if not m:
            continue
        key, val = m.groups()
        if key == "Function Name":
            blocks.append({"name": val})
        elif blocks:
            blocks[-1][key] = val
    return blocks


def parse_metadata(text: str) -> list[dict]:
    """The amdhsa.kernels entries of llvm-readelf --notes output: the top-level scalar fields of each kernel."""
    lines = text.splitlines()
    start = next((i for i, ln in enumerate(lines) if ln.strip() == "amdhsa.kernels:"), None)
    if start is None:
        return []
    kernels, indent, cur = [], None, None
    for ln in lines[start + 1:]:
        if not ln.strip():
            continue
        lead = len(ln) - len(ln.lstrip())
        if indent is None:
            if not ln.lstrip().startswith("- "):
                return []
            indent = lead
        if lead < indent or (lead == indent and not ln.lstrip().startswith("- ")):
            break                                    # past the kernel list
        body = ln.lstrip()
        if lead == indent:                           # a new kernel: "- .key: value"
            cur = {}
            kernels.append(cur)
            body, lead = body[2:], lead + 2
        if cur is not None and lead == indent + 2:   # top-level field of the kernel (not .args entries)
            m = re.match(r"(\.[a-z_]+):\s*(.*)$", body)
            if m and m.group(1) in _FIELDS:
                cur[m.group(1)] = m.group(2).strip().strip("'\"")
    return kernels


def tool(tools: Path | None, name: str) -> str:
    for d in ([tools] if tools else []) + [Path("/opt/rocm/llvm/bin"), Path("/opt/rocm/bin")]:
        if (d / name).is_file():
            return str(d / name)
    return name


def run(cmd: list[str]) -> str:
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}: rc {cp.returncode}: {cp.stderr[-800:]}")
    return cp.stdout


def code_objects(so: Path, arches: list[str], tools: Path | None, work: Path) -> dict[str, Path]:
    fat = work / "fatbin.bin"
    run([tool(tools, "llvm-objcopy"), "--dump-section", f".hip_fatbin={fat}", str(so), str(work / "so.copy")])
    listed = run([tool(tools, "clang-offload-bundler"), "--list", "--type=o", f"--input={fat}"]).split()
    out = {}
    for a in arches:
        targets = [t for t in listed if t.startswith("hip") and t.split("--", 1)[-1].split(":")[0] == a]
        if len(targets) != 1:
            raise RuntimeError(f"{a}: bundle targets {listed}")
        co = work / f"{a}.co"
        run([tool(tools, "clang-offload-bundler"), "--unbundle", "--type=o", f"--input={fat}", f"--targets={targets[0]}",
             f"--output={co}"])
        out[a] = co
    extra = sorted({t.split("--", 1)[-1].split(":")[0] for t in listed if t.startswith("hip")} - set(arches))
    if extra:
        raise RuntimeError(f"unexpected arches in the bundle: {extra}")
    return out


def gate(kernels: dict[str, list[dict]], scratch_insns: dict[str, int], remarks: list[dict], arches: list[str], n: int,
         tokens: list[str]) -> list[str]:
    errors = []
    for a in arches:
        ks = kernels.get(a, [])
        if len(ks) != n:
            errors.append(f"{a}: {len(ks)} kernels, want {n}")
        names = [k.get(".name", "") for k in ks]
        errors += [f"{a}: no kernel matches '{t}'" for t in tokens if not any(t in x for x in names)]
        for k in ks:
            want = {".vgpr_spill_count": "0", ".sgpr_spill_count": "0", ".private_segment_fixed_size": "0",
                    ".uses_dynamic_stack": "false", ".wavefront_size": "32"}
            for f, v in want.items():
                if k.get(f) != v:
                    errors.append(f"{a}: {k.get('.name')}: {f} = {k.get(f)} (want {v})")
        if scratch_insns.get(a, -1) != 0:
            errors.append(f"{a}: {scratch_insns.get(a)} scratch_load/scratch_store instructions")
    if len(remarks) != n * len(arches):
        errors.append(f"build log: {len(remarks)} kernel-resource-usage blocks, want {n * len(arches)}")
    for b in remarks:
        for f in ("ScratchSize [bytes/lane]", "VGPRs Spill", "SGPRs Spill"):
            if b.get(f) != "0":
                errors.append(f"remark {b['name']}: {f} = {b.get(f)}")
    return errors


def self_test() -> dict:
    meta = """  amdhsa.kernels:
      - .agpr_count:     0
        .args:
          - .offset:         0
            .size:           8
            .value_kind:     global_buffer
        .group_segment_fixed_size: 0
        .name:           _Z10atgq_testv
        .private_segment_fixed_size: 0
        .sgpr_count:     12
        .sgpr_spill_count: 0
        .uses_dynamic_stack: false
        .vgpr_count:     20
        .vgpr_spill_count: 0
        .wavefront_size: 32
  amdhsa.target:   amdgcn-amd-amdhsa--gfx1201
"""
    ks = parse_metadata(meta)
    rem = parse_remarks("a.hip:1:0: remark: Function Name: _Z10atgq_testv [-Rpass-analysis=kernel-resource-usage]\n"
                        "a.hip:1:0: remark:     VGPRs: 20 [-R]\na.hip:1:0: remark:     ScratchSize [bytes/lane]: 0 [-R]\n"
                        "a.hip:1:0: remark:     VGPRs Spill: 0 [-R]\na.hip:1:0: remark:     SGPRs Spill: 0 [-R]\n")
    ok = gate({"gfx1201": ks}, {"gfx1201": 0}, rem, ["gfx1201"], 1, ["atgq_"]) == []
    bad_meta = meta.replace(".vgpr_spill_count: 0", ".vgpr_spill_count: 3")
    red = [gate({"gfx1201": parse_metadata(bad_meta)}, {"gfx1201": 0}, rem, ["gfx1201"], 1, ["atgq_"]),
           gate({"gfx1201": ks}, {"gfx1201": 2}, rem, ["gfx1201"], 1, ["atgq_"]),
           gate({"gfx1201": ks}, {"gfx1201": 0}, rem, ["gfx1201"], 2, ["atgq_"]),
           gate({"gfx1201": ks}, {"gfx1201": 0}, [], ["gfx1201"], 1, ["atgq_"]),
           gate({"gfx1201": ks}, {"gfx1201": 0}, rem, ["gfx1201"], 1, ["missing_"])]
    bad = [] if ok and all(red) and ks[0][".vgpr_count"] == "20" and len(ks) == 1 and rem[0]["VGPRs"] == "20" else ["self test"]
    return {"ok": not bad, "bad": bad, "controls": len(red)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--so")
    ap.add_argument("--build-log")
    ap.add_argument("--expected-kernels", type=int)
    ap.add_argument("--expected-arch")
    ap.add_argument("--entry-token", action="append", default=[])
    ap.add_argument("--tools")
    ap.add_argument("--out")
    ap.add_argument("--unit-test", action="store_true")
    a = ap.parse_args(argv)
    if a.unit_test:
        res = self_test()
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if not (a.so and a.build_log and a.expected_kernels and a.expected_arch and a.out):
        ap.error("--so, --build-log, --expected-kernels, --expected-arch and --out are required")
        return 2
    arches = [x for x in a.expected_arch.replace(",", ";").split(";") if x]
    report: dict = {"so": a.so, "arches": arches, "expected_kernels": a.expected_kernels, "tokens": a.entry_token}
    try:
        with tempfile.TemporaryDirectory() as td:
            cos = code_objects(Path(a.so), arches, Path(a.tools) if a.tools else None, Path(td))
            kernels, insns = {}, {}
            for arch, co in cos.items():
                kernels[arch] = parse_metadata(run([tool(Path(a.tools) if a.tools else None, "llvm-readelf"), "--notes", str(co)]))
                dis = run([tool(Path(a.tools) if a.tools else None, "llvm-objdump"), "-d", str(co)])
                insns[arch] = len(_SCRATCH_INSN.findall(dis))
        remarks = parse_remarks(Path(a.build_log).read_text(errors="replace"))
        errors = gate(kernels, insns, remarks, arches, a.expected_kernels, a.entry_token)
        report.update(kernels=kernels, scratch_insns=insns, remarks=remarks)
    except Exception as exc:  # any missing tool, section or field refuses
        errors = [f"{type(exc).__name__}: {exc}"]
    report.update(errors=errors, verdict="PASS" if not errors else "FAIL")
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(("HIP_GATE_PASS" if not errors else "HIP_GATE_FAIL ") + "; ".join(errors[:20]))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
