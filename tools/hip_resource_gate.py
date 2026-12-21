#!/usr/bin/env python3
"""Strict ROCm resource gate for one pqx_ext HIP module (not part of the package); the ROCm twin of ptxas_gate.py.
Usage: hip_resource_gate.py --so MODULE.so --build-log LOG --roster MODULE --expected-arch ARCHES [--tools DIR] --out GATE.json
       hip_resource_gate.py --unit-test
MODULE names the exact kernel roster in tools/kernel_rosters.json (the roster of ptxas_gate.py). ARCHES is one
PYTORCH_ROCM_ARCH value ("gfx1201" or "gfx1201;gfx1151"). For every arch the gate unbundles the code object from the
.hip_fatbin section of the .so (clang-offload-bundler; compressed bundles too), reads the amdhsa.kernels of its
NT_AMDGPU_METADATA note (llvm-readelf --notes) and disassembles it (llvm-objdump -d). It refuses unless, for every
arch, the metadata, the disassembly and the -Rpass-analysis=kernel-resource-usage remarks of the build log each name
every roster kernel exactly once and nothing else; every kernel has 0 VGPR and SGPR spills, 0 private segment, no
dynamic stack and wave32 in the metadata, ScratchSize, VGPRs Spill and SGPRs Spill of 0 in the remarks, and a nonempty
body without scratch_* or buffer_* (private segment buffer) instructions in the disassembly. Exit 0 when the gate
passes, 1 when it refuses, 2 on bad arguments."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

_REMARK = re.compile(r"remark:\s+(Function Name|ScratchSize \[bytes/lane\]|VGPRs Spill|SGPRs Spill|VGPRs|TotalSGPRs|"
                     r"Dynamic Stack|LDS Size \[bytes/block\]|Occupancy \[waves/SIMD\]):\s+(\S+)")
_FIELDS = (".name", ".vgpr_count", ".sgpr_count", ".vgpr_spill_count", ".sgpr_spill_count", ".private_segment_fixed_size",
           ".uses_dynamic_stack", ".wavefront_size", ".group_segment_fixed_size")
_PRIVATE_INSN = re.compile(r"\b(?:scratch_\w+|buffer_(?!gl[012]_inv\b|wbl2\b)\w+)")
_DIS_FN = re.compile(r"^[0-9a-fA-F]+ <([^>]+)>:\s*$")
_DIS_INSN = re.compile(r"^\s+[a-z_][a-z0-9_.]*(?:\s|$)")
ROSTERS = Path(__file__).with_name("kernel_rosters.json")


def load_roster(module: str) -> list[str]:
    names = json.loads(ROSTERS.read_text()).get(module)
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise SystemExit(f"{ROSTERS.name}: no unique roster for module {module!r}")
    return names


def parse_disassembly(text: str) -> dict[str, dict]:
    """llvm-objdump -d -> per function: instruction count and private (scratch_* / buffer_*) instruction count."""
    fns: dict[str, dict] = {}
    cur = None
    for line in text.splitlines():
        m = _DIS_FN.match(line)
        if m:
            if m.group(1) in fns:
                fns[m.group(1)]["dup"] = True
            cur = fns.setdefault(m.group(1), {"insns": 0, "private": 0, "dup": False})
            continue
        if cur is not None and _DIS_INSN.match(line):
            cur["insns"] += 1
            cur["private"] += len(_PRIVATE_INSN.findall(line.split("//", 1)[0]))
    return fns


def roster_errors(got: list[str], roster: list[str], where: str) -> list[str]:
    """Each roster name exactly once and nothing else: a missing, duplicate or substituted kernel refuses."""
    c = Counter(got)
    errs = []
    if set(roster) - set(c):
        errs.append(f"{where}: missing roster kernel(s) {sorted(set(roster) - set(c))[:5]}")
    if set(c) - set(roster):
        errs.append(f"{where}: kernel(s) outside the roster {sorted(set(c) - set(roster))[:5]}")
    if any(k > 1 for k in c.values()):
        errs.append(f"{where}: duplicate kernel(s) {sorted(n for n, k in c.items() if k > 1)[:5]}")
    return errs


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


def gate(kernels: dict[str, list[dict]], dis: dict[str, dict[str, dict]], remarks: list[dict], arches: list[str],
         roster: list[str]) -> list[str]:
    errors = []
    for a in arches:
        ks = kernels.get(a, [])
        errors += roster_errors([k.get(".name", "") for k in ks], roster, f"{a} metadata")
        for k in ks:
            want = {".vgpr_spill_count": "0", ".sgpr_spill_count": "0", ".private_segment_fixed_size": "0",
                    ".uses_dynamic_stack": "false", ".wavefront_size": "32"}
            for f, v in want.items():
                if k.get(f) != v:
                    errors.append(f"{a}: {k.get('.name')}: {f} = {k.get(f)} (want {v})")
        fns = dis.get(a, {})
        errors += roster_errors(list(fns), roster, f"{a} disassembly")
        for n, f in sorted(fns.items()):
            if n in roster and (f["insns"] <= 0 or f["private"] or f["dup"]):
                errors.append(f"{a}: {n}: {f['insns']} instructions, {f['private']} private, duplicate {f['dup']}")
    got, want = Counter(b["name"] for b in remarks), Counter(n for n in roster for _ in arches)
    if got != want:
        errors.append(f"build log remarks: {sum(got.values())} blocks, want each roster kernel once per arch "
                      f"(missing {sorted((want - got).elements())[:5]}, extra {sorted((got - want).elements())[:5]})")
    for b in remarks:
        for f in ("ScratchSize [bytes/lane]", "VGPRs Spill", "SGPRs Spill"):
            if b.get(f) != "0":
                errors.append(f"remark {b['name']}: {f} = {b.get(f)}")
    return errors


def self_test() -> dict:
    def meta(names, spill="0"):
        return "  amdhsa.kernels:\n" + "".join(f"""      - .agpr_count:     0
        .args:
          - .offset:         0
            .size:           8
            .value_kind:     global_buffer
        .group_segment_fixed_size: 0
        .name:           {n}
        .private_segment_fixed_size: 0
        .sgpr_count:     12
        .sgpr_spill_count: 0
        .uses_dynamic_stack: false
        .vgpr_count:     20
        .vgpr_spill_count: {spill}
        .wavefront_size: 32
""" for n in names) + "  amdhsa.target:   amdgcn-amd-amdhsa--gfx1201\n"

    def dis(names, insn="v_add_f32 v0, v1, v2", empty=()):
        return "".join(f"0000000000001900 <{n}>:\n" + ("" if n in empty else f"\t{insn}                // 000000001900: 0123\n")
                       for n in names)

    def rem(names, scratch="0"):
        return "".join(f"a.hip:1:0: remark: Function Name: {n} [-Rpass-analysis=kernel-resource-usage]\n"
                       f"a.hip:1:0: remark:     VGPRs: 20 [-R]\na.hip:1:0: remark:     ScratchSize [bytes/lane]: {scratch} [-R]\n"
                       f"a.hip:1:0: remark:     VGPRs Spill: 0 [-R]\na.hip:1:0: remark:     SGPRs Spill: 0 [-R]\n" for n in names)

    names = ["_Z9utq_testv", "_Z10utq_test2v"]
    sub = [names[0], "_Z10utq_otherv"]

    def run(m=names, d=None, r=names, spill="0", insn="v_add_f32 v0, v1, v2", empty=(), scratch="0"):
        return gate({"gfx1201": parse_metadata(meta(m, spill))},
                    {"gfx1201": parse_disassembly(dis(d if d is not None else m, insn, empty))},
                    parse_remarks(rem(r, scratch)), ["gfx1201"], names)

    ok = (run() == [] and run(insn="buffer_gl0_inv") == [] and run(insn="buffer_gl1_inv") == [])
    red = {"spill": run(spill="3"), "scratch_insn": run(insn="scratch_store_b32 off, v0, off"),
           "buffer_insn": run(insn="buffer_store_b32 v0, off, s[0:3], 0"),
           "buffer_load_insn": run(insn="buffer_load_b32 v0, off, s[0:3], 0"),
           "empty_dump": run(d=[]), "empty_body": run(empty=(names[1],)),
           "missing_meta": run(m=names[:1]), "duplicate_meta": run(m=names + names[:1]), "substituted_meta": run(m=sub),
           "substituted_dis": run(d=sub), "missing_remark": run(r=names[:1]), "duplicate_remark": run(r=names + names[:1]),
           "substituted_remark": run(r=sub), "remark_scratch": run(scratch="16")}
    ks = parse_metadata(meta(names))
    bad = [] if ok and all(red.values()) and ks[0][".vgpr_count"] == "20" and len(ks) == 2 else \
        ["self test"] + [k for k, v in red.items() if not v]
    return {"ok": not bad, "bad": bad, "controls": sorted(red)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--so")
    ap.add_argument("--build-log")
    ap.add_argument("--roster")
    ap.add_argument("--expected-arch")
    ap.add_argument("--tools")
    ap.add_argument("--out")
    ap.add_argument("--unit-test", action="store_true")
    a = ap.parse_args(argv)
    if a.unit_test:
        res = self_test()
        print(json.dumps(res))
        return 0 if res["ok"] else 1
    if not (a.so and a.build_log and a.roster and a.expected_arch and a.out):
        ap.error("--so, --build-log, --roster, --expected-arch and --out are required")
    roster = load_roster(a.roster)
    arches = [x for x in a.expected_arch.replace(",", ";").split(";") if x]
    report: dict = {"so": a.so, "arches": arches, "roster": a.roster, "roster_kernels": roster}
    tools = Path(a.tools) if a.tools else None
    try:
        with tempfile.TemporaryDirectory() as td:
            cos = code_objects(Path(a.so), arches, tools, Path(td))
            kernels, dis = {}, {}
            for arch, co in cos.items():
                kernels[arch] = parse_metadata(run([tool(tools, "llvm-readelf"), "--notes", str(co)]))
                dis[arch] = parse_disassembly(run([tool(tools, "llvm-objdump"), "-d", str(co)]))
        remarks = parse_remarks(Path(a.build_log).read_text(errors="replace"))
        errors = gate(kernels, dis, remarks, arches, roster)
        report.update(kernels=kernels, disassembly=dis, remarks=remarks)
    except Exception as exc:  # any missing tool, section or field refuses
        errors = [f"{type(exc).__name__}: {exc}"]
    report.update(errors=errors, verdict="PASS" if not errors else "FAIL")
    Path(a.out).write_text(json.dumps(report, indent=1))
    print(("HIP_GATE_PASS" if not errors else "HIP_GATE_FAIL ") + "; ".join(errors[:20]))
    return 0 if not errors else 1


if __name__ == "__main__":
    sys.exit(main())
