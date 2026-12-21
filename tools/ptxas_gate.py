#!/usr/bin/env python3
"""Strict ptxas/SASS gate for one pqx_ext CUDA module (not part of the package).
Usage: ptxas_gate.py --ptxas-log LOG --so MODULE.so --roster MODULE --expected-arch ARCHES --out GATE.json
       ptxas_gate.py --unit-test
MODULE names the exact entry-kernel roster in tools/kernel_rosters.json (mangled symbols). ARCHES is one
TORCH_CUDA_ARCH_LIST value ("12.1a", or "8.0;8.6;10.0a;12.1a"; "+PTX" is forbidden in qualified builds). For every
expected sm_XX the ptxas log must hold each roster kernel exactly once and no other entry, no other arch may appear,
the embedded cubins must be exactly the expected arches with zero embedded PTX sections, and the cuobjdump disassembly
of every arch must hold the roster kernels and the logged device functions only, each with instructions, without
LDL/STL. Exit 0 when the gate passes, 1 when it refuses, 2 on bad arguments."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROSTERS = Path(__file__).with_name("kernel_rosters.json")


def load_roster(module: str) -> list[str]:
    """The exact entry kernels of one module (the single roster of the CUDA and ROCm gates, the workflow and the audit)."""
    rosters = json.loads(ROSTERS.read_text())
    names = rosters.get(module)
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise SystemExit(f"{ROSTERS.name}: no unique roster for module {module!r}")
    return names

_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_PROPS = re.compile(r"Function properties for (\S+)")
_FRAME = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_USED = re.compile(r"Used (\d+) registers(?:, used (\d+) barriers)?(?:, \d+ bytes cumulative stack size)?(?:, (\d+) bytes smem)?")
_SASS_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_SASS_INSN = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/")
_SASS_ARCH = re.compile(r"^\s*arch\s*=\s*(sm_\d+[af]?)\s*$")
_ELF_LINE = re.compile(r"^\s*ELF file\s+\d+\s*:\s*(\S+)\s*$")
_ELF_ARCH = re.compile(r"\.(sm_\d+[af]?)\.cubin$")
_PTX_LINE = re.compile(r"^\s*PTX file\s+\d+\s*:\s*(\S+)\s*$")


def parse_ptxas_log(text: str) -> dict:
    """ptxas -v blocks -> per-function registers, stack frame and spills (fail-closed, no zero defaults)."""
    records: list[dict] = []
    entry_rec: dict | None = None
    props_rec: dict | None = None
    parse_errors: list[str] = []

    def add_rec(name: str, arch: str | None, is_entry: bool) -> dict:
        rec = {"name": name, "arch": arch, "entry": is_entry, "regs": None, "barriers": None,
               "smem": None, "stack_frame": None, "spill_stores": None, "spill_loads": None}
        records.append(rec)
        return rec

    for lineno, line in enumerate(text.splitlines(), 1):
        m = _ENTRY.search(line)
        if m:
            entry_rec = add_rec(m.group(1), m.group(2), True)
            props_rec = None
            continue
        m = _PROPS.search(line)
        if m:
            name = m.group(1)
            if entry_rec is not None and entry_rec["name"] == name and entry_rec["stack_frame"] is None:
                props_rec = entry_rec
            else:
                props_rec = add_rec(name, entry_rec["arch"] if entry_rec else None, False)
            continue
        m = _FRAME.search(line)
        if m:
            target = props_rec if props_rec is not None else entry_rec
            if target is None:
                parse_errors.append(f"line {lineno}: orphaned stack/spill record without preceding function")
                continue
            if target["stack_frame"] is not None:
                parse_errors.append(f"line {lineno}: duplicate stack/spill record for {target['name']}")
                continue
            target["stack_frame"], target["spill_stores"], target["spill_loads"] = (int(g) for g in m.groups())
            props_rec = None
            continue
        m = _USED.search(line)
        if m:
            if entry_rec is None:
                parse_errors.append(f"line {lineno}: orphaned register record without preceding entry function")
                continue
            if entry_rec["regs"] is not None:
                parse_errors.append(f"line {lineno}: duplicate register record for {entry_rec['name']}")
                continue
            entry_rec["regs"] = int(m.group(1))
            entry_rec["barriers"] = int(m.group(2)) if m.group(2) else None
            entry_rec["smem"] = int(m.group(3)) if m.group(3) else None
            entry_rec = None
            props_rec = None

    entries = [f for f in records if f["entry"]]
    # A multi-arch build compiles every kernel once per arch: an entry is a duplicate only within one arch.
    duplicate_entries = sorted(f"{n}@{a}" for (n, a), c in Counter((f["name"], f["arch"]) for f in entries).items() if c > 1)
    incomplete = sorted({
        f["name"] for f in records
        if f["stack_frame"] is None or f["spill_stores"] is None or f["spill_loads"] is None
        or (f["entry"] and f["regs"] is None)
    })
    return {
        "total_kernels": len(entries),
        "total_functions": len(records),
        "arches": sorted({f["arch"] for f in entries if f["arch"]}),
        "entries_by_arch": dict(sorted(Counter(str(f["arch"]) for f in entries).items())),
        "max_regs": max((f["regs"] for f in entries if f["regs"] is not None), default=0),
        "max_stack_frame": max((f["stack_frame"] for f in records if f["stack_frame"] is not None), default=0),
        "spilling": sorted({f["name"] for f in records if (f["spill_stores"] or 0) > 0 or (f["spill_loads"] or 0) > 0}),
        "stack_frames": sorted({f["name"] for f in records if (f["stack_frame"] or 0) > 0}),
        "incomplete": incomplete,
        "duplicate_entries": duplicate_entries,
        "parse_errors": parse_errors,
        "functions": sorted(records, key=lambda f: (f["name"], str(f["arch"]))),
    }


def expected_sm_arches(arch_list: str | None) -> list[str]:
    """TORCH_CUDA_ARCH_LIST -> ["sm_80", "sm_100a", ...] in order, duplicates removed ("10.0a" -> "sm_100a").
    Does not strip "+PTX": qualified builds forbid PTX fallback tokens."""
    out: list[str] = []
    for tok in re.split(r"[;,\s]+", (arch_list or "").strip()):
        if not tok:
            continue
        sm = "sm_" + tok.replace(".", "") if re.fullmatch(r"\d+\.\d+[af]?", tok) else tok
        if sm not in out:
            out.append(sm)
    return out


def _ptx_errors(ptx) -> list[str]:
    if not isinstance(ptx, dict):
        return []
    if not ptx.get("checked"):
        return [f"PTX inventory not checked: {ptx.get('reason')}"]
    files = ptx.get("files") or []
    if files:
        return [f"unexpected embedded PTX section(s) (PTX JIT fallback forbidden): {files[:5]}"]
    return []


def _elf_errors(elf, want: list[str]) -> list[str]:
    if not isinstance(elf, dict):
        return []
    if not elf.get("checked"):
        return [f"ELF architecture inventory not checked: {elf.get('reason')}"]
    got = set(elf.get("arches") or ())
    exp = set(want)
    errs = []
    if not got:
        errs.append("ELF architecture inventory is empty")
    if got - exp:
        errs.append(f"unexpected embedded cubin arch(es) {sorted(got - exp)} (expected {sorted(exp)})")
    if exp - got:
        errs.append(f"missing embedded cubin arch(es) {sorted(exp - got)} (expected {sorted(exp)})")
    return errs


def roster_errors(got: list[str], roster: list[str], where: str) -> list[str]:
    """Each roster name exactly once and nothing else: a missing, duplicate or substituted kernel refuses."""
    c = Counter(got)
    errs = []
    if sorted(set(roster) - set(c)):
        errs.append(f"{where}: missing roster kernel(s) {sorted(set(roster) - set(c))[:5]}")
    if sorted(set(c) - set(roster)):
        errs.append(f"{where}: kernel(s) outside the roster {sorted(set(c) - set(roster))[:5]}")
    if sorted(n for n, k in c.items() if k > 1):
        errs.append(f"{where}: duplicate kernel(s) {sorted(n for n, k in c.items() if k > 1)[:5]}")
    return errs


def _sass_errors(sass, roster: list[str], device_fns: set[str], where: str) -> list[str]:
    if not isinstance(sass, dict):
        return [f"SASS check missing{where}"]
    if not sass.get("checked"):
        return [f"SASS not checked{where}: {sass.get('reason')}"]
    errors = []
    if (sass.get("ldl_count") or 0) > 0 or (sass.get("stl_count") or 0) > 0:
        errors.append(f"SASS local memory ops detected{where}: LDL={sass.get('ldl_count')} STL={sass.get('stl_count')}")
    seen = set(sass.get("functions_checked") or ())
    errors += roster_errors([n for n in seen if n not in device_fns], roster, f"SASS{where}")
    return errors


def gate(report: dict, allow_stack_frame: bool, roster: list[str], expected_arch: str, require_sass: bool = True) -> list[str]:
    want = expected_sm_arches(expected_arch)
    errors = []
    if any("+PTX" in tok or not re.fullmatch(r"sm_\d+[af]?", tok) for tok in want):
        errors.append(f"invalid or +PTX arch token(s) in expected_arch {expected_arch!r} (qualified builds require exact native cubins)")
    if report.get("parse_errors"):
        errors.append(f"ptxas parse errors: {report['parse_errors'][:5]}")
    if report.get("incomplete"):
        errors.append(f"incomplete ptxas records (missing regs/frame/spill): {report['incomplete'][:5]}")
    entries = [f for f in report.get("functions", []) if f.get("entry")]
    if not entries:
        errors.append("no ptxas kernel entries parsed")
    seen = {f["arch"] for f in entries}
    if seen - set(want):
        errors.append(f"unexpected ptxas target arch(es) {sorted(map(str, seen - set(want)))} (expected {want})")
    for sm in want:
        errors += roster_errors([f["name"] for f in entries if f["arch"] == sm], roster, f"ptxas {sm}")
    if report.get("spilling"):
        errors.append(f"register spills in {len(report['spilling'])} function(s): {report['spilling']}")
    if report.get("stack_frames") and not allow_stack_frame:
        errors.append(f"stack frame in {len(report['stack_frames'])} function(s): {report['stack_frames']}")
    errors += _elf_errors(report.get("elf"), want)
    errors += _ptx_errors(report.get("ptx"))
    device_fns = {f["name"] for f in report.get("functions", []) if not f.get("entry")}
    sass_by_arch = report.get("sass_by_arch")
    if require_sass or sass_by_arch is not None:
        if not isinstance(sass_by_arch, dict):
            errors.append("SASS check missing")
        else:
            for sm in want:
                errors += _sass_errors(sass_by_arch.get(sm), roster, device_fns, f" for {sm}")
    return errors


def parse_sass_output(text: str, max_samples: int = 20) -> dict:
    lines = text.splitlines()
    cur_fn: str | None = None
    fn_insns: dict[str, int] = {}
    per_fn: dict[str, list[int]] = {}
    samples: list[str] = []
    ldl = stl = 0
    for idx, line in enumerate(lines):
        fm = _SASS_FN.search(line)
        if fm:
            cur_fn = fm.group(1)
            fn_insns.setdefault(cur_fn, 0)
            continue
        if cur_fn is None:
            continue
        if _SASS_INSN.match(line):
            fn_insns[cur_fn] += 1
        nl = len(re.findall(r"\bLDL(?:\.[A-Z0-9]+)?\b", line))
        ns = len(re.findall(r"\bSTL(?:\.[A-Z0-9]+)?\b", line))
        if nl or ns:
            ldl += nl
            stl += ns
            cnt = per_fn.setdefault(cur_fn, [0, 0])
            cnt[0] += nl
            cnt[1] += ns
            if len(samples) < max_samples:
                prev = lines[idx - 1].strip() if idx > 0 and not _SASS_FN.search(lines[idx - 1]) else ""
                ctx = f"{prev} | " if prev else ""
                samples.append(f"{cur_fn} [L{idx + 1}]: {ctx}{line.strip()}")
    if not fn_insns:
        return {"checked": False, "reason": "cuobjdump produced no SASS functions"}
    empty_fns = sorted(k for k, c in fn_insns.items() if c == 0)
    if empty_fns:
        return {"checked": False, "reason": f"SASS functions with empty instruction bodies: {empty_fns[:5]}"}
    out: dict = {"checked": True, "ldl_count": ldl, "stl_count": stl,
                 "functions_checked": sorted(fn_insns), "total_insns": sum(fn_insns.values())}
    if per_fn:
        out["per_function"] = {k: {"ldl": v[0], "stl": v[1]} for k, v in sorted(per_fn.items())}
        out["samples"] = samples
    return out


def parse_elf_list(text: str) -> dict:
    """Parse `cuobjdump --list-elf` output into the exact set of embedded sm_XX cubin arches (fail-closed)."""
    files: list[str] = []
    arches: set[str] = set()
    for line in text.splitlines():
        if not line.lstrip().startswith("ELF file"):
            continue
        m = _ELF_LINE.match(line)
        if not m:
            return {"checked": False, "reason": f"unparseable ELF list line: {line.strip()[:120]}"}
        fname = m.group(1)
        am = _ELF_ARCH.search(fname)
        if not am:
            return {"checked": False, "reason": f"ELF entry lacks .sm_XX.cubin suffix: {fname[:120]}"}
        files.append(fname)
        arches.add(am.group(1))
    if not files:
        return {"checked": False, "reason": "cuobjdump --list-elf reported no embedded ELF cubins"}
    return {"checked": True, "arches": sorted(arches), "files": files}


def parse_ptx_list(text: str) -> dict:
    """Parse `cuobjdump --list-ptx` output into embedded PTX sections (qualified builds require zero PTX)."""
    files: list[str] = []
    for line in text.splitlines():
        if not line.lstrip().startswith("PTX file"):
            continue
        m = _PTX_LINE.match(line)
        if not m:
            return {"checked": False, "reason": f"unparseable PTX list line: {line.strip()[:120]}"}
        files.append(m.group(1))
    return {"checked": True, "files": files}


def _list_ptx_arches(so: str) -> dict:
    cp = subprocess.run(["cuobjdump", "--list-ptx", so], capture_output=True, text=True)
    return parse_ptx_list(cp.stdout) if cp.returncode == 0 else {"checked": False, "reason": f"cuobjdump --list-ptx rc={cp.returncode}"}


def _list_elf_arches(so: str) -> dict:
    cp = subprocess.run(["cuobjdump", "--list-elf", so], capture_output=True, text=True)
    return parse_elf_list(cp.stdout) if cp.returncode == 0 else {"checked": False, "reason": f"cuobjdump --list-elf rc={cp.returncode}"}


def _dump_sass(so: str, sm: str) -> dict:
    cmd = ["cuobjdump", "--gpu-architecture", sm, "--dump-sass", so]
    cp = subprocess.run(cmd, capture_output=True, text=True)
    if cp.returncode != 0:
        return {"checked": False, "reason": f"cuobjdump rc={cp.returncode}"}
    headers = sorted({_SASS_ARCH.match(ln).group(1) for ln in cp.stdout.splitlines() if _SASS_ARCH.match(ln)})
    if headers != [sm]:
        return {"checked": False, "reason": f"cuobjdump --gpu-architecture {sm} emitted arch headers {headers}"}
    out = parse_sass_output(cp.stdout)
    out["arch_headers"] = headers
    return out


def self_test() -> dict:
    """Synthetic ptxas/SASS cases: each clean case must pass, each defect case must be refused."""
    def log(names, arch="sm_121a", spill=0, stack=0):
        return "".join(f"ptxas info    : Compiling entry function '{n}' for '{arch}'\nptxas info    : Function properties for {n}\n"
                       f"    {stack} bytes stack frame, {spill} bytes spill stores, {spill} bytes spill loads\n"
                       f"ptxas info    : Used 64 registers, used 1 barriers, 0 bytes smem\n" for n in names)

    def sass(names, ldl=False, empty=()):
        return "".join(f"\t\tFunction : {n}\n" + ("" if n in empty else "        /*0000*/                   MOV R1, c[0x0][0x28] ;\n")
                       + ("        /*0010*/                   LDL R2, [R1] ;\n" if ldl else "") for n in names)

    names = [f"optb_k{i}" for i in range(14)]
    sub = names[:-1] + ["optb_other"]                                   # same count, one kernel substituted
    elf1 = parse_elf_list("ELF file    1: _optb.1.sm_121a.cubin\n")
    elf1_plain = parse_elf_list("ELF file    1: _optb.1.sm_121.cubin\n")
    elf2 = parse_elf_list("ELF file    1: _optb.1.sm_80.cubin\nELF file    2: _optb.2.sm_121a.cubin\n")
    ptx_empty = parse_ptx_list("")
    ptx_bad = parse_ptx_list("PTX file    1: _optb.1.sm_80.ptx\n")

    def run(lg, ss, arches="12.1a", elf=None, roster=names, ptx=ptx_empty):
        rep = parse_ptxas_log(lg)
        rep["sass_by_arch"] = {sm: parse_sass_output(t) for sm, t in ss.items()} if ss is not None else None
        rep["elf"] = elf if elf is not None else (elf1 if arches == "12.1a" else elf2)
        rep["ptx"] = ptx
        return gate(rep, False, roster, arches)

    both = log(names, "sm_80") + log(names, "sm_121a")
    s2 = {"sm_80": sass(names), "sm_121a": sass(names)}
    m = "8.0;12.1a"
    passes = {"single_clean": run(log(names), {"sm_121a": sass(names)}), "multi_clean": run(both, s2, m)}
    fails = {
        "spill": run(log(names, spill=8), {"sm_121a": sass(names)}),
        "stack": run(log(names, stack=16), {"sm_121a": sass(names)}),
        "ldl": run(log(names), {"sm_121a": sass(names, ldl=True)}),
        "missing_sass": run(log(names), None), "empty_dump": run(log(names), {"sm_121a": ""}),
        "empty_kernel_body": run(log(names), {"sm_121a": sass(names, empty=(names[3],))}),
        "missing_kernel": run(log(names[:-1]), {"sm_121a": sass(names[:-1])}),
        "duplicate_kernel": run(log(names) + log(names[:1]), {"sm_121a": sass(names)}),
        "substituted_kernel": run(log(sub), {"sm_121a": sass(sub)}),
        "substituted_sass_only": run(log(names), {"sm_121a": sass(sub)}),
        "sass_missing_kernel": run(log(names), {"sm_121a": sass(names[:-1])}),
        "wrong_arch": run(log(names, "sm_90"), {"sm_121a": sass(names)}),
        "elf_extra_arch": run(log(names), {"sm_121a": sass(names)}, elf=elf2),
        "elf_plain_121_not_121a": run(log(names), {"sm_121a": sass(names)}, elf=elf1_plain),
        "elf_empty": run(log(names), {"sm_121a": sass(names)}, elf=parse_elf_list("")),
        "elf_malformed": run(log(names), {"sm_121a": sass(names)}, elf=parse_elf_list("ELF file 1: bad.bin\n")),
        "ptx_embedded": run(log(names), {"sm_121a": sass(names)}, ptx=ptx_bad),
        "ptx_in_expected_arch": run(both, s2, "8.0;12.1a+PTX"),
        "multi_missing_arch": run(log(names, "sm_80"), s2, m),
        "multi_unexpected_arch": run(both + log(names, "sm_90"), s2, m),
        "multi_duplicate_one_arch": run(both + log(names[:1], "sm_80"), s2, m),
        "multi_missing_one_arch": run(log(names, "sm_80") + log(names[:-1], "sm_121a"), s2, m),
        "multi_spill_one_arch": run(log(names, "sm_80") + log(names, "sm_121a", spill=4), s2, m),
        "multi_sass_missing_kernel": run(both, {"sm_80": sass(names), "sm_121a": sass(names[:-1])}, m),
        "multi_sass_missing_arch": run(both, {"sm_80": sass(names)}, m),
        "multi_sass_ldl_one_arch": run(both, {"sm_80": sass(names, ldl=True), "sm_121a": sass(names)}, m),
        "multi_elf_missing_arch": run(both, s2, m, elf=elf1),
    }
    arches = expected_sm_arches("8.0;8.6;10.0a;12.0a 12.1a;12.1a")
    rosters = json.loads(ROSTERS.read_text())
    bad = [k for k, v in passes.items() if v] + [k for k, v in fails.items() if not v]
    if arches != ["sm_80", "sm_86", "sm_100a", "sm_120a", "sm_121a"]:
        bad.append(f"expected_sm_arches: {arches}")
    bad += [f"roster {k} is not unique" for k, v in rosters.items() if len(set(v)) != len(v) or not v]
    return {"ok": not bad, "bad": bad, "pass_cases": sorted(passes), "fail_cases": {k: v[0][:100] for k, v in fails.items() if v}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--ptxas-log")
    ap.add_argument("--so")
    ap.add_argument("--roster")
    ap.add_argument("--expected-arch")
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.unit_test:
        res = self_test()
        print(json.dumps(res, indent=1))
        print("UNIT_PASS" if res["ok"] else "UNIT_FAIL")
        return 0 if res["ok"] else 1
    if not (a.ptxas_log and a.so and a.roster and a.expected_arch and a.out):
        ap.error("--ptxas-log, --so, --roster, --expected-arch and --out are required")
    want = expected_sm_arches(a.expected_arch)
    if not want:
        ap.error("--expected-arch parsed to an empty architecture list")
    roster = load_roster(a.roster)
    rep = parse_ptxas_log(open(a.ptxas_log).read())
    rep.update(expected_arches=want, roster=a.roster, roster_kernels=roster)
    rep["elf"] = _list_elf_arches(a.so)
    rep["ptx"] = _list_ptx_arches(a.so)
    rep["sass_by_arch"] = {sm: _dump_sass(a.so, sm) for sm in want}
    errors = gate(rep, False, roster, a.expected_arch)
    rep["gate_errors"] = errors
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print("GATE_PASS" if not errors else "GATE_FAIL: " + "; ".join(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
