#!/usr/bin/env python3
"""Strict ptxas/SASS gate for one pqx_ext CUDA module (not part of the package).
Usage: ptxas_gate.py --ptxas-log LOG --so MODULE.so|--sass SASS.txt --expected-kernels N --expected-arch ARCHES
       [--entry-token TOKEN ...] --out GATE.json
       ptxas_gate.py --unit-test
ARCHES is one TORCH_CUDA_ARCH_LIST value ("12.1a", or "8.0;8.6;10.0a;12.1a"; "+PTX" is ignored). With one arch the
gate is the single-arch gate. With several, every expected sm_XX must appear in the ptxas log with exactly N entry
kernels, no other arch may appear, and (--so) cuobjdump must disassemble every entry kernel of every arch.
Exit 0 when the gate passes, 1 when it refuses, 2 on bad arguments."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter

EXPECTED_ENTRY_COUNT = 17
EXPECTED_ENTRY_TOKENS = ("xr_rot_kernel", "xr_post_kernel", "xr_gemv_kernel", "xr_mma_kernel", "xr_recon_kernel")

_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '([^']+)'")
_PROPS = re.compile(r"Function properties for (\S+)")
_FRAME = re.compile(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads")
_USED = re.compile(r"Used (\d+) registers(?:, used (\d+) barriers)?(?:, \d+ bytes cumulative stack size)?(?:, (\d+) bytes smem)?")
_SASS_FN = re.compile(r"^\s*Function\s*:\s*(\S+)")
_SASS_INSN = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/")
_SASS_ARCH = re.compile(r"^\s*arch\s*=\s*(sm_\d+[af]?)\s*$")
_ELF_LINE = re.compile(r"^\s*ELF file\s+\d+\s*:\s*(\S+)\s*$")
_ELF_ARCH = re.compile(r"\.(sm_\d+[af]?)\.cubin$")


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
    """TORCH_CUDA_ARCH_LIST -> ["sm_80", "sm_100a", ...] in order, duplicates removed ("10.0a" -> "sm_100a")."""
    out: list[str] = []
    for tok in re.split(r"[;,\s]+", (arch_list or "").strip()):
        tok = tok.removesuffix("+PTX")
        if not tok:
            continue
        sm = "sm_" + tok.replace(".", "") if re.fullmatch(r"\d+\.\d+[af]?", tok) else tok
        if sm not in out:
            out.append(sm)
    return out


def _expected_sm_arch(arch_list: str | None) -> str | None:
    arches = expected_sm_arches(arch_list)
    return arches[0] if arches else None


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


def _sass_errors(sass, entry_names: list, expected_entries: int | None, where: str = "") -> list[str]:
    if not isinstance(sass, dict):
        return [f"SASS check missing{where}"]
    if not sass.get("checked"):
        return [f"SASS not checked{where}: {sass.get('reason')}"]
    errors = []
    if (sass.get("ldl_count") or 0) > 0 or (sass.get("stl_count") or 0) > 0:
        errors.append(f"SASS local memory ops detected{where}: LDL={sass.get('ldl_count')} STL={sass.get('stl_count')}")
    if (sass.get("total_insns") or 0) <= 0:
        errors.append(f"SASS report contains zero instructions{where}")
    seen_fns = set(sass.get("functions_checked") or ())
    if entry_names:
        missing_sass = sorted(n for n in entry_names if n not in seen_fns)
        if missing_sass:
            errors.append(f"SASS missing disassembly{where} for {len(missing_sass)} entry kernel(s): {missing_sass[:5]}")
    elif expected_entries and len(seen_fns) < expected_entries:
        errors.append(f"SASS has {len(seen_fns)} functions{where}, expected {expected_entries}")
    return errors


def _gate_multi(report: dict, allow_stack_frame: bool, expected_entries: int | None, want: list[str],
                require_sass: bool) -> list[str]:
    errors = []
    if report.get("parse_errors"):
        errors.append(f"ptxas parse errors: {report['parse_errors'][:5]}")
    if report.get("duplicate_entries"):
        errors.append(f"duplicate (entry, arch) pairs in ptxas log: {report['duplicate_entries'][:5]}")
    if report.get("incomplete"):
        errors.append(f"incomplete ptxas records (missing regs/frame/spill): {report['incomplete'][:5]}")
    entries = [f for f in report.get("functions", []) if f.get("entry")]
    if not entries:
        errors.append("no ptxas kernel entries parsed")
    seen = {f["arch"] for f in entries}
    if seen - set(want):
        errors.append(f"unexpected ptxas target arch(es) {sorted(map(str, seen - set(want)))} (expected {want})")
    if entries and set(want) - seen:
        errors.append(f"expected arch(es) missing from the ptxas log: {sorted(set(want) - seen)}")
    by_arch = {sm: [f["name"] for f in entries if f["arch"] == sm] for sm in want}
    for sm, names in by_arch.items():
        if sm in seen and expected_entries is not None and len(names) != expected_entries:
            errors.append(f"expected {expected_entries} entry kernels for {sm}, parsed {len(names)}")
        if sm in seen and expected_entries == EXPECTED_ENTRY_COUNT:
            errors += [f"missing expected entry kernel matching '{t}' for {sm}" for t in EXPECTED_ENTRY_TOKENS
                       if not any(t in n for n in names)]
    if report.get("spilling"):
        errors.append(f"register spills in {len(report['spilling'])} function(s): {report['spilling']}")
    if report.get("stack_frames") and not allow_stack_frame:
        errors.append(f"stack frame in {len(report['stack_frames'])} function(s): {report['stack_frames']}")
    errors += _elf_errors(report.get("elf"), want)
    sass_by_arch = report.get("sass_by_arch")
    if require_sass or sass_by_arch is not None:
        if not isinstance(sass_by_arch, dict):
            errors.append("SASS check missing")
        else:
            for sm in want:
                errors += _sass_errors(sass_by_arch.get(sm), by_arch[sm], expected_entries, f" for {sm}")
    return errors


def gate(report: dict, allow_stack_frame: bool, expected_entries: int | None = EXPECTED_ENTRY_COUNT,
         expected_arch: str | None = None, require_sass: bool = False) -> list[str]:
    want = expected_sm_arches(expected_arch)
    if len(want) > 1:
        return _gate_multi(report, allow_stack_frame, expected_entries, want, require_sass)
    errors = []
    if report.get("parse_errors"):
        errors.append(f"ptxas parse errors: {report['parse_errors'][:5]}")
    if report.get("duplicate_entries"):
        errors.append(f"duplicate entry symbols in ptxas log: {report['duplicate_entries']}")
    if report.get("incomplete"):
        errors.append(f"incomplete ptxas records (missing regs/frame/spill): {report['incomplete'][:5]}")
    tk = report.get("total_kernels", 0)
    if tk == 0:
        errors.append("no ptxas kernel entries parsed")
    elif expected_entries is not None and tk != expected_entries:
        errors.append(f"expected {expected_entries} entry kernels, parsed {tk}")
    if expected_entries == EXPECTED_ENTRY_COUNT:
        names = [f["name"] for f in report.get("functions", []) if f.get("entry")]
        for tok in EXPECTED_ENTRY_TOKENS:
            if not any(tok in n for n in names):
                errors.append(f"missing expected entry kernel matching '{tok}'")
    if expected_arch is not None:
        sm = _expected_sm_arch(expected_arch)
        arches = report.get("arches", [])
        if sm and arches and any(a != sm for a in arches):
            errors.append(f"unexpected ptxas target arch(es) {arches} (expected {sm})")
    if report.get("spilling"):
        errors.append(f"register spills in {len(report['spilling'])} function(s): {report['spilling']}")
    if report.get("stack_frames") and not allow_stack_frame:
        errors.append(f"stack frame in {len(report['stack_frames'])} function(s): {report['stack_frames']}")
    if want:
        errors += _elf_errors(report.get("elf"), want)
    sass = report.get("sass")
    if require_sass or isinstance(sass, dict):
        entry_names = [f["name"] for f in report.get("functions", []) if f.get("entry")]
        errors += _sass_errors(sass, entry_names, expected_entries)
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

    def sass(names, ldl=False):
        return "".join(f"\t\tFunction : {n}\n        /*0000*/                   MOV R1, c[0x0][0x28] ;\n"
                       + ("        /*0010*/                   LDL R2, [R1] ;\n" if ldl else "") for n in names)

    names = [f"optb_k{i}" for i in range(14)]

    def one(lg, ss, n=14):
        rep = parse_ptxas_log(lg)
        rep["sass"] = parse_sass_output(ss) if ss is not None else None
        return gate(rep, False, n, "12.1a", require_sass=True)

    def multi(lg, ss, n=14, arches="8.0;12.1a+PTX"):
        rep = parse_ptxas_log(lg)
        rep["sass_by_arch"] = {sm: parse_sass_output(t) for sm, t in ss.items()}
        return gate(rep, False, n, arches, require_sass=True)

    both = log(names, "sm_80") + log(names, "sm_121a")
    clean_sass = {"sm_80": sass(names), "sm_121a": sass(names)}
    elf_single = parse_elf_list("ELF file    1: _optb.1.sm_121a.cubin\n")
    elf_multi = parse_elf_list("ELF file    1: _optb.1.sm_80.cubin\nELF file    2: _optb.2.sm_121a.cubin\n")
    rep_s_elf = parse_ptxas_log(log(names))
    rep_s_elf["sass"] = parse_sass_output(sass(names))
    rep_s_elf["elf"] = elf_single
    rep_m_elf = parse_ptxas_log(both)
    rep_m_elf["sass_by_arch"] = {sm: parse_sass_output(t) for sm, t in clean_sass.items()}
    rep_m_elf["elf"] = elf_multi
    passes = {
        "single_clean": one(log(names), sass(names)), "multi_clean": multi(both, clean_sass),
        "single_elf_clean": gate(rep_s_elf, False, 14, "12.1a", require_sass=True),
        "multi_elf_clean": gate(rep_m_elf, False, 14, "8.0;12.1a+PTX", require_sass=True),
    }
    fails = {
        "single_spill": one(log(names, spill=8), sass(names)), "single_stack": one(log(names, stack=16), sass(names)),
        "single_ldl": one(log(names), sass(names, ldl=True)), "single_missing_sass": one(log(names), None),
        "single_empty_sass": one(log(names), ""), "single_missing_entry_sass": one(log(names), sass(names[:-1])),
        "single_wrong_count": one(log(names[:-1]), sass(names[:-1])),
        "single_duplicate": one(log(names) + log(names[:1]), sass(names), 15),
        "single_wrong_arch": one(log(names, "sm_90"), sass(names)),
        "single_elf_extra_arch": gate(dict(rep_s_elf, elf=elf_multi), False, 14, "12.1a", require_sass=True),
        "single_elf_wrong_arch": gate(dict(rep_s_elf, elf=parse_elf_list("ELF file 1: a.1.sm_90.cubin\n")), False, 14, "12.1a", require_sass=True),
        "single_elf_empty": gate(dict(rep_s_elf, elf=parse_elf_list("")), False, 14, "12.1a", require_sass=True),
        "single_elf_malformed": gate(dict(rep_s_elf, elf=parse_elf_list("ELF file 1: bad.bin\n")), False, 14, "12.1a", require_sass=True),
        "multi_missing_arch": multi(log(names, "sm_80"), clean_sass),
        "multi_unexpected_arch": multi(both + log(names, "sm_90"), clean_sass),
        "multi_duplicate_name_arch": multi(both + log(names[:1], "sm_80"), clean_sass),
        "multi_wrong_count_one_arch": multi(log(names, "sm_80") + log(names[:-1], "sm_121a"), clean_sass),
        "multi_spill_one_arch": multi(log(names, "sm_80") + log(names, "sm_121a", spill=4), clean_sass),
        "multi_sass_missing_entry": multi(both, {"sm_80": sass(names), "sm_121a": sass(names[:-1])}),
        "multi_sass_missing_arch": multi(both, {"sm_80": sass(names)}),
        "multi_sass_ldl_one_arch": multi(both, {"sm_80": sass(names, ldl=True), "sm_121a": sass(names)}),
        "multi_elf_extra_arch": gate(dict(rep_m_elf, elf=parse_elf_list("ELF file 1: a.1.sm_80.cubin\nELF file 2: a.2.sm_90.cubin\nELF file 3: a.3.sm_121a.cubin\n")), False, 14, "8.0;12.1a+PTX", require_sass=True),
        "multi_elf_missing_arch": gate(dict(rep_m_elf, elf=elf_single), False, 14, "8.0;12.1a+PTX", require_sass=True),
    }
    arches = expected_sm_arches("8.0;8.6+PTX;10.0a;12.0a 12.1a;12.1a")
    bad = [k for k, v in passes.items() if v] + [k for k, v in fails.items() if not v]
    if arches != ["sm_80", "sm_86", "sm_100a", "sm_120a", "sm_121a"]:
        bad.append(f"expected_sm_arches: {arches}")
    return {"ok": not bad, "bad": bad, "pass_cases": sorted(passes), "fail_cases": {k: v[0][:100] for k, v in fails.items() if v}}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--ptxas-log")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--so")
    src.add_argument("--sass")
    ap.add_argument("--expected-kernels", type=int)
    ap.add_argument("--expected-arch")
    ap.add_argument("--entry-token", action="append", default=[])
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.unit_test:
        res = self_test()
        print(json.dumps(res, indent=1))
        print("UNIT_PASS" if res["ok"] else "UNIT_FAIL")
        return 0 if res["ok"] else 1
    if not (a.ptxas_log and (a.so or a.sass) and a.expected_kernels is not None and a.expected_arch and a.out):
        ap.error("--ptxas-log, --so or --sass, --expected-kernels, --expected-arch and --out are required")
    want = expected_sm_arches(a.expected_arch)
    if not want:
        ap.error("--expected-arch parsed to an empty architecture list")
    if len(want) > 1 and a.sass:
        ap.error("several expected arches need --so (one cuobjdump --gpu-architecture dump per arch)")
    rep = parse_ptxas_log(open(a.ptxas_log).read())
    rep["expected_arches"] = want
    if a.so:
        rep["elf"] = _list_elf_arches(a.so)
    if len(want) > 1:
        rep["sass_by_arch"] = {sm: _dump_sass(a.so, sm) for sm in want}
    elif a.so:
        rep["sass"] = _dump_sass(a.so, want[0])
    else:
        rep["sass"] = parse_sass_output(open(a.sass).read())
    # gate() also checks the ext_rates entry roster when N is 17; --entry-token adds a roster (per arch) for any module.
    errors = gate(rep, False, a.expected_kernels, a.expected_arch, require_sass=True)
    for sm in want:
        names = [f["name"] for f in rep.get("functions", []) if f.get("entry") and (len(want) == 1 or f["arch"] == sm)]
        where = f" for {sm}" if len(want) > 1 else ""
        errors += [f"missing expected entry kernel matching '{t}'{where}" for t in a.entry_token if not any(t in n for n in names)]
    rep["gate_errors"] = errors
    with open(a.out, "w") as f:
        json.dump(rep, f, indent=1)
    print("GATE_PASS" if not errors else "GATE_FAIL: " + "; ".join(errors))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
