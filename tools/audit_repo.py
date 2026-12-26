#!/usr/bin/env python3
"""Audit of the pqx_ext source tree, its sdist and its wheels (not part of the package).
Standard library only; PyYAML is optional (--check-workflows prints SKIP for the YAML checks without it).
Run from anywhere with `python -I -B tools/audit_repo.py [options]`:
  --check-git [--strict-clean]  audit the files `git ls-files` lists (strict: no untracked file either)
  --check-workflows             pinned actions, minimal permissions, no expression inside a run: script
  --sdist PATH                  audit the sdist members against the tree
  --wheel PATH [--gated-so F]   audit one wheel (F: sha256sum lines of the five gated .so files:
                                _urtq, _urtq_encode, _native_fp, _ring, _uva_gather)
Exit 0 when every check passes, 1 when one fails."""
import argparse
import ast
import hashlib
import importlib.util
import ipaddress
import json
import os
import re
import stat
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from email import policy
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parent.parent
VERSION = "0.4.1"
DIST = f"pqx_ext-{VERSION}"
MODULES = ("urtq", "urtq_encode", "native_fp", "ring", "uva_gather")
results = {}


def check(name):
    def deco(fn):
        try:
            results[name] = {"ok": True, "detail": fn()}
        except Exception as exc:  # a failed check is recorded, the others still run
            results[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
        return fn
    return deco


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def read(rel: str) -> str:
    return (ROOT / rel).read_text(encoding="utf-8")


M = json.loads(read("manifest.json"))
CSRC = {rel: sha((ROOT / rel).read_bytes()) for rel in sorted(
    str(PurePosixPath(Path(dp).relative_to(ROOT), f)) for dp, _, fs in os.walk(ROOT / "csrc") for f in fs)}
LICENSE_FILES = tuple(re.findall(r'"([^"]+)"', re.search(r"^license-files = \[(.*)\]$", read("pyproject.toml"), re.M).group(1)))
PY_FILES = ("pqx_ext/__init__.py", "pqx_ext/encode.py", "pqx_ext/native_fp.py", "pqx_ext/uva_gather.py")
PACKAGE_FILES = (*PY_FILES, "setup.py", "pyproject.toml", "manifest.json", "MANIFEST.in", "README.md")
SDIST_GENERATED = {"PKG-INFO", "setup.cfg"} | {f"pqx_ext.egg-info/{n}" for n in (
    "PKG-INFO", "SOURCES.txt", "dependency_links.txt", "requires.txt", "top_level.txt")}
PRIVATE = re.compile(r"(^|/)(runs|scripts|build|dist|\.git|__pycache__)/|(^|/)(REPORT\.md|SHA256SUMS)$|(^|/)(submit_build_|driver_build_|"
                     r"dry-run-command-)|\.(whl|so|o|py[co])$|_hip\.|\.hip$|(^|/)hip_(?!resource_gate\.py$)[^/]*$")

# ---- Public hygiene, license and secret rules. Literals are split so this file does not match its own audit. ----
CHECKS = {
    "host path": re.compile("|".join("/" + part + "/" for part in ("home", "mnt", "tmp", "root", "var")), re.I),
    "email address": re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}"),
    "restrictive license": re.compile("|".join((
        r"\b(?:a|l)?g" + r"pl(?:v?\d[\d.]*)?\b", "general public " + "licen[cs]e", r"\bcopy" + r"left\b",
        r"SPDX-License-" + r"Identifier:\s*(?!MIT\b)\S+")), re.I),
    "secret": re.compile("|".join((
        r"(?<![A-Za-z0-9])g" + r"h[pousr]_[A-Za-z0-9]{20,}",
        r"(?<![A-Za-z0-9])github_" + r"pat_[A-Za-z0-9_]{22,}",
        r"(?<![A-Za-z0-9])AK" + r"IA[0-9A-Z]{16}(?![A-Za-z0-9])",
        "-----BEGIN " + "(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"))),
    "entropy codec": re.compile(r"\br" + r"ANS\b", re.I),
    "third-party legacy reference": re.compile("|".join((
        r"\bTurbo" + r"derp\b",
        r"\bAdel\s+" + r"Johar\b",
        r"\brocm_wmma_" + r"gemm\b",
        r"exlla" + r"mav3",
        r"THIRD_PARTY_" + r"NOTICES",
        r"PROVENANCE\." + r"txt",
        r"csrc/" + r"vendor\b",
    )), re.I),
}
BINARY_CHECKS = ("host path", "secret", "third-party legacy reference")
IPV4 = re.compile(r"(?<![\d.])(?:\d{1,3}\.){3}\d{1,3}(?!\d|\.\d)")
MIT_BODY = (
    "Permission is hereby granted, free of charge, to any person obtaining a copy "
    'of this software and associated documentation files (the "Software"), to deal '
    "in the Software without restriction, including without limitation the rights "
    "to use, copy, modify, merge, publish, distribute, sublicense, and/or sell "
    "copies of the Software, and to permit persons to whom the Software is "
    "furnished to do so, subject to the following conditions: "
    "The above copyright notice and this permission notice shall be included in all "
    "copies or substantial portions of the Software. "
    'THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR '
    "IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, "
    "FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE "
    "AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER "
    "LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, "
    "OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE "
    "SOFTWARE."
)
LICENSE_SPECS = {   # path -> (required markers, exact count of the MIT body)
    "LICENSE": (("MIT License", "Copyright (c) 2026 PrismaQuant Contributors"), 1),
}


def _private_ip(candidate: str) -> bool:
    try:
        return ipaddress.ip_address(candidate).is_private
    except ValueError:
        return False


def scan(rel: str, data: bytes, binary: bool = False) -> list:
    """Hygiene/license/secret findings for one file: [(rule, line)], never the matched text."""
    text = data.decode("utf-8", "replace")
    out = []
    for name, rx in CHECKS.items():
        if binary and name not in BINARY_CHECKS:
            continue
        for where, body in (("path", rel), ("text", text)):
            m = rx.search(body)
            if m:
                out.append((name, "path" if where == "path" else f"line {body.count(chr(10), 0, m.start()) + 1}"))
    if not binary:
        for m in IPV4.finditer(rel + "\n" + text):
            if _private_ip(m.group(0)):
                out.append(("private IPv4 address", f"offset {m.start()}"))
                break
    return out


def tracked_files(use_git: bool) -> list:
    if use_git:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
        return sorted(os.fsdecode(n) for n in out.split(b"\0") if n)
    skip = {".git", "build", "dist", "__pycache__"}
    files = []
    for dp, dns, fs in os.walk(ROOT):
        dns[:] = [d for d in dns if d not in skip and not d.endswith(".egg-info")]
        files += [str(PurePosixPath(Path(dp).relative_to(ROOT), f)) for f in fs]
    return sorted(files)


# ---------------------------------------------------------------- checks of the tree
@check("00_audit_self_test")
def _():
    assert all("\x08" not in rx.pattern for rx in CHECKS.values()), "non-raw word boundary in a pattern"
    positives = {
        "host path": "/" + "tmp" + "/x",
        "email address": "a" + "@" + "example.org",
        "restrictive license": "A" + "G" + "PL-3.0",
        "secret": "gh" + "p_" + "A" * 36,
        "entropy codec": "r" + "ANS",
        "third-party legacy reference": "exlla" + "mav3",
    }
    for name, text in positives.items():
        assert CHECKS[name].search(text), f"positive control missed: {name}"
    for legacy_sample in (
        "Turbo" + "derp",
        "Adel " + "Johar",
        "rocm_wmma_" + "gemm",
        "exlla" + "mav3_ext",
        "THIRD_PARTY_" + "NOTICES.md",
        "PROVENANCE" + ".txt",
        "csrc/" + "vendor/file.cu",
    ):
        assert CHECKS["third-party legacy reference"].search(legacy_sample), legacy_sample
    assert not CHECKS["entropy codec"].search("transfer transform trans ran answer branch")
    assert _private_ip("10" + ".1.2.3") and _private_ip("192" + ".168.0.1") and not _private_ip("8" + ".8.8.8")
    assert any(r == "private IPv4 address" for r, _ in scan("x.txt", ("ip 172" + ".16.0.9 end").encode()))
    negatives = ("actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1", "MIT License", "/usr/local/cuda",
                 "/opt/rocm", "release 13.0, V13.0.88", "8.0;8.6;8.9;9.0;10.0a;12.0a;12.1a", "rocm/dev-ubuntu-24.04:7.14.1-full",
                 "Copyright (c) 2026 PrismaQuant Contributors", "pqx_ring_dequant_kernel")
    hits = [(n, r) for n in negatives for r in scan("x.txt", n.encode())]
    assert not hits, hits
    return {"positive_controls": len(positives) + 10, "negative_controls": len(negatives)}


@check("01_manifest")
def _():
    assert M["version"] == VERSION and M["compat_header"] == "csrc/pqx_compat.cuh"
    assert M["files"] == CSRC, "manifest files map differs from csrc/"
    assert M["include_dirs"] == ["csrc"], M["include_dirs"]
    forbidden_keys = {"rocm_force_include", "rocm_include_dir", "upstream", "stats"}
    present_bad = sorted(forbidden_keys & set(M))
    assert not present_bad, f"legacy manifest keys present: {present_bad}"
    counts = {k: len(v) for k, v in M["sources"].items()}
    assert counts == {"urtq": 2, "urtq_encode": 2, "native_fp": 2, "ring": 3, "uva_gather": 2}, counts
    all_srcs = sorted(set(sum(M["sources"].values(), [])))
    missing = [s for s in all_srcs if s not in CSRC]
    assert not missing, missing
    assert M.get("source_digests") == {s: CSRC[s] for s in all_srcs}, "manifest source_digests mismatch"
    enc = [s for k, v in M["sources"].items() if k != "urtq_encode" for s in v if re.search(r"viterbi|quantize|encode", s, re.I)]
    assert not enc, enc
    return {"csrc_files": len(CSRC), "sources": counts}


INC = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


@check("02_include_closure")
def _():
    dirs = [ROOT / d for d in M["include_dirs"]]
    missing = []
    seen_all = set()
    for m in MODULES:
        todo, seen = [ROOT / s for s in M["sources"][m]], set()
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            for inc in INC.findall(f.read_text(errors="replace")):
                hit = next((c for c in [f.parent / inc] + [d / inc for d in dirs] if c.is_file()), None)
                if hit:
                    todo.append(hit.resolve())
                else:
                    missing.append(f"{m}: {f.relative_to(ROOT)} -> {inc}")
        seen_all |= seen
    assert not missing, sorted(set(missing))
    bad = [str(f.relative_to(ROOT)) for f in seen_all if ("ven" + "dor") in f.relative_to(ROOT).parts]
    assert not bad, bad
    return f"all quoted includes across {list(MODULES)} resolve strictly inside csrc/ ({len(seen_all)} files)"


def own_csrc() -> list:
    return sorted(CSRC)


ASM = re.compile(r"\basm\s*(volatile\s*)?\(|__builtin_amdgcn_")


@check("03_compat_header_sole_asm")
def _():
    hits = [rel for rel in own_csrc() if ASM.search(read(rel))]
    assert hits == ["csrc/pqx_compat.cuh"], hits
    c = read("csrc/pqx_compat.cuh")
    for need in ('#error "HIP build: define USE_ROCM"', "__AMDGCN_WAVEFRONT_SIZE != 32",
                 "PQX_FORCE_PORTABLE_BITOPS", "__builtin_amdgcn_alignbit(hi, lo, n)",
                 "PQX_COMPAT_HOST_TEST", "cvt.rn.f32.f64", "pqx_mma_m16n8k16_f32"):
        assert need in c, need
    for bad in ("exlla" + "mav3", "OPTB_", "ext_rates", "pqx_dp4a_uu", "pqx_ldcs", "pqx_mma_f32_r8", "dot8-insts"):
        assert bad not in c, f"legacy token in pqx_compat.cuh: {bad}"
    return "asm and AMD builtins only in csrc/pqx_compat.cuh; clean-room guards present"


def launch_ok(code: str) -> bool:
    pos = code.find("<<<")
    if pos == -1:
        return False
    while pos != -1:
        if not re.fullmatch(r"[A-Za-z_]\w*", code[:pos].strip()):
            return False
        pos = code.find("<<<", pos + 3)
    return True


@check("04_hipify_launch_syntax")
def _():
    assert launch_ok("    fn<<<grid, 32, 0, s>>>(p);") and launch_ok("pqx_ring_dequant_kernel<<<dim3(u), dim3(d)>>>(p);")
    for bad in ("kern<4><<<g, b>>>(p);", "(fn)<<<g, b>>>(p);", "table[k]<<<g, b>>>(p);", "ns::k<<<g, b>>>(p);",
                "    gemv_fn(ka, one_row)<<<g, b>>>(p);", "    recon_fn(k2_ / 2)<<<g, b>>>(p);"):
        assert not launch_ok(bad), bad
    sites, badl = 0, []
    for rel in own_csrc():
        for i, line in enumerate(read(rel).splitlines(), 1):
            code = line.split("//", 1)[0]
            if "<<<" in code:
                sites += code.count("<<<")
                if not launch_ok(code):
                    badl.append(f"{rel}:{i}")
    assert not badl, badl
    return {"launch_sites": sites}


# hipify rewrites std::max( and std::min( in a .cu or .cuh file to HIP's int-only global ones. Own sources use
# imax / imin or a comparison: no std or global max / min at all, only numeric_limits<T>::max() / min().
MINMAX = re.compile(r"::\s*(?:max|min)\b")
LIMITS = re.compile(r"numeric_limits\s*<[^<>]*>\s*::\s*(?:max|min)\b")


def minmax_hits(text: str) -> list:
    stripped = re.sub(r"//[^\n]*", "", text)
    cleaned = LIMITS.sub(lambda m: "\n" * m.group(0).count("\n"), stripped)
    return [cleaned.count("\n", 0, m.start()) + 1 for m in MINMAX.finditer(cleaned)]


@check("04b_hipify_minmax")
def _():
    for bad in ("hi = std::max(hi, r.hi);", "x = ::min(a, b);", "std :: max<size_t>(a, b)", "std::min({ a, b })",
                "::max (a, b)", "std::\nmax(a, b)"):
        assert minmax_hits(bad), bad
    for ok in ("std::numeric_limits<uintptr_t>::max() - lo", "numeric_limits<float>::min()", "imax(a, b)", "min(k_end, ks0 + 1)",
               "fmaxf(a, b)", "// std::max(a, b)", "s.max_k2", "std::maximum"):
        assert not minmax_hits(ok), ok
    files = [rel for rel in own_csrc() if rel.endswith((".cu", ".cuh"))]
    hits = [f"{rel}:{ln}" for rel in files for ln in minmax_hits(read(rel))]
    assert not hits, f"std or global max/min in a hipified own source (use imax / imin or a comparison): {hits}"
    return {"files": len(files), "controls": 14}


@check("05_bindings_and_plans")
def _():
    ub = read("csrc/urtq/urtq_bind.cpp")
    for need in ('"URTQ1_ABI_VERSION"', '"urtq1_target"', '"Urtq1LinearPlan"', '"Urtq1MoePlan"',
                 'd["module"] = "_urtq"', 'd["is_hip"]', 'd["has_mma"] = 1'):
        assert need in ub, f"urtq_bind.cpp missing: {need}"
    eb = read("csrc/urtq_encode/urtq_encode_bind.cpp")
    for need in ('"urtq_trellis_search"', '"urtq_trellis_search_workspace_bytes"', '"urtq_pack"',
                 '"urtq_codeword_table"', 'd["module"] = "_urtq_encode"', 'd["is_hip"]'):
        assert need in eb, f"urtq_encode_bind.cpp missing: {need}"
    nb = read("csrc/native_fp/native_fp_bind.cpp")
    for need in ('"NATIVE_FP_ABI_VERSION"', '"device_capabilities"', '"linear_workspace_bytes"',
                 '"dequant_into"', '"gemv_into"', '"dequant_blas_into"', '"hw_fp8_gemm_into"',
                 '"NativeFpMoeDevicePlan"', 'd["module"] = "_native_fp"', 'd["is_hip"]'):
        assert need in nb, f"native_fp_bind.cpp missing: {need}"

    rb, rc, rg = read("csrc/ring/ring_bind.cpp"), read("csrc/ring/ring_cpu.cpp"), read("csrc/ring/ring_gpu.cu")
    for need in ('d["module"] = "_ring"', 'd["is_hip"]', '"ngram_hash_cpu"', '"ngram_gather_cpu"',
                 '"ngram_gather_start_cpu"', '"ngram_gather_wait_cpu"', '"ngram_dequant"',
                 'py::arg("rotate") = false', "gil_scoped_release"):
        assert need in rb, f"ring_bind.cpp missing: {need}"
    for need in ("TORCH_CHECK_INDEX", "EINTR", "::pread(", "pqx_ring_hash_core",
                 "pqx_ring_gather_sync_core", "pqx_ring_gather_start_core", "pqx_ring_gather_wait_core"):
        assert need in rc, f"ring_cpu.cpp missing: {need}"
    for need in ("__launch_bounds__(256)", "pqx_ring_dequant_kernel", "pqx_bytesum_add", "0x83DCD12Du",
                 "0x1EEEu", "0xC931u", "CUDAGuard", "getCurrentCUDAStream", "cudaPeekAtLastError()"):
        assert need in rg, f"ring_gpu.cu missing: {need}"
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", ".item()"):
        assert bad not in rg, f"ring_gpu.cu forbidden call: {bad}"

    mh = read("csrc/pqx_bf16_math.cuh")
    assert mh.startswith("#pragma once\n")
    for need in ("pqx_bf16_auto_is_unit_scale", "pqx_moe_exp", "pqx_moe_silu", "pqx_moe_swiglu_one"):
        assert need in mh, f"pqx_bf16_math.cuh missing: {need}"
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", ".item()", "__fmaf", "fmaf(", "ATen", "torch/"):
        assert bad not in mh, f"pqx_bf16_math.cuh forbidden token: {bad}"

    rh = read("csrc/trellis_ring.cuh")
    assert "return pqx_fshr(lo, hi, n);" in rh and "return pqx_bytesum_add(a, c);" in rh, "trellis_ring.cuh compat forms"

    ug = read("csrc/urtq/urtq_guards.h")
    for need in ("struct PqxEpiSpan", "pqx_epi_span(", "pqx_epi_check_spans("):
        assert need in ug, f"urtq_guards.h missing: {need}"

    for rel in ("csrc/urtq/urtq_mma.cuh", "csrc/urtq/urtq_moe.cuh"):
        t = read(rel)
        assert "pqx_mma_m16n8k16_f32(" in t, f"{rel} missing pqx_mma_m16n8k16_f32"
        assert "ext_rates" not in t and "xr_mma16816" not in t, f"{rel} still references legacy MMA helper"
    return "urtq, urtq_encode, native_fp, ring, uva_gather bindings and shared math/ring/guard headers verified"


@check("05b_uva_gather")
def _():
    bind = read("csrc/uva_gather/uva_gather_bind.cpp")
    for need in ('"UvaRowTablePlan"', '"from_raw16"', '"from_fp8_e8m0"', '"from_fp8_rowscale"',
                 '"gather_into"', '"close"', '"uva_device_capabilities"', 'd["module"] = "_uva_gather"'):
        assert need in bind, need
    host = read("csrc/uva_gather/uva_gather_host.cu")
    kernels = read("csrc/uva_gather/uva_gather_kernels.cuh")
    hot = host[host.index("static void uva_disjoint"):] + kernels + bind
    hot += host[:host.index("bool uva_is_hip")] + read("csrc/uva_gather/uva_gather_guards.h")
    hot += read("csrc/uva_gather/uva_gather_plan.h")
    hot += host[host.index("static uint64_t uva_extent"):host.index("struct UvaPlane")]
    hot += host[host.index("void check() const"):host.index("struct UvaRowTablePlan::Owners")]
    for need in ("UvaRowTablePlan::gather_into", "getCurrentCUDAStream", "cudaPeekAtLastError()", "uva_index_in_bounds"):
        assert need in hot, need
    bad = re.findall(r"(?:cuda|hip)(?:Malloc|StreamSynchronize|DeviceSynchronize|PointerGetAttributes|HostGetDevicePointer)"
                     r"|\.item\b|at::(?:empty|zeros|ones)\b|\.cpu\(", hot)
    assert not bad, f"UVA hot path has forbidden operations: {bad}"
    names = re.findall(r"__launch_bounds__\(\d+\) (\w+)\((\w+) p\)", kernels)
    roster = sorted(f"_Z{len(f)}{f}{len(t)}{t}" for f, t in names)
    assert len(names) == 5 and roster == sorted(json.loads(read("tools/kernel_rosters.json"))["uva_gather"])
    return roster


FAKE_TORCH = r'''
import sys, types, importlib.util, json
pkg = sys.argv[1]; hip = sys.argv[2] == "1"
torch = types.ModuleType("torch"); torch.version = types.SimpleNamespace(hip="7.1" if hip else None); sys.modules["torch"] = torch
for m in ("_urtq", "_native_fp", "_ring", "_uva_gather"):
    mod = types.ModuleType("pqx_ext." + m); mod.info = (lambda m=m: {"module": m})
    setattr(mod, m.lstrip("_") + "_sym", m)
    if m == "_uva_gather":
        mod.UVA_GATHER_ABI_VERSION = 1
        mod.OOB_ZERO_MASK, mod.OOB_SENTINEL_MINUS1 = 0, 1
        mod.CODEC_RAW16, mod.CODEC_FP8_E8M0, mod.CODEC_FP8_ROWSCALE = 0, 1, 2
        mod.UvaRowTablePlan = type("UvaRowTablePlan", (), {})
        mod.uva_device_capabilities = lambda device: {"device_index": device}
    if m == "_native_fp":
        mod.NATIVE_FP_ABI_VERSION = 1
        for k, v in (("FMT_FP8_CHANNEL", 3), ("FMT_FP8_BLOCK", 4), ("FMT_BF16", 6), ("FMT_FP16", 7), ("ACT_SILU", 0), ("ACT_GELU", 1), ("ACT_RELU2", 2), ("ACT_SWIGLU_OAI", 3), ("BACKEND_AUTO", 0), ("BACKEND_GEMV", 1), ("BACKEND_DEQUANT_BLAS", 2), ("BACKEND_HW_FP8", 3)):
            setattr(mod, k, v)
    sys.modules["pqx_ext." + m] = mod
spec = importlib.util.spec_from_file_location("pqx_ext", pkg + "/pqx_ext/__init__.py", submodule_search_locations=[pkg + "/pqx_ext"])
p = importlib.util.module_from_spec(spec); sys.modules["pqx_ext"] = p; spec.loader.exec_module(p)
caps = dict(integrated=0, unified_addressing=1, can_map_host_memory=1)
p.validate_discrete_uva_topology(caps)
hip_caps = dict(is_hip=True, integrated=0, unified_addressing=0, can_map_host_memory=1)
p.validate_discrete_uva_topology(hip_caps)
assert p.uva_device_capabilities(3) == {"device_index": 3}
assert p.UvaRowTablePlan is p._uva_gather.UvaRowTablePlan
for bad in [dict(caps, integrated=1), dict(caps, is_uma=True), dict(caps, discrete_uva_eligible=False),
            dict(caps, unified_addressing="yes"), dict(caps, can_map_host_memory=0), dict(caps, is_hip="yes"),
            dict(hip_caps, integrated=1), dict(hip_caps, is_uma=True), dict(hip_caps, can_map_host_memory=0),
            dict(hip_caps, unified_addressing="yes"), dict(hip_caps, discrete_uva_eligible=False),
            *({k:v for k,v in caps.items() if k != key} for key in caps)]:
    try:
        p.validate_discrete_uva_topology(bad)
        raise AssertionError(bad)
    except ValueError:
        pass
out = {
    "info": p.info(),
    "v": p.__version__,
    "urtq_sym": p.urtq_sym,
    "ring_sym": p.ring_sym,
    "legacy": [k for k in ("_C", "_optionb", "_ext_rates", "recommend_moe_backend", "HAS_OPTIONB_MOE") if hasattr(p, k)],
}
print(json.dumps(out))
'''


@check("06_package_init_fake_torch")
def _():
    res = {}
    for hip in ("0", "1"):
        cp = subprocess.run([sys.executable, "-I", "-B", "-c", FAKE_TORCH, str(ROOT), hip], capture_output=True, text=True, timeout=60)
        assert cp.returncode == 0, cp.stderr
        res[hip] = json.loads(cp.stdout)
    for r in res.values():
        assert r["v"] == VERSION and r["urtq_sym"] == "_urtq" and r["ring_sym"] == "_ring" and not r["legacy"], r
        assert r["info"] == {
            "version": VERSION,
            "urtq": {"module": "_urtq"},
            "native_fp": {"module": "_native_fp"},
            "ring": {"module": "_ring"},
            "uva_gather": {"module": "_uva_gather"},
        }, r["info"]
    init = read("pqx_ext/__init__.py")
    for bad in ("exlla" + "mav3", "HAS_OPTIONB_MOE", "recommend_moe_backend", "_optionb", "_ext_rates"):
        assert bad not in init, bad
    return res


@check("07_ptxas_gate_unit")
def _():
    spec = importlib.util.spec_from_file_location("ptxas_gate", ROOT / "tools" / "ptxas_gate.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    res = g.self_test()
    assert res["ok"], res["bad"]
    return res


@check("07b_hip_gate_unit")
def _():
    spec = importlib.util.spec_from_file_location("hip_resource_gate", ROOT / "tools" / "hip_resource_gate.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    res = g.self_test()
    assert res["ok"], res["bad"]
    return res


@check("08_setup_py")
def _():
    src = read("setup.py")
    tree = ast.parse(src)
    names = {a.name for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
    names |= {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    for bad in ("exlla" + "mav3", "hip_stage_patches", "OPTB_L2_EVICT_FIRST", "rocm_force_include",
                "rocm_include_dir", "_optionb", "_ext_rates"):
        assert not any(bad in x for x in names) and bad not in src, f"legacy token in setup.py: {bad}"
    ns = {}
    funcs = [ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("selected_modules", "rocm_arches")]
    assert len(funcs) == 2
    exec(f"import re\nMODULES = {MODULES!r}\n" + "\n\n".join(funcs), ns)
    for v in ("unknown", "C", "optionb", "urtq,bogus", "", " , "):
        try:
            ns["selected_modules"](v)
            raise AssertionError(f"accepted PQX_EXT_MODULES={v!r}")
        except SystemExit:
            pass
    assert ns["selected_modules"]("ring,urtq") == ["urtq", "ring"]
    for v in ("gfx90a", "gfx942", "gfx1201;gfx906", "sm_121a", ""):
        try:
            ns["rocm_arches"](v)
            raise AssertionError(f"accepted PYTORCH_ROCM_ARCH={v!r}")
        except SystemExit:
            pass
    assert ns["rocm_arches"]("gfx1201,gfx1151") == "gfx1201;gfx1151"
    for need in ("-DUSE_ROCM=1", "--offload-compress", "-DPQX_FORCE_PORTABLE_BITOPS=1", "-Xptxas=--register-usage-level=10",
                 "v >= (12, 2)", 'build" / "hip_src', "-DPQX_NO_VENDOR", "PQX_EXT_MODULES subset is only allowed with build_ext",
                 '"sdist"', 'commands != ["build_ext"]', "-ffile-prefix-map=", "header_closure(srcs[m], base, inc_dirs)",
                 "def main(argv=None):", 'if __name__ == "__main__":', 'stage_hip_sources(base / "csrc")'):
        assert need in src, need
    assert "-Ofast" not in src and "-ffinite-math-only" not in src, "host fast-math breaks finite guards"
    py = read("pyproject.toml")
    assert f'version = "{VERSION}"' in py and 'license = "MIT"' in py and 'packages = ["pqx_ext"]' in py and '"setuptools>=77"' in py
    mi = read("MANIFEST.in")
    for need in ("graft csrc", "prune scripts", "prune runs", "prune build", "global-exclude *_hip.* *.hip hip_* __pycache__ *.py[co]"):
        assert need in mi, need
    assert "tools" not in mi and ".github" not in mi
    top_imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    assert not any(
        (isinstance(n, ast.Import) and any(a.name == "torch" or a.name.startswith("torch.") for a in n.names))
        or (isinstance(n, ast.ImportFrom) and (n.module == "torch" or (n.module or "").startswith("torch.")))
        for n in top_imports), "setup.py imports torch at module level"
    return "setup.py builds only the 5 clean-room modules; PQX_EXT_MODULES and PYTORCH_ROCM_ARCH refuse bad values"


@check("09_license_files")
def _():
    assert LICENSE_FILES == ("LICENSE",), LICENSE_FILES
    for rel, (markers, exact_mit) in LICENSE_SPECS.items():
        body = read(rel)
        missing = [m for m in markers if m not in body]
        n = " ".join(body.split()).count(MIT_BODY)
        assert not missing and n == exact_mit, (rel, missing, n)
    for gone in ("PROVENANCE" + ".txt", "THIRD_PARTY_" + "NOTICES.md", "csrc/" + "vendor"):
        assert not (ROOT / gone).exists(), f"deleted third-party path still exists: {gone}"
    return {"license_files": list(LICENSE_FILES)}


# ---------------------------------------------------------------- tracked files, git state, workflows
def check_tree(use_git: bool, strict_clean: bool):
    @check("10_tracked_files_opsec")
    def _():
        files = tracked_files(use_git)
        stray = [f for f in files if PRIVATE.search(f)]
        assert not stray, f"forbidden tracked files: {stray[:10]}"
        missing = sorted((set(CSRC) | set(PACKAGE_FILES) | set(LICENSE_FILES)) - set(files))
        assert not missing, f"missing from the tree: {missing[:10]}"
        hits = [f"{rel}: {rule} ({where})" for rel in files for rule, where in scan(rel, (ROOT / rel).read_bytes())]
        assert not hits, hits[:30]
        return {"source": "git ls-files" if use_git else "directory walk", "files_scanned": len(files)}

    if strict_clean:
        @check("11_git_strict_clean")
        def _():
            out = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, check=True,
                                 capture_output=True, text=True).stdout
            assert not out.strip(), out[:2000]
            return "no modified or untracked file"


USES = re.compile(r"^[\w.-]+/[\w./-]+@[0-9a-f]{40}$")


def check_workflows(files: list):
    @check("12_workflows")
    def _():
        wfs = [f for f in files if f.startswith(".github/workflows/") and f.endswith((".yml", ".yaml"))]
        assert wfs, "no workflow"
        release_perms = {
            "publish": {"id-token": "write"},
            "github-release": {"contents": "write"},
        }
        out = {}
        for rel in wfs:
            text = read(rel)
            is_release = rel.endswith("release.yml")
            if not is_release:
                assert "id-token" not in text and not re.search(r":\s*write\b", text), f"{rel}: write or id-token permission"
            pins = re.findall(r"^\s*-?\s*uses:\s*(\S+)", text, re.M)
            assert pins and all(USES.fullmatch(u) for u in pins), f"{rel}: unpinned action {[u for u in pins if not USES.fullmatch(u)]}"
            try:
                import yaml
            except ImportError:
                out[rel] = "SKIP: PyYAML absent, text checks only"
                print(f"SKIP {rel}: PyYAML absent, structural workflow checks not run")
                continue
            doc = yaml.safe_load(text)
            on = doc.get("on", doc.get(True))
            assert "pull_request_target" not in on, f"{rel}: pull_request_target"
            assert doc.get("permissions") == {}, f"{rel}: top-level permissions must be {{}}"
            for name, job in doc["jobs"].items():
                want_perm = release_perms.get(name, {"contents": "read"}) if is_release else {"contents": "read"}
                assert job.get("permissions") == want_perm, f"{rel}: job {name} permissions {job.get('permissions')} != {want_perm}"
                if is_release and name in release_perms:
                    assert job.get("if") == "github.repository == 'RobTand/pqx-ext'", f"{rel}: {name} missing repo guard"
                    if name == "publish":
                        assert job.get("environment"), f"{rel}: publish job missing environment"
                assert job.get("timeout-minutes"), f"{rel}: job {name} has no timeout-minutes"
                if "container" in job:
                    assert job.get("defaults", {}).get("run", {}).get("shell") == "bash", f"{rel}: container job {name} needs bash"
                for step in job["steps"]:
                    assert "${{" not in step.get("run", ""), f"{rel}: expression inside run: of {name}/{step.get('name')}"
                    if step.get("uses", "").startswith("actions/checkout@"):
                        assert step.get("with", {}).get("persist-credentials") is False, f"{rel}: checkout keeps credentials"
            if rel.endswith("wheels.yml"):
                assert set(on) == {"workflow_dispatch", "push"} and set(on["push"]) == {"tags"}, f"{rel}: triggers {on}"
            if is_release:
                assert on == {"push": {"tags": ["v*"]}}, f"{rel}: triggers {on}"
            out[rel] = {"actions": len(pins), "jobs": sorted(doc["jobs"])}
        return out


# ---------------------------------------------------------------- sdist and wheel
def _license_metadata(raw: bytes, where: str, expected_version: str = VERSION) -> dict:
    h = BytesParser(policy=policy.compat32).parsebytes(raw, headersonly=True)
    got = {k: [v.strip() for v in (h.get_all(k) or [])] for k in ("Name", "Version", "License-Expression", "License")}
    # pyproject's SPDX `license = "MIT"` needs setuptools >= 77, which writes License-Expression; legacy License is refused.
    assert got["Name"] in (["pqx_ext"], ["pqx-ext"]) and got["Version"] == [expected_version], (where, got)
    assert got["License-Expression"] == ["MIT"] and not got["License"], (
        f"{where}: License-Expression {got['License-Expression']} (License {got['License']})")
    return got


def _safe_archive_path(name: str, is_dir: bool) -> str:
    assert name and "\x00" not in name and "\\" not in name, f"unsafe archive member name: {name!r}"
    assert not name.startswith("/"), f"absolute archive member: {name!r}"
    norm = name[:-1] if is_dir and name.endswith("/") else name
    assert norm and not norm.endswith("/") and "//" not in norm, f"malformed archive path: {name!r}"
    parts = norm.split("/")
    assert all(p not in ("", ".", "..") for p in parts), f"unsafe path segment in archive: {name!r}"
    return norm


def _read_sdist_checked(path: str) -> dict:
    seen: set[str] = set()
    rel: dict[str, bytes] = {}
    with tarfile.open(path, "r:gz") as tf:
        for m in tf.getmembers():
            assert m.isfile() or m.isdir(), f"unsupported sdist member type: {m.name!r} (type={m.type!r})"
            norm = _safe_archive_path(m.name, m.isdir())
            assert norm not in seen, f"duplicate sdist member: {norm!r}"
            seen.add(norm)
            top, _, sub = norm.partition("/")
            assert top == DIST, f"unexpected sdist root dir: {top!r}"
            if m.isdir():
                if sub:
                    probe = sub + "/"
                    assert not PRIVATE.search(probe) and not probe.startswith(("tools/", ".github/")), (
                        f"stray sdist directory: {sub!r}")
                continue
            assert sub, f"top-level file without directory: {norm!r}"
            fh = tf.extractfile(m)
            assert fh is not None, f"unreadable sdist member: {norm!r}"
            rel[sub] = fh.read()
    return rel


def _read_wheel_checked(path: str, dist: str = DIST) -> dict:
    seen: set[str] = set()
    data: dict[str, bytes] = {}
    allowed_dirs = {"pqx_ext", f"{dist}.dist-info", f"{dist}.dist-info/licenses"}
    with zipfile.ZipFile(path) as z:
        for zi in z.infolist():
            if zi.orig_filename != zi.filename:
                raise ValueError(f"ZIP member name altered by parser: {zi.orig_filename!r}")
            assert not (zi.flag_bits & 0x1), f"encrypted wheel member: {zi.filename!r}"
            is_dir = zi.is_dir()
            norm = _safe_archive_path(zi.filename, is_dir)
            assert norm not in seen, f"duplicate wheel member: {norm!r}"
            seen.add(norm)
            mode = (zi.external_attr >> 16) & 0xFFFF
            ifmt = stat.S_IFMT(mode)
            if ifmt != 0:
                if is_dir:
                    assert stat.S_ISDIR(mode), f"non-directory mode on wheel dir: {norm!r}"
                else:
                    assert stat.S_ISREG(mode), f"unsupported wheel member mode {oct(mode)}: {norm!r}"
            if is_dir:
                probe = norm + "/"
                assert (norm in allowed_dirs or norm.startswith(f"{dist}.dist-info/licenses/")) and not PRIVATE.search(probe), (
                    f"stray wheel directory: {norm!r}")
                continue
            data[norm] = z.read(zi)
    return data


@check("00b_archive_self_test")
def _():
    import io
    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        def write_tar(name, items):
            p = tp / name
            with tarfile.open(p, "w:gz") as tf:
                for mname, kind, payload in items:
                    ti = tarfile.TarInfo(mname)
                    if kind == "dir":
                        ti.type = tarfile.DIRTYPE
                        tf.addfile(ti)
                    elif kind == "sym":
                        ti.type = tarfile.SYMTYPE; ti.linkname = payload
                        tf.addfile(ti)
                    else:
                        ti.size = len(payload)
                        tf.addfile(ti, io.BytesIO(payload))
            return str(p)
        for bad_tar in (
            write_tar("dup.tar.gz", [(f"{DIST}/a", "file", b"1"), (f"{DIST}/a", "file", b"2")]),
            write_tar("trav.tar.gz", [(f"{DIST}/../a", "file", b"1")]),
            write_tar("sym.tar.gz", [(f"{DIST}/a", "sym", "b")]),
            write_tar("straydir.tar.gz", [(f"{DIST}/scripts", "dir", b"")]),
        ):
            try:
                _read_sdist_checked(bad_tar)
                raise AssertionError(f"accepted bad sdist {bad_tar}")
            except AssertionError as e:
                if "accepted bad sdist" in str(e):
                    raise
        def write_zip(name, items):
            import warnings
            p = tp / name
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                with zipfile.ZipFile(p, "w") as z:
                    for mname, mode, payload in items:
                        zi = zipfile.ZipInfo(mname)
                        zi.external_attr = mode << 16
                        z.writestr(zi, payload)
            return str(p)
        nul_zip = Path(write_zip("nul.whl", [("pqx_ext/aX.py", stat.S_IFREG | 0o644, b"1")]))
        raw_zip = nul_zip.read_bytes()
        assert raw_zip.count(b"pqx_ext/aX.py") == 2, "expected local and central ZIP headers"
        nul_zip.write_bytes(raw_zip.replace(b"pqx_ext/aX.py", b"pqx_ext/a\x00.py"))
        for bad_zip in (
            write_zip("dup.whl", [("pqx_ext/a.py", stat.S_IFREG | 0o644, b"1"), ("pqx_ext/a.py", stat.S_IFREG | 0o644, b"2")]),
            write_zip("sym.whl", [("pqx_ext/a.py", stat.S_IFLNK | 0o777, b"b.py")]),
            write_zip("trav.whl", [("../a.py", stat.S_IFREG | 0o644, b"1")]),
            write_zip("abs.whl", [("/pqx_ext/a.py", stat.S_IFREG | 0o644, b"1")]),
            write_zip("straydir.whl", [("scripts/", stat.S_IFDIR | 0o755, b"")]),
            str(nul_zip),
        ):
            try:
                _read_wheel_checked(bad_zip)
                raise AssertionError(f"accepted bad wheel {bad_zip}")
            except (AssertionError, ValueError) as e:
                if "accepted bad wheel" in str(e):
                    raise
    return {"archive_controls": 10}


def check_sdist(path: str):
    @check("14_sdist")
    def _():
        rel = _read_sdist_checked(path)
        want = set(CSRC) | set(PACKAGE_FILES) | set(LICENSE_FILES)
        missing, extra = sorted(want - set(rel)), sorted(set(rel) - want - SDIST_GENERATED)
        assert not missing and not extra, f"missing={missing[:10]} stray={extra[:10]}"
        stray = [n for n in rel if PRIVATE.search(n) or n.startswith(("tools/", ".github/"))]
        assert not stray, stray
        differ = [n for n in want if rel[n] != (ROOT / n).read_bytes()]
        assert not differ, f"sdist members differ from the tree: {differ[:10]}"
        hits = [f"{n}: {r} ({w})" for n, data in sorted(rel.items()) for r, w in scan(n, data)]
        assert not hits, hits[:20]
        meta = _license_metadata(rel["PKG-INFO"], "PKG-INFO")
        return {"members": len(rel), "csrc": sum(n.startswith("csrc/") for n in rel), "metadata": meta}


def check_wheel(path: str, gated_so: str | None, local_version: str | None = None):
    @check("15_wheel")
    def _():
        expected_ver = f"{VERSION}+{local_version}" if local_version else VERSION
        dist = f"pqx_ext-{expected_ver}"
        data = _read_wheel_checked(path, dist=dist)
        info = f"{dist}.dist-info"
        so = {m: [n for n in data if re.fullmatch(rf"pqx_ext/_{m}\.[^/]*\.so", n)] for m in MODULES}
        assert all(len(v) == 1 for v in so.values()), so
        want = {*PY_FILES, *(v[0] for v in so.values())} | {f"{info}/{n}" for n in ("METADATA", "WHEEL", "RECORD", "top_level.txt")}
        want |= {f"{info}/licenses/{n}" for n in LICENSE_FILES}
        missing, extra = sorted(want - set(data)), sorted(set(data) - want)
        assert not missing and not extra, f"missing={missing} stray={extra}"
        for py in PY_FILES:
            assert data[py] == (ROOT / py).read_bytes(), f"{py} differs from the tree"
        differ = [n for n in LICENSE_FILES if data[f"{info}/licenses/{n}"] != (ROOT / n).read_bytes()]
        assert not differ, f"license files differ: {differ}"
        meta = _license_metadata(data[f"{info}/METADATA"], "METADATA", expected_version=expected_ver)
        hits = [f"{n}: {r} ({w})" for n, b in sorted(data.items()) for r, w in scan(n, b, binary=n.endswith(".so"))]
        assert not hits, hits[:20]
        out = {"members": len(data), "so": {k: v[0] for k, v in so.items()}, "metadata": meta}
        if gated_so:
            lines = [ln.split(None, 1) for ln in Path(gated_so).read_text().splitlines() if ln.strip()]
            gated = {PurePosixPath(p.strip().lstrip("*")).name: h for h, p in lines}
            mods = sorted(m for m in so if any(re.fullmatch(rf"_{m}\.[^/]*\.so", n) for n in gated))
            assert len(gated) == len(lines) == len(mods), f"gated .so lines {sorted(gated)} name no module once each"
            assert mods == sorted(MODULES), mods
            for name, h in gated.items():
                member = f"pqx_ext/{name}"
                assert member in data and sha(data[member]) == h, f"gated .so {name} differs from the wheel"
            out["gated_so"] = sorted(gated)
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check-git", action="store_true")
    ap.add_argument("--strict-clean", action="store_true")
    ap.add_argument("--check-workflows", action="store_true")
    ap.add_argument("--sdist")
    ap.add_argument("--wheel")
    ap.add_argument("--gated-so")
    ap.add_argument("--local-version")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.strict_clean and not a.check_git:
        ap.error("--strict-clean needs --check-git")
    if a.gated_so and not a.wheel:
        ap.error("--gated-so needs --wheel")
    if a.local_version and not a.wheel:
        ap.error("--local-version needs --wheel")
    check_tree(a.check_git, a.strict_clean)
    if a.check_workflows:
        check_workflows(tracked_files(a.check_git))
    if a.sdist:
        check_sdist(a.sdist)
    if a.wheel:
        check_wheel(a.wheel, a.gated_so, local_version=a.local_version)
    ok = all(r["ok"] for r in results.values())
    for k, r in results.items():
        print(("PASS " if r["ok"] else "FAIL ") + k + ("" if r["ok"] else ": " + str(r["detail"])[:1500]))
    if a.out:
        Path(a.out).write_text(json.dumps(dict(results, all_ok=ok), indent=1, default=str))
    print("AUDIT_PASS" if ok else "AUDIT_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
