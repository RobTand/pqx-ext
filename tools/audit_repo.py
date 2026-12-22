#!/usr/bin/env python3
"""Audit of the pqx_ext source tree, its sdist and its wheels (not part of the package).
Standard library only; PyYAML is optional (--check-workflows prints SKIP for the YAML checks without it).
Run from anywhere with `python -I -B tools/audit_repo.py [options]`:
  --check-git [--strict-clean]  audit the files `git ls-files` lists (strict: no untracked file either)
  --check-workflows             pinned actions, minimal permissions, no expression inside a run: script
  --check-k-guard               compile and run the reconstruct_slice K guard of csrc/bindings.cpp (needs g++)
  --sdist PATH                  audit the sdist members against the tree
  --wheel PATH [--gated-so F]   audit one wheel (F: sha256sum lines of the gated .so files: _utq and _utq_encode
                                always, _optionb and _ext_rates with both or neither)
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
VERSION = "0.3.0"
DIST = f"pqx_ext-{VERSION}"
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
PACKAGE_FILES = ("pqx_ext/__init__.py", "pqx_ext/encode.py", "pqx_ext/native_fp.py", "setup.py", "pyproject.toml", "manifest.json", "MANIFEST.in", "README.md")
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
}
BINARY_CHECKS = ("host path", "secret")   # a .so contains unrelated e-mail-shaped symbol/metadata strings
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
LICENSE_SPECS = {   # path -> (required markers, minimum count of the MIT body)
    "LICENSE": (("MIT License", "Copyright (c) 2025 Turboderp", "Copyright (c) 2026 pqx_ext contributors"), 1),
    "THIRD_PARTY_NOTICES.md": (("Copyright (c) 2025 Turboderp", "Copyright (c) 2024 Adel Johar"), 2),
    "csrc/vendor/LICENSE": (("MIT License",), 1),
    "csrc/vendor/exllamav3_ext/rocm/vendor/rocm_wmma_gemm/LICENSE": (("MIT License",), 1),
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
        "host path": "/" + "tmp" + "/x", "email address": "a" + "@" + "example.org",
        "restrictive license": "A" + "G" + "PL-3.0", "secret": "gh" + "p_" + "A" * 36,
        "entropy codec": "r" + "ANS",
    }
    for name, text in positives.items():
        assert CHECKS[name].search(text), f"positive control missed: {name}"
    assert not CHECKS["entropy codec"].search("transfer transform trans ran answer branch")
    assert _private_ip("10" + ".1.2.3") and _private_ip("192" + ".168.0.1") and not _private_ip("8" + ".8.8.8")
    assert any(r == "private IPv4 address" for r, _ in scan("x.txt", ("ip 172" + ".16.0.9 end").encode()))
    negatives = ("actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1 # v7.0.1", "MIT License", "/usr/local/cuda",
                 "/opt/rocm", "release 13.0, V13.0.88", "8.0;8.6;8.9;9.0;10.0a;12.0a;12.1a", "rocm/dev-ubuntu-24.04:7.1.1")
    hits = [(n, r) for n in negatives for r in scan("x.txt", n.encode())]
    assert not hits, hits
    return {"positive_controls": len(positives) + 3, "negative_controls": len(negatives)}


@check("01_manifest")
def _():
    assert M["version"] == VERSION and M["compat_header"] == "csrc/pqx_compat.cuh"
    assert M["files"] == CSRC, "manifest files map differs from csrc/"
    counts = {k: len(v) for k, v in M["sources"].items()}
    assert counts == {"cuda": 128, "rocm": 107, "optionb": 6, "ext_rates": 2, "utq": 2, "utq_encode": 2, "native_fp": 2}, counts
    both = [s for s in ("csrc/pqx_bf16_fused.cu", "csrc/pqx_gemv_bf16_epilogue.cu", "csrc/pqx_moe_bf16_swiglu.cu")
            if s not in M["sources"]["cuda"] or s not in M["sources"]["rocm"]]
    assert not both, f"not in the CUDA and the ROCm _C sources: {both}"
    missing = [s for s in sum(M["sources"].values(), []) if s not in CSRC]
    assert not missing, missing
    enc = [s for k, v in M["sources"].items() if k != "utq_encode" for s in v if re.search(r"viterbi|quantize|encode", s, re.I)]
    assert not enc, enc
    return {"csrc_files": len(CSRC), "sources": counts}


INC = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.M)


@check("02_include_closure")
def _():
    dirs = [ROOT / d for d in M["include_dirs"]]
    missing = []
    for rocm in (False, True):
        extra = [ROOT / M["rocm_include_dir"]] if rocm else []
        todo = [ROOT / s for s in sum((M["sources"][k] for k in (("rocm" if rocm else "cuda"), "optionb", "ext_rates")), [])]
        todo += [ROOT / M["rocm_force_include"]] if rocm else []
        seen = set()
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            for inc in INC.findall(f.read_text(errors="replace")):
                hit = next((c for c in [f.parent / inc] + [d / inc for d in dirs + extra] if c.is_file()), None)
                if hit:
                    todo.append(hit.resolve())
                elif "hip" not in inc and "rocm" not in inc.lower():
                    missing.append(f"{f.relative_to(ROOT)} -> {inc}")
    missing = sorted({m for m in missing if "/vendor/" not in m.split(" -> ")[0]})   # upstream's own platform guards
    assert not missing, missing
    for m in ("utq", "utq_encode", "native_fp"):   # the UTQ and native_fp modules: no file of csrc/vendor/ (pqx_compat.cuh skips ptx.cuh under PQX_NO_VENDOR)
        todo, seen = [ROOT / s for s in M["sources"][m]], set()
        while todo:
            f = todo.pop()
            if f in seen:
                continue
            seen.add(f)
            for inc in INC.findall(f.read_text(errors="replace")):
                hit = next((c for c in (f.parent / inc, ROOT / "csrc" / inc) if c.is_file()), None)
                if hit:
                    todo.append(hit.resolve())
                else:
                    assert (f.name, inc) == ("pqx_compat.cuh", "exllamav3_ext/ptx.cuh"), f"{m}: {f.name} -> {inc} unresolved"
        bad = [str(f.relative_to(ROOT)) for f in seen if "vendor" in f.relative_to(ROOT).parts]
        assert not bad, f"{m} includes vendored files: {bad}"
    return "no missing local include from bindings.cpp, csrc/optionb, csrc/ext_rates; csrc/utq includes no vendored file"


def own_csrc() -> list:
    return [rel for rel in CSRC if "/vendor/" not in rel]


ASM = re.compile(r"\basm\s*(volatile\s*)?\(|__builtin_amdgcn_")


@check("03_compat_header_sole_asm")
def _():
    hits = [rel for rel in own_csrc() if ASM.search(read(rel))]
    assert hits == ["csrc/pqx_compat.cuh"], hits
    c = read("csrc/pqx_compat.cuh")
    for need in ("#error \"HIP build: define USE_ROCM also.", "__AMDGCN_WAVEFRONT_SIZE != 32", "dot7-insts",
                 "PQX_FORCE_PORTABLE_BITOPS", "__builtin_amdgcn_alignbit(hi, lo, n)", "PQX_COMPAT_HOST_TEST", "cvt.rn.f32.f64"):
        assert need in c, need
    assert "dot8-insts" not in c
    for f in ("csrc/optionb/optionb_moe_host.cu", "csrc/ext_rates/ext_rates_host.cu"):
        assert re.search(r"#if (PQX|XR)_HIP\s*\n[^#]*warp_?[sS]ize == 32", read(f)), f"warpSize check: {f}"
    return "asm and AMD builtins only in csrc/pqx_compat.cuh; guards present"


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
    assert launch_ok("    fn<<<grid, 32, 0, s>>>(p);") and launch_ok("xr_rot_kernel<<<dim3(p.m), 1>>>(p);")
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


# hipify rewrites std::max( and std::min( in a .cu or .cuh file to HIP's int-only global ones (issue #6). Own sources use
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
    files = [rel for rel in own_csrc() if rel.endswith((".cu", ".cuh"))]   # the files whose std max / min hipify rewrites
    hits = [f"{rel}:{ln}" for rel in files for ln in minmax_hits(read(rel))]
    assert not hits, f"std or global max/min in a hipified own source (use imax / imin or a comparison): {hits}"
    return {"files": len(files), "controls": 14}


@check("05_bindings_and_plans")
def _():
    bc = read("csrc/bindings.cpp")
    assert 'm.def("reconstruct_slice", &pqx_reconstruct_slice, "reconstruct_slice");' in bc
    for guard in ("at::kShort", "at::kHalf", "is_contiguous()", "unpacked.dim() == 2 && packed.dim() == 3",
                  "unpacked.is_cuda() && packed.is_cuda()", "unpacked.device() == packed.device()", "is_neg()", "is_conj()",
                  "storage_offset()", "storage().nbytes()", "!(mcg && mul1)", "must not overlap", "std::isfinite(K_)"):
        assert guard in bc, f"bindings.cpp missing guard: {guard}"
    ob = read("csrc/optionb/optionb_moe_bind.cpp")
    assert 'm.attr("MixedRateMoEPlan") = m.attr("OptionBMoePlan")' in ob and '"is_valid_k2"' in ob
    for meth in ("run", "resolved_mode", "poison_scratch", "reset_counters", "info"):
        assert f'.def("{meth}",' in ob, f"OptionBMoePlan.{meth}"
    xr = read("csrc/ext_rates/ext_rates_bind.cpp")
    assert '"ExtRatesPlan"' in xr and '"is_serving_k2"' in xr
    for meth in ("gemv", "mma", "reconstruct", "poison_scratch", "info"):
        assert f'.def("{meth}",' in xr, f"ExtRatesPlan.{meth}"
    for f, mod, mma in (("csrc/bindings.cpp", "_C", 'd["has_mma"] = 1'), ("csrc/optionb/optionb_moe_bind.cpp", "_optionb", 'd["has_mma"] = 1'),
                        ("csrc/ext_rates/ext_rates_bind.cpp", "_ext_rates", 'd["has_mma"] = hip ? 0 : 1')):
        t = read(f)
        assert f'm.def("info"' in t and f'd["module"] = "{mod}"' in t and mma in t and 'd["stage_bufs"]' in t and 'd["is_hip"]' in t, f
    assert "HAS_INT8_PREFILL" in bc
    assert bc.count("<= kIntMax + 1,") == 2, "reconstruct_slice index counts: a count of 2^31 fits (issue #1)"
    assert "TORCH_CHECK(std::isfinite(v)," in bc and "Fn(std::forward<A>(a)...);" in bc, "finite_args<> wrapper"
    for fn in ("exl3_moe", "exl3_moe_coop", "had_r_128", "had_r_128_batch", "had_r_128_quant_int8",   # issue #7
               "act_mul_had_r_128_quant_int8", "had_r_128_dequant_int32", "igemm_had_dequant"):
        assert f'm.def("{fn}", &finite_args<&{fn}>::call, "{fn}");' in bc, f"_C.{fn} not bound through finite_args<>"
    spec = importlib.util.spec_from_file_location("test_csrc_guards", ROOT / "tools" / "test_csrc_guards.py")
    g = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(g)
    assert not g.rocm_scope_control_failures(), g.rocm_scope_control_failures()
    assert not g.rocm_only_findings(bc), g.rocm_only_findings(bc)   # issue #8: rdna_moe is not built on CUDA
    for fn in ("rdna_moe", "rdna_moe_fits", "rdna_moe_prewarm"):
        assert f'm.def("{fn}", &pqx_{fn}, "{fn}"' in bc, f"_C.{fn} not bound to its checked wrapper"
    assert re.search(r"warp_?[sS]ize == 32", bc) and "// ---- rdna_moe guards" in bc, "rdna_moe: warpSize check and guards"
    assert not g.both_scope_control_failures(), g.both_scope_control_failures()
    assert not g.both_platform_findings(bc), g.both_platform_findings(bc)   # the fused BF16 helpers: CUDA and ROCm
    fh, fc = read("csrc/pqx_bf16_fused.cuh"), read("csrc/pqx_bf16_fused.cu")
    for guard in ('mode == "auto" || mode == "clamp" || mode == "off"', "K > 0 && K % 128 == 0", "!has_out_scale",
                  "!(y_half && has_scale)", "col_offset <= out_cols - n", "bias_len == n", "n_pad[i]", "sum == out_cols",
                  "!(mcg && mul1)", "M <= int_max / K && M <= int_max / max_n_pad", "c_bytes >= need", "exceeds its storage",
                  "address range wraps", "overlaps the input", "// ---- bf16 fused guards", "// ---- end of bf16 fused guards",
                  "shapes[i][0] <= int_max / shapes[i][2] / shapes[i][1]", "K <= int_max / kPqxBf16GemmTileRowsMax",
                  "dev >= 0 && dev < kPqxBf16MaxGemmDevices", "TORCH_CHECK(has_suh,", "TORCH_CHECK(has_svh,",
                  "ops.wait(stream, s.tail)", "TORCH_CHECK(!capturing,"):
        assert guard in fh, f"pqx_bf16_fused.cuh missing guard: {guard}"
    for guard in ("is_contiguous() && !t.is_neg() && !t.is_conj() && t.has_storage()", "CUDAGuard device_guard(dev)",
                  "getCurrentCUDAStream(dev.index()).stream()", "cudaPeekAtLastError()", "pqx_bf16_check_disjoint(written",
                  "pqx_bf16_check_gemm_device(dev.index(), who);", "kPqxBf16MaxGemmDevices == MAX_DEVICES",
                  "pqx_bf16_check_rotations(i, suhs[i].has_value(), svhs[i].has_value(), who);",
                  "pqx_bf16_ordered(orders[dev.index()], stream, ops, dev.index(), who, launch);"):
        assert guard in fc, f"pqx_bf16_fused.cu missing: {guard}"
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", ".item()", "__fmaf", "fmaf("):
        assert bad not in fc and bad not in fh, f"pqx_bf16_fused: {bad}"
    mh = read("csrc/pqx_bf16_math.cuh")   # the shared scalar math: torch-free, never fused into an add
    assert mh.startswith("#pragma once\n") and '#include "pqx_bf16_math.cuh"' in fh and "pqx_bf16_auto_is_unit_scale" in mh
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", ".item()", "__fmaf", "fmaf(", "ATen", "torch/"):
        assert bad not in mh, f"pqx_bf16_math.cuh: {bad}"
    eh, ec = read("csrc/pqx_gemv_bf16_epilogue.cuh"), read("csrc/pqx_gemv_bf16_epilogue.cu")
    for guard in ("// ---- bf16 epilogue guards", "// ---- end of bf16 epilogue guards", "kPqxEpiMagicU = 0x4B000000u",
                  "kPqxEpiMagicF = 8389118.0f", '#include "pqx_bf16_math.cuh"', "pqx_epi_choose_ksplit(", "pqx_epi_workspace_bytes(",
                  "ksplit must be in [1, 16] and at most K / 16", "a written buffer overlaps an input", '#include "trellis_ring.cuh"'):
        assert guard in eh, f"pqx_gemv_bf16_epilogue.cuh missing: {guard}"
    rh = read("csrc/trellis_ring.cuh")
    assert "return pqx_fshr(lo, hi, n);" in rh and "return pqx_bytesum_add(a, c);" in rh, "trellis_ring.cuh: compat forms"
    assert ec.count("pqx_epi_finish<ROWS>(d, L, g - L.group_begin, row0, s_y);") == 2, "one epilogue for the direct and reduce kernels"
    assert ec.count("cudaPeekAtLastError()") == 3 and "row0 + q < d.M" in ec, "launch checks and the split-K row mask"
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", ".item()", "atomicAdd", "cudaGetLastError"):
        assert bad not in eh and bad not in ec, f"pqx_gemv_bf16_epilogue: {bad}"
    for guard in ('#include "pqx_gemv_bf16_epilogue.cuh"', "cudaStreamIsCapturing(stream, &st)", "cudaDevAttrWarpSize",
                  "pqx_epi_choose_ksplit(d.total_groups,", "epi_check_waves(dev.index(), who);",
                  "needs a preallocated out_scale"):
        assert guard in fc, f"pqx_bf16_fused.cu missing (stacked entrypoints): {guard}"
    assert fc.count("cudaStreamIsCapturing(stream, &st)") >= 2, (
        "pqx_bf16_fused.cu: both pqx_bf16_rescale_had128 and pqx_stacked_gemv_bf16 must refuse implicit allocation under graph capture")
    mh, mc = read("csrc/pqx_moe_bf16_swiglu.cuh"), read("csrc/pqx_moe_bf16_swiglu.cu")
    for guard in ("// ---- moe swiglu guards", "// ---- end of moe swiglu guards", '#include "pqx_bf16_math.cuh"',
                  "limit must be finite and >= 0", "up pointer does not match packed layout", "out overlaps another operand",
                  "pqx_moe_capture_check(", "eo_rows must be at least bsz * topk without slot_map"):
        assert guard in mh, f"pqx_moe_bf16_swiglu.cuh missing: {guard}"
    for guard in ("cudaStreamIsCapturing(stream, &st)", "pqx_moe_capture_check(false, st != cudaStreamCaptureStatusNone, refusal)",
                  "cudaDevAttrWarpSize", "CUDAGuard device_guard(dev)", "getCurrentCUDAStream(dev.index()).stream()",
                  "!t.is_neg() && !t.is_conj() && t.has_storage() && t.storage_offset() >= 0", "exceeds its storage"):
        assert guard in mc, f"pqx_moe_bf16_swiglu.cu missing: {guard}"
    assert mc.count("cudaPeekAtLastError()") == 1 and mc.count("return pqx_moe_launched();") == 3, "one launch check per launch"
    assert mc.count("moe_check_waves(dev, who);") == 3, "pqx_moe_bf16_swiglu.cu: warpSize check before each launch"
    for bad in ("cudaStreamSynchronize", "cudaDeviceSynchronize", "cudaMalloc", ".item()", "atomicAdd", "atomicCAS", "cudaGetLastError", "fmaf("):
        assert bad not in mh and bad not in mc, f"pqx_moe_bf16_swiglu: {bad}"
    assert "pqx_rdna_moe_run_prewarm" in bc and "cudaStreamSynchronize" in bc, "rdna_moe: checked prewarm publication"
    hc = read("csrc/optionb/optionb_moe_host.cu")
    assert "#include <cmath>" in hc and hc.index("std::isfinite(act_limit2)") < hc.index("act_limit_ = (float) act_limit;"), (
        "OptionBMoePlan: act_limit and act_limit2 finite checks before the fp32 cast")
    assert "act_limit_ >= f32_min && act_limit2_ >= f32_min" in hc, "OptionBMoePlan: swiglu_softcap limits checked in fp32 (#12)"
    xh = read("csrc/ext_rates/ext_rates_host.cu")
    assert "max_rows >= 0 && max_rows <= XR_MAX_ROWS" in xh and "std::map<Key, std::weak_ptr<Slot>>" in xh and (
        "std::map<Key, std::shared_ptr<Slot>> held_" in xh and "is_per_thread_stream(" in xh and
        "hipStreamPerThread" in xh and "cudaStreamPerThread" in xh and "cudaMemsetAsync(" in xh and
        "xh_" not in read("csrc/ext_rates/ext_rates_plan.h")), "ExtRatesPlan: reconstruct-only plans and a guarded weak-reference scratch pool (#9)"
    ps = xh[xh.index("ExtRatesPlan::poison_scratch()"):xh.index("ExtRatesPlan::info()")]
    assert "check_prepared();" in ps and "CUDAGuard guard(device_);" in ps and "fill_(" not in ps, "ExtRatesPlan::poison_scratch guards (#9)"
    return ("reconstruct_slice guards, ROCm-only rdna_moe, both-platform fused BF16 helpers, their stacked kernels and "
            "guards, OptionBMoePlan/MixedRateMoEPlan/ExtRatesPlan methods and info() present")


FAKE_TORCH = r'''
import sys, types, importlib.util, json
pkg = sys.argv[1]; hip = sys.argv[2] == "1"
torch = types.ModuleType("torch"); torch.version = types.SimpleNamespace(hip="7.1" if hip else None); sys.modules["torch"] = torch
for m in ("_C", "_optionb", "_ext_rates", "_utq", "_native_fp"):
    mod = types.ModuleType("pqx_ext." + m); mod.info = (lambda m=m: {"module": m}); mod.sym = m
    if m == "_native_fp":
        mod.NATIVE_FP_ABI_VERSION = 1
        for k, v in (("FMT_FP8_CHANNEL", 3), ("FMT_FP8_BLOCK", 4), ("FMT_BF16", 6), ("FMT_FP16", 7), ("ACT_SILU", 0), ("ACT_GELU", 1), ("ACT_RELU2", 2), ("ACT_SWIGLU_OAI", 3), ("BACKEND_AUTO", 0), ("BACKEND_GEMV", 1), ("BACKEND_DEQUANT_BLAS", 2), ("BACKEND_HW_FP8", 3)):
            setattr(mod, k, v)
    sys.modules["pqx_ext." + m] = mod
spec = importlib.util.spec_from_file_location("pqx_ext", pkg + "/pqx_ext/__init__.py", submodule_search_locations=[pkg + "/pqx_ext"])
p = importlib.util.module_from_spec(spec); sys.modules["pqx_ext"] = p; spec.loader.exec_module(p)
out = {"f": p.recommend_moe_backend(False), "t": p.recommend_moe_backend(True), "info": p.info(), "v": p.__version__,
       "has_flag": hasattr(p, "HAS_OPTIONB_MOE"), "sym": p.sym}
for bad in (1, 0, None, "x"):
    try: p.recommend_moe_backend(bad); out["typeerror"] = False; break
    except TypeError: out["typeerror"] = True
print(json.dumps(out))
'''


@check("06_package_init_fake_torch")
def _():
    res = {}
    for hip in ("0", "1"):
        cp = subprocess.run([sys.executable, "-I", "-B", "-c", FAKE_TORCH, str(ROOT), hip], capture_output=True, text=True, timeout=60)
        assert cp.returncode == 0, cp.stderr
        res[hip] = json.loads(cp.stdout)
    assert (res["0"]["f"], res["0"]["t"]) == ("stock_coop", "optionb"), res["0"]
    assert (res["1"]["f"], res["1"]["t"]) == ("rdna_moe", "optionb"), res["1"]
    for r in res.values():
        assert r["typeerror"] and r["v"] == VERSION and not r["has_flag"] and r["sym"] == "_utq", r
        assert r["info"] == {"version": VERSION, "C": {"module": "_C"}, "optionb": {"module": "_optionb"},
                             "ext_rates": {"module": "_ext_rates"}, "utq": {"module": "_utq"},
                             "native_fp": {"module": "_native_fp"}}, r["info"]
    init = read("pqx_ext/__init__.py")
    assert "exllamav3" not in init and "HAS_OPTIONB_MOE" not in init
    return res


@check("07_ptxas_gate_unit")
def _():
    spec = importlib.util.spec_from_file_location("ptxas_gate", ROOT / "tools" / "ptxas_gate.py")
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
    assert not any("exllamav3" in x for x in names) and "exllamav3" not in src
    ns = {}
    funcs = [ast.get_source_segment(src, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("selected_modules", "rocm_arches")]
    assert len(funcs) == 2
    exec("import re\nMODULES = (\"C\", \"optionb\", \"ext_rates\", \"utq\", \"utq_encode\", \"native_fp\")\n" + "\n\n".join(funcs), ns)
    for v in ("unknown", "C,bogus", "", " , "):
        try:
            ns["selected_modules"](v)
            raise AssertionError(f"accepted PQX_EXT_MODULES={v!r}")
        except SystemExit:
            pass
    assert ns["selected_modules"]("ext_rates,C") == ["C", "ext_rates"]
    for v in ("gfx90a", "gfx942", "gfx1201;gfx906", "sm_121a", ""):
        try:
            ns["rocm_arches"](v)
            raise AssertionError(f"accepted PYTORCH_ROCM_ARCH={v!r}")
        except SystemExit:
            pass
    assert ns["rocm_arches"]("gfx1201,gfx1151") == "gfx1201;gfx1151"
    for need in ("-DUSE_ROCM=1", "--offload-compress", "-DPQX_FORCE_PORTABLE_BITOPS=1", "-Xptxas=--register-usage-level=10",
                 "v >= (12, 2)", "-DOPTB_L2_EVICT_FIRST=1", "build\" / \"hip_src", "else inc.copy()",
                 '"C": {"cxx": ["-O3"]', "PQX_EXT_MODULES subset is only allowed with build_ext", '"sdist"', 'commands != ["build_ext"]',
                 "-ffile-prefix-map=", "header_closure(srcs[m], base, dirs, force_inc)", "def main(argv=None):", 'if __name__ == "__main__":',
                 "def hip_stage_patches()", 'stage_hip_sources(base / "csrc")', "require_patches = src is None if",
                 'b"size_t r1 = n_runs < r + group ? n_runs : r + group;"'):
        assert need in src, need
    assert "-Ofast" not in src and "-ffinite-math-only" not in src, "host fast-math breaks the isfinite guard"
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
    return "setup.py imports no exllamav3; PQX_EXT_MODULES and PYTORCH_ROCM_ARCH refuse bad values"


@check("09_license_files")
def _():
    assert set(LICENSE_FILES) == set(LICENSE_SPECS) | {"PROVENANCE.txt"}, LICENSE_FILES
    for rel, (markers, min_mit) in LICENSE_SPECS.items():
        body = read(rel)
        missing = [m for m in markers if m not in body]
        n = " ".join(body.split()).count(MIT_BODY)
        assert not missing and n >= min_mit, (rel, missing, n)
    prov = read("PROVENANCE.txt")
    assert prov.startswith("Vendored third-party source: exllamav3\nupstream:  https://github.com/turboderp-org/exllamav3\n"
                           "tag:       v1.7.4\ncommit:    813d9d3f"), "PROVENANCE.txt header"
    listed = dict((p, h) for h, p in re.findall(r"^([0-9a-f]{64})  (csrc/\S+)$", prov, re.M))
    assert listed == CSRC, f"PROVENANCE.txt digests differ from csrc/: {sorted(set(listed.items()) ^ set(CSRC.items()))[:5]}"
    return {"license_files": list(LICENSE_FILES), "provenance_digests": len(listed)}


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


def _walk(node):
    yield node
    if isinstance(node, dict):
        for v in node.values():
            yield from _walk(v)
    elif isinstance(node, list):
        for v in node:
            yield from _walk(v)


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


# ---------------------------------------------------------------- K guard of reconstruct_slice
K_HARNESS = r'''#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error("reject"); } while (0)
__attribute__((noinline)) void check_k(float K_, bool mul1) {
@BODY@
    (void)k2;
}
int main() {
    const float bad[] = {std::numeric_limits<float>::quiet_NaN(), -std::numeric_limits<float>::quiet_NaN(),
                         std::numeric_limits<float>::signaling_NaN(), std::numeric_limits<float>::infinity(),
                         -std::numeric_limits<float>::infinity(), 0.0f, -0.0f, 0.5f, 0.9999999f, 1.25f, 2.75f, 4.5f,
                         5.5f, 7.5f, 8.000001f, 8.5f, 9.0f, -1.0f, 1e30f, -1e30f};
    int fail = 0, n = 0;
    for (float v : bad)
        for (bool mul1 : {false, true}) {
            ++n; bool rejected = false;
            try { check_k(v, mul1); } catch (const std::runtime_error&) { rejected = true; }
            if (!rejected) { std::printf("FAIL: accepted K=%g mul1=%d\n", v, (int) mul1); ++fail; }
        }
    for (int k = 1; k <= 8; ++k)
        for (bool mul1 : {false, true}) {
            ++n;
            try { check_k((float) k, mul1); } catch (...) { std::printf("FAIL: rejected K=%d mul1=%d\n", k, (int) mul1); ++fail; }
        }
    for (float v : {1.5f, 2.5f, 3.5f}) {
        n += 2; bool rejected = false;
        try { check_k(v, false); } catch (const std::runtime_error&) { rejected = true; }
        if (!rejected) { std::printf("FAIL: accepted K=%g without mul1\n", v); ++fail; }
        try { check_k(v, true); } catch (...) { std::printf("FAIL: rejected K=%g with mul1\n", v); ++fail; }
    }
    std::printf("K_GUARD cases=%d fail=%d\n", n, fail);
    return fail == 0 ? 0 : 1;
}
'''


def check_k_guard():
    @check("13_k_guard_o3_vs_ofast")
    def _():
        src = read("csrc/bindings.cpp").splitlines()
        start = next(i for i, line in enumerate(src) if "std::isfinite(K_)" in line)
        end = next(i for i, line in enumerate(src[start:], start) if "half-integer bitrates require" in line) + 1
        assert src[start].strip().startswith("TORCH_CHECK("), src[start]
        code = K_HARNESS.replace("@BODY@", "\n".join(src[start:end]))
        res = {"lines": f"csrc/bindings.cpp:{start + 1}-{end}"}
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "k.cpp").write_text(code)
            for mode, flags in (("O3", ["-O3", "-Wall", "-Wextra", "-Werror"]), ("Ofast", ["-Ofast", "-w"])):
                exe = str(Path(td) / f"k_{mode}")
                cc = subprocess.run(["g++", "-std=c++20", *flags, str(Path(td) / "k.cpp"), "-o", exe], capture_output=True, text=True)
                assert cc.returncode == 0, (mode, cc.stderr[-1500:])
                run = subprocess.run([exe], capture_output=True, text=True, timeout=60)
                res[mode] = {"rc": run.returncode, "summary": run.stdout.strip().splitlines()[-1]}
        assert res["O3"]["rc"] == 0 and res["O3"]["summary"].endswith(" fail=0"), res
        assert res["Ofast"]["rc"] != 0, f"-Ofast control accepted every bad K: {res}"
        return res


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
        so = {m: [n for n in data if re.fullmatch(rf"pqx_ext/_{m}\.[^/]*\.so", n)] for m in ("C", "optionb", "ext_rates", "utq", "utq_encode", "native_fp")}
        assert all(len(v) == 1 for v in so.values()), so
        want = {"pqx_ext/__init__.py", "pqx_ext/encode.py", "pqx_ext/native_fp.py", *(v[0] for v in so.values())} | {f"{info}/{n}" for n in ("METADATA", "WHEEL", "RECORD", "top_level.txt")}
        want |= {f"{info}/licenses/{n}" for n in LICENSE_FILES}
        missing, extra = sorted(want - set(data)), sorted(set(data) - want)
        assert not missing and not extra, f"missing={missing} stray={extra}"
        for py in ("pqx_ext/__init__.py", "pqx_ext/encode.py", "pqx_ext/native_fp.py"):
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
            assert mods in (["native_fp", "utq", "utq_encode"], ["ext_rates", "native_fp", "optionb", "utq", "utq_encode"]), mods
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
    ap.add_argument("--check-k-guard", action="store_true")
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
    if a.check_k_guard:
        check_k_guard()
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
