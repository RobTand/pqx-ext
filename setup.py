"""Build pqx_ext._urtq, _urtq_encode, _native_fp, and _ring from the sources in manifest.json, on CUDA and ROCm.

All four clean-room modules build with -DPQX_NO_VENDOR, the csrc include directory, hidden symbol visibility,
stripped host DWARF (-g0 / -Wl,-s), and the resource reports (-Xptxas=-v on CUDA; -Rpass-analysis=kernel-resource-usage
on ROCm) that tools/ptxas_gate.py and tools/hip_resource_gate.py verify against tools/kernel_rosters.json.
The encoder (_urtq_encode) builds without fast math and without FMA contraction (-fmad=false; ROCm -ffp-contract=off),
so CUDA and ROCm produce identical codes.

Commands that do not build extensions (sdist, egg_info, dist_info, check, clean, and display options) never import
torch and never invoke nvcc.

CUDA: TORCH_CUDA_ARCH_LIST overrides the default list 8.0;8.6;8.9;9.0, plus 10.0;12.0 from nvcc 12.8 and 12.1a
from nvcc 12.9 (nvcc 12.8 cannot build sm_121a). The encoder targets only 12.0 and 12.1a of that list; urtq,
native_fp, and ring target the full list.
ROCm: PYTORCH_ROCM_ARCH (default gfx1201;gfx1151; wave32 RDNA gfx10xx-gfx12xx only), hipcc. Sources are staged in
build/hip_src/csrc so hipify never modifies csrc/. Each ROCm module depends on its staged header closure, and a
staged change touches every source that includes it because Ninja has no ROCm depfile. urtq and urtq_encode target
the gfx11xx/gfx12xx WMMA subset of PYTORCH_ROCM_ARCH; native_fp and ring target all of PYTORCH_ROCM_ARCH.
PQX_FORCE_PORTABLE_BITOPS=1 (ROCm) selects the exact integer forms of csrc/pqx_compat.cuh instead of AMD builtins.

Host and device objects receive -ffile-prefix-map for the source tree (/pqx-src) and the Python, torch, and toolkit
prefixes (/pqx-dep-N); linking strips run-time search paths pointing into those prefixes.
PQX_EXT_MODULES: comma-separated subset of urtq,urtq_encode,native_fp,ring (default: all; allowed only with build_ext).
PQX_EXT_COMPRESS=0 stores device code uncompressed.
"""
import contextlib
import importlib.util
import io
import json
import logging
import os
import re
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import setup

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / "manifest.json").read_text())
MODULES = ("urtq", "urtq_encode", "native_fp", "ring")
_META_CMDS = frozenset({"sdist", "egg_info", "dist_info", "check", "clean"})
_SYSTEM = re.compile(r"/(usr|lib|lib64|etc|bin|sbin|opt/(rocm|cuda)[^/]*)(/.*)?|/(opt)?")
INCLUDE = re.compile(r'^\s*#\s*include\s*(?:"([^"]+)"|<([^>]+)>)', re.M)


def selected_modules(value: str) -> list:
    want = [t.strip() for t in value.split(",") if t.strip()]
    bad = [t for t in want if t not in MODULES]
    if bad or not want:
        raise SystemExit(f"PQX_EXT_MODULES: unknown or empty module list {value!r} (choose from {','.join(MODULES)})")
    return [m for m in MODULES if m in want]


def rocm_arches(value: str) -> str:
    arches = [a for a in value.replace(",", ";").split(";") if a]
    bad = [a for a in arches if not re.fullmatch(r"gfx1[0-2]\d\d", a)]
    if bad or not arches:
        raise SystemExit(f"PYTORCH_ROCM_ARCH: {bad or value!r} is not a wave32 RDNA target (gfx10xx, gfx11xx, gfx12xx)")
    return ";".join(arches)


def urtq_rocm_arches(value: str) -> list:
    """Wave32 RDNA 3 / 3.5 / 4 targets with native WMMA (gfx11xx, gfx12xx) from PYTORCH_ROCM_ARCH."""
    arches = list(dict.fromkeys(a for a in rocm_arches(value).split(";") if re.fullmatch(r"gfx1[12]\d\d", a)))
    if not arches:
        raise SystemExit(
            f"PYTORCH_ROCM_ARCH: {value!r} contains no URTQ wave32 WMMA target (gfx11xx or gfx12xx)"
        )
    return arches


def urtq_encode_cuda_arches(value: str) -> list:
    """CUDA targets of the encoder in TORCH_CUDA_ARCH_LIST: 12.0 and 12.1a. Its 1,024-thread kernels use 64 registers
    per thread and spill on sm_80..sm_89; pqx_ext._urtq_encode refuses every other CUDA device."""
    arches = [a for a in dict.fromkeys(re.split(r"[;,\s]+", value)) if a in ("12.0", "12.1a")]
    if not arches:
        raise SystemExit(f"TORCH_CUDA_ARCH_LIST: {value!r} contains no URTQ encoder target (12.0 or 12.1a)")
    return arches


def parse_commands(argv: list):
    """The setup.py commands of argv, parsed with their options by setuptools (so `sdist -d build_ext` is one
    command). [] means display options only or an argv that setuptools itself will reject (no torch import)."""
    from setuptools.dist import Distribution
    dist, level = Distribution({"script_name": "setup.py", "script_args": list(argv)}), logging.getLogger().level
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            if not dist.parse_command_line():
                return []
    except (Exception, SystemExit):
        return []
    finally:
        logging.getLogger().setLevel(level)
    return dist.commands


def needs_extensions(commands) -> bool:
    return bool(commands) and not set(commands) <= _META_CMDS


def use_rocm_sdk_devel(cpp) -> str:
    """Point torch at a ROCm tree that has the library headers its CUDAContext needs (hipblas/hipblas.h): the
    _rocm_sdk_devel wheel when torch's own ROCM_HOME lacks them. An explicit ROCM_HOME/ROCM_PATH is left alone."""
    if os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH"):
        return "environment"
    has_libs = lambda root: bool(root) and (Path(root) / "include" / "hipblas" / "hipblas.h").is_file()
    if has_libs(cpp.ROCM_HOME):
        return f"torch: {cpp.ROCM_HOME}"
    dev = importlib.util.find_spec("_rocm_sdk_devel")
    if dev and dev.origin and has_libs(os.path.dirname(os.path.realpath(dev.origin))):
        cpp.ROCM_HOME = os.path.dirname(os.path.realpath(dev.origin))
        return f"_rocm_sdk_devel: {cpp.ROCM_HOME}"
    return f"unresolved: {cpp.ROCM_HOME}"


def hip_name(rel: Path) -> Path:
    """The path that hipify_python (PyTorch extension mode) writes for rel."""
    sub = lambda s: s.replace("cuda", "hip").replace("CUDA", "HIP").replace("THC", "THH")
    stem, ext = os.path.splitext(rel.name)
    ext = ".hip" if ext == ".cu" else ext
    parent, stem2 = sub(rel.parent.as_posix()), sub(stem)
    if parent == rel.parent.as_posix() and stem2 + ext == rel.name:
        stem2 += "_hip"
    return Path(parent) / (stem2 + ext)


def stage_hip_sources(dst: Path, src: Path | None = None) -> set:
    """Mirror src (default csrc/) into dst cleanly: write a file only when its bytes differ (unchanged files keep
    their mtimes; written files get a current mtime so a revert is still newer than prior objects), and delete every
    other file except the hipify output of an unchanged file. Returns the relative paths written or deleted."""
    src = src or ROOT / "csrc"
    want = {p.relative_to(src) for p in src.rglob("*") if p.is_file()}
    expected = {r: (src / r).read_bytes() for r in want}
    changed = {r for r in want if not (dst / r).is_file() or (dst / r).read_bytes() != expected[r]}
    for r in changed:
        (dst / r).parent.mkdir(parents=True, exist_ok=True)
        (dst / r).write_bytes(expected[r])
    keep = want | {hip_name(r) for r in want - changed}
    gone = {p.relative_to(dst) for p in dst.rglob("*") if p.is_file()} - keep if dst.is_dir() else set()
    for r in gone:
        (dst / r).unlink()
    return changed | gone


def header_closure(sources, base: Path, include_dirs, force_includes=()) -> list:
    """The local headers (under base) that sources include (quoted or angle-bracket), transitively, plus
    force_includes and theirs, as paths relative to setup.py. Includes that resolve outside base are ignored."""
    top, todo, seen = base.resolve(), [base / f for f in (*force_includes, *sources)], set()
    while todo:
        f = todo.pop().resolve()
        if f in seen or not f.is_relative_to(top) or not f.is_file():
            continue
        seen.add(f)
        for quoted, angled in INCLUDE.findall(f.read_text(errors="replace")):
            inc = quoted or angled
            search = ([f.parent / inc] if quoted else []) + [base / d / inc for d in include_dirs]
            todo += [c for c in search if c.is_file()][:1]
    return sorted(os.path.relpath(f, ROOT) for f in seen - {(base / s).resolve() for s in sources})


def host_prefixes(cpp, torch_dir: str) -> list:
    """Build-host directories that reach compiled objects: Python, torch, the toolkits and the include paths."""
    paths = [sys.prefix, sys.base_prefix, sys.exec_prefix, sys.base_exec_prefix, torch_dir]
    paths += [sysconfig.get_path(k) for k in ("include", "platinclude", "stdlib", "purelib", "platlib")]
    paths += [os.environ.get(k) for k in ("ROCM_HOME", "ROCM_PATH", "CUDA_HOME", "CUDA_PATH", "CUDA_INC_PATH", "CUDNN_HOME")]
    paths += [getattr(cpp, k, None) for k in ("ROCM_HOME", "CUDA_HOME", "CUDNN_HOME")]
    return paths + sum((os.environ.get(k, "").split(os.pathsep) for k in ("CPATH", "C_INCLUDE_PATH", "CPLUS_INCLUDE_PATH")), [])


def prefix_map(root, paths) -> list:
    """(old, new) prefix pairs, shortest old first: root (raw and resolved) -> /pqx-src, every other absolute
    non-system path -> /pqx-dep-N. GCC and Clang apply the last matching map, so a longer prefix wins."""
    ok = lambda p: bool(p) and os.path.isabs(p) and not re.search(r"[=,\s\x00]", p)
    roots = dict.fromkeys(
        q for q in (f(str(root)) for f in (os.path.abspath, os.path.realpath)) if ok(q) and not _SYSTEM.fullmatch(q))
    deps = {
        q for p in paths if ok(p) for q in (os.path.abspath(p), os.path.realpath(p))
        if ok(q) and not _SYSTEM.fullmatch(q) and q not in roots}
    deps = sorted(deps)
    deps = [p for p in deps if not any(p.startswith(q + "/") for q in deps)]
    pairs = [(r, "/pqx-src") for r in roots] + [(p, f"/pqx-dep-{i}") for i, p in enumerate(deps)]
    return sorted(pairs, key=lambda kv: (len(kv[0]), kv[0]))


def prefix_map_flags(pairs, nvcc=False) -> list:
    return [a for o, n in pairs for a in (["-Xcompiler"] if nvcc else []) + [f"-ffile-prefix-map={o}={n}"]]


def strip_host_rpaths(args, prefixes) -> list:
    """Drop run-time search path entries (-Wl,-rpath..., -Wl,-R..., -R...) that point into prefixes (including via
    symlinks or inside colon-separated lists), keeping unrelated entries, -rpath-link and -L."""
    norm_p = {q for p in prefixes if p for q in (os.path.normpath(p), os.path.realpath(p)) if q and q != "/"}

    def inside(d: str) -> bool:
        if not d:
            return False
        cands = (os.path.normpath(d), os.path.realpath(d)) if os.path.isabs(d) else (os.path.normpath(d),)
        return any(c == p or c.startswith(p + "/") for c in cands for p in norm_p)

    def keep_entries(val: str):
        kept = [e for e in val.split(":") if not inside(e)]
        return ":".join(kept) if any(kept) else None

    rp_opts = ("-rpath", "--rpath", "-R")
    out, i = [], 0
    while i < len(args):
        a = args[i]
        if a == "-R" and i + 1 < len(args):
            nv = keep_entries(args[i + 1])
            if nv is not None:
                out += ["-R", nv]
            i += 2
            continue
        i += 1
        if len(a) > 2 and a.startswith("-R"):
            nv = keep_entries(a[2:])
            if nv is not None:
                out.append("-R" + nv)
            continue
        if a.startswith("-Wl,"):
            parts = a[4:].split(",")
            while parts and parts[-1] in rp_opts and i < len(args) and args[i].startswith("-Wl,"):
                parts.extend(args[i][4:].split(","))
                i += 1
            keep, j = [], 0
            while j < len(parts):
                p = parts[j]
                if p in rp_opts and j + 1 < len(parts):
                    nv = keep_entries(parts[j + 1])
                    if nv is not None:
                        keep += [p, nv]
                    j += 2
                    continue
                j += 1
                if p.startswith(("-rpath=", "--rpath=", "-R=")):
                    k, v = p.split("=", 1)
                    nv = keep_entries(v)
                    if nv is not None:
                        keep.append(f"{k}={nv}")
                elif len(p) > 2 and p.startswith("-R"):
                    nv = keep_entries(p[2:])
                    if nv is not None:
                        keep.append("-R" + nv)
                else:
                    keep.append(p)
            if keep:
                out.append("-Wl," + ",".join(keep))
            continue
        out.append(a)
    return out


def extensions(modules: list):
    """The CUDAExtension entries of modules and their build_ext class. Imports torch."""
    import torch
    from torch.utils import cpp_extension
    ext, hip = cpp_extension.CUDAExtension, bool(torch.version.hip)
    compress = os.environ.get("PQX_EXT_COMPRESS", "1") != "0"
    if hip:
        print("pqx_ext: ROCm tree", use_rocm_sdk_devel(cpp_extension))
    elif not cpp_extension.CUDA_HOME:
        raise SystemExit("pqx_ext: CUDA_HOME is unset and torch found no CUDA toolkit; set CUDA_HOME to the toolkit "
                         "that has bin/nvcc (a ROCm build needs a ROCm torch)")
    pairs = prefix_map(ROOT, host_prefixes(cpp_extension, os.path.dirname(torch.__file__)))
    fmap = prefix_map_flags(pairs)
    srcs = {m: M["sources"][m] for m in MODULES}

    if hip:
        os.environ["PYTORCH_ROCM_ARCH"] = rocm_arches(os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201;gfx1151"))
        base = ROOT / "build" / "hip_src"
        changed_rel = stage_hip_sources(base / "csrc")
        written = {r for r in changed_rel if (base / "csrc" / r).is_file()}
        deleted_input = bool(changed_rel - written - {hip_name(r) for r in written})
        changed = {(base / "csrc" / r).resolve() for r in changed_rel}
        rel = lambda p: os.path.relpath(base / p, ROOT)
        inc_dirs = list(M["include_dirs"])
        for s in sorted({s for v in srcs.values() for s in v}) if changed else ():
            if deleted_input or changed & {(base / s).resolve(), *((ROOT / h).resolve() for h in header_closure([s], base, inc_dirs))}:
                for p in (base / s, base / hip_name(Path(s))):
                    if p.is_file():
                        os.utime(p)
        portable = ["-DPQX_FORCE_PORTABLE_BITOPS=1"] if os.environ.get("PQX_FORCE_PORTABLE_BITOPS") == "1" else []
        # All four modules preserve IEEE FP32 subnormals (no -fgpu-flush-denormals-to-zero).
        # urtq and urtq_encode target wave32 WMMA arches (gfx11xx/gfx12xx); native_fp and ring target all of PYTORCH_ROCM_ARCH.
        dev_base = ["-O3", "-g0", "-DUSE_ROCM=1", "-DPQX_NO_VENDOR", "-Rpass-analysis=kernel-resource-usage"] + portable + fmap
        dev_base += ["--offload-compress"] if compress else []
        if any("gpu-rdc" in f for f in fmap):
            dev_base += ["-fno-gpu-rdc"]
        cxx_base = ["-O3", "-g0", "-fvisibility=hidden", "-DUSE_ROCM=1", "-DPQX_NO_VENDOR"] + portable + fmap
        archs = os.environ["PYTORCH_ROCM_ARCH"]
        arches_of = lambda m: archs.split(";") if m in ("native_fp", "ring") else urtq_rocm_arches(archs)
        dev_of = lambda m: dev_base + [f"--offload-arch={a}" for a in arches_of(m)] + (["-ffp-contract=off"] if m == "urtq_encode" else [])
        libs = {"urtq": ["hipblas", "hipblaslt"], "native_fp": ["hipblas", "hipblaslt"]}
        built = {m: ext(f"pqx_ext._{m}", [rel(s) for s in srcs[m]],
                        include_dirs=[str(base / d) for d in inc_dirs],
                        extra_compile_args={"cxx": list(cxx_base), "nvcc": dev_of(m)},
                        extra_link_args=["-Wl,-s"],
                        depends=header_closure(srcs[m], base, inc_dirs) + ["setup.py"],
                        libraries=libs.get(m, [])) for m in modules}
    else:
        nvcc = subprocess.run([os.path.join(cpp_extension.CUDA_HOME, "bin", "nvcc"), "--version"],
                              capture_output=True, text=True, check=True).stdout
        v = tuple(map(int, re.search(r"release (\d+)\.(\d+)", nvcc).groups()))
        os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ";".join(
            ["8.0", "8.6", "8.9", "9.0"] + (["10.0", "12.0"] if v >= (12, 8) else []) + (["12.1a"] if v >= (12, 9) else [])))
        inc = [str(ROOT / d) for d in M["include_dirs"]]
        ieee = ["-O3", "-Xcompiler", "-g0", "-Xcudafe", "--diag_suppress=177", "-Xcudafe", "--diag_suppress=20012"]
        ieee += ["--compress-mode=size"] if compress and v >= (12, 8) else []
        nvcc_fmap = prefix_map_flags(pairs, nvcc=True)
        # cpp_extension._get_cuda_arch_flags returns [] if any nvcc flag contains the substring "arch"
        # (e.g. a checkout under "research" or an "aarch64" prefix); emit the -gencode flags explicitly.
        if any("arch" in f for f in nvcc_fmap):
            if not hasattr(cpp_extension, "_get_cuda_arch_flags"):
                raise SystemExit("pqx_ext: cannot preserve CUDA arch flags when a mapped path contains 'arch'")
            ieee += cpp_extension._get_cuda_arch_flags([])
        ieee += nvcc_fmap
        hidden = ["-Xptxas=-v", "-Xcompiler", "-fvisibility=hidden"]
        reglvl = ["-Xptxas=--register-usage-level=10"] if v >= (12, 2) else []

        # Record exact native cubin tokens (excluding any +PTX token and preserving 'a'/'f' suffixes) for urtq1_target().
        # Macro name intentionally avoids the substring "arch" so torch's _get_cuda_arch_flags() is unaffected.
        def cubin_def(arches):
            toks = ["sm_" + a.replace(".", "") for a in dict.fromkeys(arches) if re.fullmatch(r"\d+\.\d+[af]?", a)]
            return [f"-DPQX_URTQ_CUBIN_LIST={':'.join(toks)}"] if toks else []

        urtq_cubin_def = cubin_def(re.split(r"[;,\s]+", os.environ["TORCH_CUDA_ARCH_LIST"]))
        enc_arches = urtq_encode_cuda_arches(os.environ["TORCH_CUDA_ARCH_LIST"]) if "urtq_encode" in modules else []
        enc_dev = [f for f in ieee if "-gencode" not in f]
        enc_dev += [f"-gencode=arch=compute_{n},code=sm_{n}" for n in (a.replace(".", "") for a in enc_arches)]
        args = {
            "urtq": {
                "cxx": ["-O3", "-g0", "-fvisibility=hidden", "-DPQX_NO_VENDOR"] + urtq_cubin_def + fmap,
                "nvcc": ieee + hidden + reglvl + ["-DPQX_NO_VENDOR"] + urtq_cubin_def,
            },
            "urtq_encode": {
                "cxx": ["-O3", "-g0", "-fvisibility=hidden", "-DPQX_NO_VENDOR"] + cubin_def(enc_arches) + fmap,
                "nvcc": enc_dev + hidden + ["-fmad=false", "-DPQX_NO_VENDOR"] + cubin_def(enc_arches),
            },
            "native_fp": {
                "cxx": ["-O3", "-g0", "-fvisibility=hidden", "-DPQX_NO_VENDOR"] + fmap,
                "nvcc": ieee + hidden + reglvl + ["-DPQX_NO_VENDOR"],
            },
            "ring": {
                "cxx": ["-O3", "-g0", "-fvisibility=hidden", "-DPQX_NO_VENDOR"] + fmap,
                "nvcc": ieee + hidden + reglvl + ["-DPQX_NO_VENDOR"],
            },
        }
        libs = {"urtq": ["cublas"], "native_fp": ["cublas", "cublasLt"]}
        built = {m: ext(f"pqx_ext._{m}", srcs[m],
                        include_dirs=inc.copy(),
                        extra_compile_args=args[m],
                        extra_link_args=["-Wl,-s"],
                        depends=["setup.py"],
                        libraries=libs.get(m, [])) for m in modules}

    class BuildExtension(cpp_extension.BuildExtension):
        def build_extensions(self):
            for k in ("linker_so", "linker_so_cxx", "linker_exe"):
                if getattr(self.compiler, k, None):
                    setattr(self.compiler, k, strip_host_rpaths(getattr(self.compiler, k), [o for o, _ in pairs]))
            super().build_extensions()

    return list(built.values()), BuildExtension


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    commands = parse_commands(argv)
    modules = selected_modules(os.environ.get("PQX_EXT_MODULES", ",".join(MODULES)))
    if len(modules) < len(MODULES) and commands != ["build_ext"]:
        raise SystemExit("PQX_EXT_MODULES subset is only allowed with build_ext")
    if not needs_extensions(commands):
        return setup(script_args=argv)
    built, build_ext = extensions(modules)
    return setup(script_args=argv, ext_modules=built, cmdclass={"build_ext": build_ext})


if __name__ == "__main__":
    main()
