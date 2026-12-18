"""Build pqx_ext._C, pqx_ext._optionb and pqx_ext._ext_rates from the sources in manifest.json, on CUDA and on ROCm.
setup.py imports torch: build against the installed torch with `pip install --no-build-isolation .`.
CUDA: TORCH_CUDA_ARCH_LIST overrides the default list 8.0;8.6;8.9;9.0, plus 10.0;12.0 from nvcc 12.8 and 12.1a
from nvcc 12.9 (nvcc 12.8 cannot build sm_121a). OPTB_L2_EVICT_FIRST=1 selects cp.async with L2::evict_first in
the Option B stage. ROCm: PYTORCH_ROCM_ARCH (default gfx1201;gfx1151; wave32 RDNA gfx10-gfx12 only), hipcc; the
sources are staged in build/hip_src so hipify never writes into csrc/. PQX_FORCE_PORTABLE_BITOPS=1 (ROCm) selects
the exact integer forms of csrc/pqx_compat.cuh in place of the AMD builtins.
PQX_EXT_MODULES: comma-separated subset of C,optionb,ext_rates (default: all three).
PQX_EXT_COMPRESS=0 stores device code uncompressed."""
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import setup
from torch import version as torch_version
from torch.utils import cpp_extension

ROOT = Path(__file__).resolve().parent
M = json.loads((ROOT / "manifest.json").read_text())
MODULES = ("C", "optionb", "ext_rates")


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


def stage_hip_sources(dst: Path) -> None:
    """Mirror csrc/ into dst: write a file only when its bytes differ (unchanged files keep their mtimes, so a
    resumed Ninja build recompiles nothing), and delete mirrored files that left csrc/. hipify output
    (*_hip.*, *.hip, hip_*) beside the mirror is kept."""
    src = ROOT / "csrc"
    want = {p.relative_to(src) for p in src.rglob("*") if p.is_file()}
    for rel in want:
        s, d = src / rel, dst / rel
        if not d.is_file() or d.read_bytes() != s.read_bytes():
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(s, d)
    hipified = re.compile(r"(_hip\.|\.hip$|^hip_)")
    for d in [p for p in dst.rglob("*") if p.is_file()]:
        rel = d.relative_to(dst)
        if rel not in want and not hipified.search(rel.name):
            d.unlink()


hip = bool(torch_version.hip)
compress = os.environ.get("PQX_EXT_COMPRESS", "1") != "0"
modules = selected_modules(os.environ.get("PQX_EXT_MODULES", ",".join(MODULES)))
_PACK_CMDS = frozenset({"build", "build_py", "install", "install_lib", "bdist", "bdist_wheel", "bdist_egg",
                        "sdist", "develop", "editable_wheel"})
if len(modules) < len(MODULES) and (
    "build_ext" not in sys.argv[1:] or any(a in _PACK_CMDS for a in sys.argv[1:])
):
    raise SystemExit("PQX_EXT_MODULES subset is only allowed with build_ext")
ext = cpp_extension.CUDAExtension

if hip:
    print("pqx_ext: ROCm tree", use_rocm_sdk_devel(cpp_extension))
    os.environ["PYTORCH_ROCM_ARCH"] = rocm_arches(os.environ.get("PYTORCH_ROCM_ARCH", "gfx1201;gfx1151"))
    base = ROOT / "build" / "hip_src"
    stage_hip_sources(base / "csrc")
    rel = lambda p: os.path.relpath(base / p, ROOT)     # setuptools wants sources relative to setup.py
    force = ["-include", str(base / M["rocm_force_include"]), "-I" + str(base / M["rocm_include_dir"]), "-DUSE_ROCM=1"]
    force += ["-DPQX_FORCE_PORTABLE_BITOPS=1"] if os.environ.get("PQX_FORCE_PORTABLE_BITOPS") == "1" else []
    dev = ["-O3", "-Wno-register", "-DHIPBLAS_USE_HIP_HALF", "-fgpu-flush-denormals-to-zero"] + force
    dev += ["--offload-compress"] if compress else []
    inc = [str(base / d) for d in M["include_dirs"]]
    args = {"cxx": ["-O3"] + force, "nvcc": dev}
    srcs = {"C": M["sources"]["rocm"], "optionb": M["sources"]["optionb"], "ext_rates": M["sources"]["ext_rates"]}
    built = {m: ext(f"pqx_ext._{m}", [rel(s) for s in srcs[m]], include_dirs=inc.copy(), extra_compile_args=args,
                    libraries=["hipblas"] if m == "C" else []) for m in modules}
else:
    nvcc = subprocess.run([os.path.join(cpp_extension.CUDA_HOME, "bin", "nvcc"), "--version"],
                          capture_output=True, text=True, check=True).stdout
    v = tuple(map(int, re.search(r"release (\d+)\.(\d+)", nvcc).groups()))
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", ";".join(
        ["8.0", "8.6", "8.9", "9.0"] + (["10.0", "12.0"] if v >= (12, 8) else []) + (["12.1a"] if v >= (12, 9) else [])))
    inc = [str(ROOT / d) for d in M["include_dirs"]]
    dev = ["-O3", "--use_fast_math", "-Xcudafe", "--diag_suppress=177", "-Xcudafe", "--diag_suppress=20012"]
    dev += ["--compress-mode=size"] if compress and v >= (12, 8) else []
    # Option B and the extended rates keep the flags of their standalone builds: a ptxas report per object, and
    # (Option B) register-usage level 10 so the dp4a kernels keep their 79-80 registers and do not spill.
    hidden = ["-Xptxas=-v", "-Xcompiler", "-fvisibility=hidden"]
    reglvl = ["-Xptxas=--register-usage-level=10"] if v >= (12, 2) else []
    optb = dev + hidden + reglvl
    optb += ["-DOPTB_L2_EVICT_FIRST=1"] if os.environ.get("OPTB_L2_EVICT_FIRST") == "1" else []
    args = {"C": {"cxx": ["-O3"], "nvcc": dev},
            "optionb": {"cxx": ["-O3", "-fvisibility=hidden"], "nvcc": optb},
            "ext_rates": {"cxx": ["-O3", "-fvisibility=hidden"], "nvcc": dev + hidden + reglvl}}
    srcs = {"C": M["sources"]["cuda"], "optionb": M["sources"]["optionb"], "ext_rates": M["sources"]["ext_rates"]}
    built = {m: ext(f"pqx_ext._{m}", srcs[m], include_dirs=inc.copy(), extra_compile_args=args[m]) for m in modules}

setup(ext_modules=list(built.values()), cmdclass={"build_ext": cpp_extension.BuildExtension})
