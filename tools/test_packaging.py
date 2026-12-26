#!/usr/bin/env python3
"""Packaging tests of setup.py (not part of the package). Uses setuptools and packaging; no torch, nvcc or GPU.
Run with `python -I -B tools/test_packaging.py`. Every test that writes uses a temporary copy of the tree, so the
checkout stays clean. g++ and readelf tests print SKIP when the tool is absent. Exit 0 when every test passes."""
import importlib.util
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import types
from contextlib import contextmanager
from pathlib import Path

try:
    from setuptools.modified import newer_group
except ImportError:
    from setuptools._distutils.dep_util import newer_group

ROOT = Path(__file__).resolve().parent.parent
TESTS, FAILED = [], []
HOSTILE = (
    "import sys\n"
    "class NoTorch:\n"
    "    def find_spec(self, name, path=None, target=None):\n"
    "        if name == 'torch' or name.startswith('torch.'): raise AssertionError('setup.py imported ' + name)\n"
    "sys.meta_path.insert(0, NoTorch())\n"
    "import runpy; sys.argv = ['setup.py'] + sys.argv[1:]; runpy.run_path('setup.py', run_name='__main__')\n")


def test(fn):
    TESTS.append(fn)
    return fn


def copy_tree(dst: Path) -> Path:
    shutil.copytree(ROOT, dst, ignore=shutil.ignore_patterns(".git", "build", "dist", "tools", ".github", "*.egg-info",
                                                              "__pycache__"))
    return dst


def load_setup(root: Path):
    spec = importlib.util.spec_from_file_location(f"pqx_setup_{abs(hash(root))}", root / "setup.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@contextmanager
def env(**kv):
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update({k: v for k, v in kv.items() if v is not None})
    for k in (k for k, v in kv.items() if v is None):
        os.environ.pop(k, None)
    try:
        yield
    finally:
        for k, v in old.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


@contextmanager
def fake_torch(hip: bool, cuda_home=None, torch_dir="/" + "opt/fake-torch", arch_fn=None):
    """A torch whose CUDAExtension records its arguments; restored afterwards."""
    names = ("torch", "torch.utils", "torch.utils.cpp_extension")
    saved = {n: sys.modules.get(n) for n in names}
    torch, utils, cpp = (types.ModuleType(n) for n in names)
    torch.__file__ = torch_dir + "/__init__.py"
    torch.version = types.SimpleNamespace(hip="7.1" if hip else None, cuda=None if hip else "13.0")
    torch.utils, utils.cpp_extension = utils, cpp
    cpp.CUDAExtension = lambda name, sources, **kw: types.SimpleNamespace(name=name, sources=sources, **kw)
    cpp.BuildExtension = type("BuildExtension", (), {"build_extensions": lambda self: None})
    cpp.CUDA_HOME, cpp.ROCM_HOME, cpp.CUDNN_HOME = cuda_home, None, None
    if arch_fn is None:
        def arch_fn(cflags=None):
            if cflags and any("TORCH_EXTENSION_NAME" not in f and "arch" in f for f in cflags):
                return []
            arches = [a for a in os.environ.get("TORCH_CUDA_ARCH_LIST", "").replace(" ", ";").split(";") if a]
            out = []
            for a in arches:
                v = a.split("+", 1)[0].replace(".", "")
                out.append(f"-gencode=arch=compute_{v},code=sm_{v}")
                if a.endswith("+PTX"):
                    out.append(f"-gencode=arch=compute_{v},code=compute_{v}")
            return sorted(set(out))
    cpp._get_cuda_arch_flags = arch_fn
    sys.modules.update(zip(names, (torch, utils, cpp)))
    try:
        yield cpp
    finally:
        for n, m in saved.items():
            sys.modules.pop(n, None) if m is None else sys.modules.__setitem__(n, m)


def refused(fn, *a, need=""):
    try:
        fn(*a)
    except SystemExit as e:
        assert need in str(e), str(e)
        return True
    return False


S = load_setup(ROOT)


# ---------------------------------------------------------------- 2: no torch or nvcc for sdist and metadata
@test
def commands_are_parsed_with_their_options():
    cases = {"egg_info --egg-base build": False, "sdist -d build_ext": False, "--command-packages foo sdist": False,
             "--version": False, "-V": False, "--name": False, "--help": False, "-h": False, "--help-commands": False,
             "build_ext --help": False, "sdist --help": False, "dist_info": False, "check": False, "clean": False,
             "no_such_command": False, "--no-such-option": False, "": False,
             "sdist bdist_wheel": True, "build_py": True, "build_ext": True, "bdist_wheel": True,
             "bdist_wheel --skip-build": True, "editable_wheel": True, "install": True}
    got = {c: S.needs_extensions(S.parse_commands(c.split())) for c in cases}
    assert got == cases, {c: g for c, g in got.items() if g != cases[c]}
    assert S.parse_commands("sdist -d build_ext".split()) == ["sdist"]
    assert S.parse_commands("egg_info --egg-base build".split()) == ["egg_info"]


@test
def module_subset_only_with_build_ext():
    with env(PQX_EXT_MODULES="urtq"), fake_torch(hip=False):
        for argv in ("sdist", "egg_info", "build_py", "bdist_wheel", "build_ext bdist_wheel", "sdist -d build_ext",
                     "--version", "install"):
            assert refused(S.main, argv.split(), need="subset is only allowed with build_ext"), argv
        # build_ext passes the subset rule and stops at the missing toolkit instead
        assert refused(S.main, ["build_ext"], need="CUDA_HOME")
    with env(PQX_EXT_MODULES="ring"), fake_torch(hip=False):
        assert refused(S.main, ["build_ext"], need="CUDA_HOME")
    with env(PQX_EXT_MODULES="urtq,bogus"):
        assert refused(S.main, ["build_ext"], need="PQX_EXT_MODULES")
    with env(PQX_EXT_MODULES="C"):
        assert refused(S.main, ["build_ext"], need="PQX_EXT_MODULES")


@test
def cpu_torch_without_cuda_home_is_refused_by_name():
    with env(PQX_EXT_MODULES=None), fake_torch(hip=False, cuda_home=None):
        assert refused(S.main, ["build_ext"], need="CUDA_HOME")
        assert refused(S.main, ["bdist_wheel"], need="CUDA_HOME")


@test
def sdist_egg_info_and_version_never_import_torch():
    with tempfile.TemporaryDirectory() as td:
        tree, out = copy_tree(Path(td) / "t"), Path(td) / "dist"
        for argv in (["--version"], ["build_ext", "--help"], ["egg_info"], ["sdist", "-d", str(out)],
                     ["dist_info", "--output-dir", str(out)]):
            cp = subprocess.run([sys.executable, "-I", "-B", "-c", HOSTILE, *argv], cwd=tree, capture_output=True,
                                text=True, env={k: v for k, v in os.environ.items() if k not in ("CUDA_HOME", "ROCM_HOME")})
            assert cp.returncode == 0, (argv, cp.stderr[-1500:])
        with tarfile.open(out / "pqx_ext-0.4.1.tar.gz") as tf:
            names = [m.name.split("/", 1)[1] for m in tf.getmembers() if m.isfile()]
            assert tf.extractfile("pqx_ext-0.4.1/csrc/ring/ring_gpu.cu").read() == (ROOT / "csrc/ring/ring_gpu.cu").read_bytes()
        csrc = sorted(p.relative_to(ROOT).as_posix() for p in (ROOT / "csrc").rglob("*") if p.is_file())
        assert sorted(n for n in names if n.startswith("csrc/")) == csrc, "sdist csrc/ differs from the tree"
        assert {"setup.py", "manifest.json", "pqx_ext/__init__.py", "pqx_ext/uva_gather.py", "LICENSE"} <= set(names)
        assert not any(n.startswith(("tools/", ".github/")) for n in names)


# ---------------------------------------------------------------- 3: ROCm header tracking under build/hip_src
@test
def hip_names_match_hipify():
    cases = {"a/b.cu": "a/b.hip", "a/x.cuh": "a/x_hip.cuh", "cuda_drv.cpp": "hip_drv.cpp", "cuda/x.h": "hip/x.h",
             "ring_bind.cpp": "ring_bind_hip.cpp", "q/urtq_CUDA.cu": "q/urtq_HIP.hip"}
    got = {k: S.hip_name(Path(k)).as_posix() for k in cases}
    assert got == cases, got


@test
def stage_hip_sources_tracks_changes():
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / "src", Path(td) / "dst"
        files = {"a/foo.cuh": "1", "a/foo_bar.cuh": "2", "b.cu": "3", "cuda_drv.cpp": "4"}
        for rel, body in files.items():
            (src / rel).parent.mkdir(parents=True, exist_ok=True)
            (src / rel).write_text(body)
        assert S.stage_hip_sources(dst, src) == {Path(r) for r in files}
        outs = ["a/foo_hip.cuh", "a/foo_bar_hip.cuh", "b.hip", "hip_drv.cpp"]
        for rel in outs:
            (dst / rel).write_text("hipified")
        (dst / "stray.txt").write_text("x")
        every = [p for p in dst.rglob("*") if p.is_file()]
        for p in every:
            os.utime(p, (1_000_000, 1_000_000))
        assert S.stage_hip_sources(dst, src) == {Path("stray.txt")}
        assert all(p.stat().st_mtime == 1_000_000 for p in every if p.name != "stray.txt"), "unchanged file touched"
        (src / "a/foo.cuh").write_text("1 edited")
        assert S.stage_hip_sources(dst, src) == {Path("a/foo.cuh"), Path("a/foo_hip.cuh")}
        assert (dst / "a/foo.cuh").read_text() == "1 edited" and not (dst / "a/foo_hip.cuh").exists()
        assert (dst / "a/foo_bar_hip.cuh").stat().st_mtime == 1_000_000, "a sibling that shares the prefix was touched"
        (src / "cuda_drv.cpp").unlink()
        assert S.stage_hip_sources(dst, src) == {Path("cuda_drv.cpp"), Path("hip_drv.cpp")}
        assert sorted(p.relative_to(dst).as_posix() for p in dst.rglob("*") if p.is_file()) == [
            "a/foo.cuh", "a/foo_bar.cuh", "a/foo_bar_hip.cuh", "b.cu", "b.hip"]


@test
def header_closure_is_transitive_and_contained():
    with tempfile.TemporaryDirectory() as td:
        base, outside = Path(td) / "base", Path(td) / "outside.h"
        tree = {"csrc/s.cu": '#include "h1.cuh"\n#include <ang.h>\n#include <vector>\n#include "evil.h"\n#include "missing.h"\n',
                "csrc/ang.h": "",   # sibling must NOT satisfy angle include <ang.h>
                "csrc/h1.cuh": '  #  include "deep.h"\n', "csrc/inc/deep.h": "", "csrc/inc/ang.h": '#include "deep2.h"\n',
                "csrc/inc/deep2.h": "", "csrc/f.cuh": '#include "g.h"\n', "csrc/g.h": "", "csrc/unused.h": ""}
        for rel, body in tree.items():
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            (base / rel).write_text(body)
        outside.write_text('#include "csrc/unused.h"\n')
        (base / "csrc/evil.h").symlink_to(outside)
        got = S.header_closure(["csrc/s.cu"], base, ["csrc/inc"], force_includes=("csrc/f.cuh",))
        want = sorted(os.path.relpath(base.resolve() / r, S.ROOT) for r in ("csrc/h1.cuh", "csrc/inc/deep.h",
                                                                             "csrc/inc/ang.h", "csrc/inc/deep2.h",
                                                                             "csrc/f.cuh", "csrc/g.h"))
        assert got == want, got


@test
def rocm_extensions_depend_on_headers_and_recompile_includers():
    with tempfile.TemporaryDirectory() as td:
        tree = copy_tree(Path(td) / "t")
        T = load_setup(tree)
        with env(ROCM_HOME=td, PQX_EXT_COMPRESS=None), fake_torch(hip=True):
            exts = {e.name: e for e in T.extensions(list(T.MODULES))[0]}
        assert sorted(exts) == ["pqx_ext._native_fp", "pqx_ext._ring", "pqx_ext._urtq", "pqx_ext._urtq_encode", "pqx_ext._uva_gather"]
        for e in exts.values():
            assert not any(("/ven" + "dor/") in d for d in e.depends), e.name
            assert "setup.py" in e.depends, e.name
            assert "build/hip_src/csrc/pqx_compat.cuh" in e.depends, e.name
            assert not (set(e.depends) & set(e.sources)), e.name
        uva = exts["pqx_ext._uva_gather"]
        assert not uva.libraries and "build/hip_src/csrc/uva_gather/uva_gather_kernels.cuh" in uva.depends
        assert "build/hip_src/csrc/ring/ring_plan.h" in exts["pqx_ext._ring"].depends
        assert "build/hip_src/csrc/urtq/urtq_guards.h" in exts["pqx_ext._urtq"].depends
        ea, eb = exts["pqx_ext._urtq"].extra_compile_args, exts["pqx_ext._ring"].extra_compile_args
        assert ea is not eb and ea["nvcc"] is not eb["nvcc"] and ea["cxx"] is not eb["cxx"], "flag lists alias"
        staged = tree / "build/hip_src"
        for p in staged.rglob("*"):
            os.utime(p, (1_000_000, 1_000_000))
        header = tree / "csrc/ring/ring_plan.h"
        orig_header = header.read_text()
        header.write_text(orig_header + "\n")
        os.utime(header, (500_000, 500_000))  # revert with an older mtime must still produce a newer staged file
        with env(ROCM_HOME=td), fake_torch(hip=True):
            exts = {e.name: e for e in T.extensions(list(T.MODULES))[0]}
        mt = lambda s: (staged / s).stat().st_mtime
        assert mt("csrc/ring/ring_plan.h") > 1_000_000, "older-mtime changed header kept stale mtime"
        assert all(mt(s) > 1_000_000 for s in T.M["sources"]["ring"]), "includers of ring_plan.h not touched"
        assert all(mt(s) == 1_000_000 for s in T.M["sources"]["urtq"]), "unrelated urtq source touched"
        assert all(mt(s) == 1_000_000 for s in T.M["sources"]["native_fp"]), "unrelated native_fp source touched"
        so = Path(td) / "_ring.so"
        so.write_bytes(b"")
        os.utime(so, (2_000_000, 2_000_000))
        dep = [str(tree / d) for d in exts["pqx_ext._ring"].depends]
        for d in dep:
            os.utime(d, (1_000_000, 1_000_000))
        assert not newer_group(dep, str(so)), "fresh .so seen as stale"
        os.utime(tree / "build/hip_src/csrc/ring/ring_plan.h", (3_000_000, 3_000_000))
        assert newer_group(dep, str(so)), "a newer header in depends does not make the .so stale"
        for p in staged.rglob("*"):
            os.utime(p, (1_000_000, 1_000_000))
        header.write_text(header.read_text() + "\n")
        with env(ROCM_HOME=td), fake_torch(hip=True):
            T.extensions(["urtq"])     # a subset build consumes the staged change; other modules' includers still go stale
        assert mt("csrc/ring/ring_gpu.cu") > 1_000_000, "a subset build left another module's includer stale"
        # Deleting a mirrored header conservatively invalidates all staged sources
        extra_h = tree / "csrc/ring/temp_extra.h"
        extra_h.write_text("// extra\n")
        with env(ROCM_HOME=td), fake_torch(hip=True):
            T.extensions(["urtq"])
        for p in staged.rglob("*"):
            os.utime(p, (1_000_000, 1_000_000))
        extra_h.unlink()
        with env(ROCM_HOME=td), fake_torch(hip=True):
            T.extensions(["urtq"])
        assert all(mt(s) > 1_000_000 for s in T.M["sources"]["native_fp"]), "header deletion left sources untouched"


# ---------------------------------------------------------------- 5: build-host paths
@test
def prefix_map_rules():
    tmp = "/" + "tmp"
    pm = S.prefix_map(tmp + "/r", [tmp + "/a/b", tmp + "/a/b2", tmp + "/a/b/c", "/usr/local/cuda", "/opt/rocm",
                                   "/opt/rocm-7.1.1/include", "/", "/opt", "rel/path", tmp + "/x=y", tmp + "/x,y",
                                   tmp + "/x y", None, ""])
    assert pm == [(tmp + "/r", "/pqx-src"), (tmp + "/a/b", "/pqx-dep-0"), (tmp + "/a/b2", "/pqx-dep-1")], pm
    with tempfile.TemporaryDirectory() as td:
        real, link = Path(td) / "real", Path(td) / "link"
        real.mkdir()
        link.symlink_to(real)
        pm = dict(S.prefix_map(link, []))
        assert pm == {str(link): "/pqx-src", str(real.resolve()): "/pqx-src"}, pm
        bad_real, bad_link = Path(td) / "has space", Path(td) / "clean_link"
        bad_real.mkdir()
        bad_link.symlink_to(bad_real)
        pm = dict(S.prefix_map(bad_link, [str(bad_link)]))
        assert str(bad_real.resolve()) not in pm and str(bad_link) in pm, pm
        assert S.prefix_map(tmp + "/bad=root", []) == []
        assert S.prefix_map("/usr/local/src/pqx", []) == []
    with env(CUDA_INC_PATH=tmp + "/cinc", CUDNN_HOME=tmp + "/cudnn"):
        hp = S.host_prefixes(types.SimpleNamespace(ROCM_HOME=None, CUDA_HOME=None, CUDNN_HOME=tmp + "/cudnn2"), tmp + "/t")
        assert {tmp + "/cinc", tmp + "/cudnn", tmp + "/cudnn2"} <= set(hp), hp
    pm = S.prefix_map(tmp + "/v/src/pqx", [tmp + "/v"])     # the tree inside a dependency prefix: the tree wins (last)
    assert pm == [(tmp + "/v", "/pqx-dep-0"), (tmp + "/v/src/pqx", "/pqx-src")], pm
    assert S.prefix_map_flags(pm) == [f"-ffile-prefix-map={tmp}/v=/pqx-dep-0", f"-ffile-prefix-map={tmp}/v/src/pqx=/pqx-src"]
    assert S.prefix_map_flags(pm[:1], nvcc=True) == ["-Xcompiler", f"-ffile-prefix-map={tmp}/v=/pqx-dep-0"]


@test
def cuda_extensions_get_prefix_maps():
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "bin").mkdir()
        (Path(td) / "bin/nvcc").write_text('#!/bin/sh\necho "Cuda compilation tools, release 13.0, V13.0.88"\n')
        (Path(td) / "bin/nvcc").chmod(0o755)
        with env(TORCH_CUDA_ARCH_LIST="12.1a", PQX_EXT_COMPRESS=None), fake_torch(hip=False, cuda_home=td):
            built, build_ext = S.extensions(list(S.MODULES))
            exts = {e.name: e for e in built}
        b, keep = build_ext(), ["-Wl,-rpath-link," + td, "-L" + td, "-Wl,-rpath,/opt/other"]
        b.compiler = types.SimpleNamespace(linker_so=["gcc", "-shared", f"-Wl,-rpath,{td}/lib64", *keep],
                                           linker_so_cxx=["g++", "-shared", "-Wl,-rpath", f"-Wl,{td}/lib64"], linker_exe=None)
        b.build_extensions()
        assert b.compiler.linker_so == ["gcc", "-shared", *keep] and b.compiler.linker_so_cxx == ["g++", "-shared"], vars(b.compiler)
    want = f"-ffile-prefix-map={S.ROOT}=/pqx-src"
    for e in exts.values():
        cxx, nvcc = e.extra_compile_args["cxx"], e.extra_compile_args["nvcc"]
        assert want in cxx and nvcc[nvcc.index(want) - 1] == "-Xcompiler", e.name
        assert "-g0" in cxx and nvcc[nvcc.index("-g0") - 1] == "-Xcompiler", e.name
        assert "-Wl,-s" in e.extra_link_args, e.name
        assert f"-ffile-prefix-map={os.path.realpath(td)}=" in " ".join(cxx), "CUDA_HOME is not mapped"
    ea, eb = exts["pqx_ext._urtq"].extra_compile_args, exts["pqx_ext._ring"].extra_compile_args
    assert ea["nvcc"] is not eb["nvcc"] and ea["cxx"] is not eb["cxx"]
    assert "setup.py" in exts["pqx_ext._ring"].depends
    # Regression: a path containing "arch" (e.g. "research" or "aarch64") must not suppress -gencode flags
    real_arch_fn = None
    if importlib.util.find_spec("torch") is not None:
        from torch.utils import cpp_extension as _real_cpp
        real_arch_fn = _real_cpp._get_cuda_arch_flags
    with tempfile.TemporaryDirectory() as td:
        cuda_dir = Path(td) / "research/aarch64-cuda"
        (cuda_dir / "bin").mkdir(parents=True)
        (cuda_dir / "bin/nvcc").write_text('#!/bin/sh\necho "Cuda compilation tools, release 13.0, V13.0.88"\n')
        (cuda_dir / "bin/nvcc").chmod(0o755)
        with env(TORCH_CUDA_ARCH_LIST="8.0;12.1a", PQX_EXT_COMPRESS=None), fake_torch(
            hip=False, cuda_home=str(cuda_dir), arch_fn=real_arch_fn) as cpp:
            assert cpp._get_cuda_arch_flags([f"-ffile-prefix-map={cuda_dir}=/pqx-dep-0"]) == []
            built_a, _ = S.extensions(list(S.MODULES))
            for e in built_a:
                nv = e.extra_compile_args["nvcc"]
                assert any("-ffile-prefix-map=" in f and "arch" in f for f in nv), (e.name, nv)
                final = nv + cpp._get_cuda_arch_flags(nv)
                assert final.count("-gencode=arch=compute_80,code=sm_80") == (e.name != "pqx_ext._urtq_encode"), (e.name, final)
                assert final.count("-gencode=arch=compute_121a,code=sm_121a") == 1, (e.name, final)
            # The encoder has only the Blackwell targets of the list, and names them for its refusal of other devices
            enc = next(e for e in built_a if e.name == "pqx_ext._urtq_encode").extra_compile_args
            assert "-DPQX_URTQ_CUBIN_LIST=sm_121a" in enc["cxx"] and "-DPQX_URTQ_CUBIN_LIST=sm_121a" in enc["nvcc"], enc
        with env(TORCH_CUDA_ARCH_LIST="8.0;8.9"), fake_torch(hip=False, cuda_home=str(cuda_dir), arch_fn=real_arch_fn):
            assert refused(S.extensions, ["urtq_encode"], need="no URTQ encoder target")
            assert len(S.extensions(["urtq"])[0]) == 1
            uva, = S.extensions(["uva_gather"])[0]
            assert uva.name == "pqx_ext._uva_gather" and not uva.libraries


@test
def rocm_extensions_get_prefix_maps():
    with tempfile.TemporaryDirectory() as td:
        tree = copy_tree(Path(td) / "t")
        T = load_setup(tree)
        with env(ROCM_HOME=td), fake_torch(hip=True):
            exts = T.extensions(list(T.MODULES))[0]
        want = f"-ffile-prefix-map={tree.resolve()}=/pqx-src"
        for e in exts:
            assert want in e.extra_compile_args["cxx"] and want in e.extra_compile_args["nvcc"], e.name
            assert "-g0" in e.extra_compile_args["cxx"] and "-g0" in e.extra_compile_args["nvcc"], e.name
            assert "-Wl,-s" in e.extra_link_args, e.name
            assert "-Xcompiler" not in e.extra_compile_args["nvcc"], e.name
        oa, gr = f"{td}-offload-arch", f"{td}-gpu-rdc"
        with env(ROCM_HOME=td, PYTORCH_ROCM_ARCH="gfx1201", CPATH=f"{oa}:{gr}"), fake_torch(hip=True):
            exts_r = T.extensions(["ring"])[0]
        cxx_r, nv_r = exts_r[0].extra_compile_args["cxx"], exts_r[0].extra_compile_args["nvcc"]
        assert any("offload-arch" in f for f in cxx_r) and any("gpu-rdc" in f for f in cxx_r), cxx_r
        assert "--offload-arch=gfx1201" in nv_r and "-fno-gpu-rdc" in nv_r, nv_r
        # URTQ modules honor PYTORCH_ROCM_ARCH (default gfx1201;gfx1151), filtering out non-WMMA gfx10xx,
        # while native_fp, ring and uva_gather compile for every target in PYTORCH_ROCM_ARCH.
        with env(ROCM_HOME=td, PYTORCH_ROCM_ARCH=None), fake_torch(hip=True):
            exts_d = {e.name: e for e in T.extensions(["urtq", "urtq_encode", "ring"])[0]}
        for name, ext_obj in exts_d.items():
            nv_u = ext_obj.extra_compile_args["nvcc"]
            assert "--offload-arch=gfx1201" in nv_u and "--offload-arch=gfx1151" in nv_u, (name, nv_u)
        with env(ROCM_HOME=td, PYTORCH_ROCM_ARCH="gfx1030;gfx1100;gfx1151;gfx1201;gfx1151"), fake_torch(hip=True):
            exts_f = {e.name: e for e in T.extensions(["ring", "native_fp", "urtq", "uva_gather"])[0]}
        nv_u = exts_f["pqx_ext._urtq"].extra_compile_args["nvcc"]
        assert [f for f in nv_u if f.startswith("--offload-arch=")] == [
            "--offload-arch=gfx1100", "--offload-arch=gfx1151", "--offload-arch=gfx1201"], nv_u
        for full_name in ("pqx_ext._ring", "pqx_ext._native_fp", "pqx_ext._uva_gather"):
            nv_full = exts_f[full_name].extra_compile_args["nvcc"]
            assert "--offload-arch=gfx1030" in nv_full and "--offload-arch=gfx1201" in nv_full, (full_name, nv_full)
        with env(ROCM_HOME=td, PYTORCH_ROCM_ARCH="gfx1030"), fake_torch(hip=True):
            assert refused(T.extensions, ["urtq"], need="no URTQ wave32 WMMA target")
            assert len(T.extensions(["ring"])[0]) == 1


@test
def strip_host_rpaths_rules():
    d, o = "/" + "tmp/dep", "/opt/other"
    args = ["gcc", "-shared", f"-Wl,-rpath,{d}/lib", f"-Wl,-rpath={d}/lib", "-Wl,-rpath", f"-Wl,{d}/lib",
            "-Wl,--rpath", f"-Wl,{d}/lib", f"-Wl,--rpath={d}/lib", "-Wl,-R", f"-Wl,{d}/lib",
            f"-Wl,--enable-new-dtags,-rpath,{d}/lib", f"-R{d}/lib", "-R", f"{d}/lib", f"-Wl,-rpath-link,{d}/lib",
            f"-Wl,--rpath-link={d}/lib", f"-L{d}/lib", f"-Wl,-rpath,{o}", "-Wl,-O2", f"-Wl,-R,{d}/lib",
            f"-Wl,-R={d}/lib", f"-Wl,-R{d}/lib", f"-Wl,-rpath,{d}/lib/", f"-Wl,-rpath,{d}/sub/../lib",
            f"-Wl,-rpath,$ORIGIN:{d}/lib", f"-Wl,-rpath,{d}/lib:$ORIGIN", f"-Wl,-rpath,{d}/lib:",
            f"-Wl,-rpath,{d}/lib:{d}/lib2", f"-Wl,-rpath,$ORIGIN:{d}/lib:{o}",
            f"-R$ORIGIN:{d}/lib", "-R", f"{d}/lib:$ORIGIN",
            "-Wl,--enable-new-dtags,-rpath", f"-Wl,$ORIGIN:{d}/lib,--as-needed"]
    got = S.strip_host_rpaths(args, [d])
    assert got == ["gcc", "-shared", "-Wl,--enable-new-dtags", f"-Wl,-rpath-link,{d}/lib",
                   f"-Wl,--rpath-link={d}/lib", f"-L{d}/lib", f"-Wl,-rpath,{o}", "-Wl,-O2",
                   "-Wl,-rpath,$ORIGIN", "-Wl,-rpath,$ORIGIN", f"-Wl,-rpath,$ORIGIN:{o}",
                   "-R$ORIGIN", "-R", "$ORIGIN", "-Wl,--enable-new-dtags,-rpath,$ORIGIN,--as-needed"], got
    assert S.strip_host_rpaths([], [d]) == [] and S.strip_host_rpaths(["-Wl,-rpath"], [d]) == ["-Wl,-rpath"]
    with tempfile.TemporaryDirectory() as td:
        real, link = Path(td) / "real", Path(td) / "link"
        (real / "lib").mkdir(parents=True)
        link.symlink_to(real)
        assert S.strip_host_rpaths([f"-Wl,-rpath,{link}/lib", f"-Wl,-rpath,$ORIGIN:{link}/lib"], [str(real)]) == [
            "-Wl,-rpath,$ORIGIN"]


@test
def gcc_objects_carry_no_host_path():
    if not shutil.which("g++"):
        return "SKIP: no g++"
    with tempfile.TemporaryDirectory() as td:
        src, dep = Path(td) / "src", Path(td) / "dep"
        (dep / "include").mkdir(parents=True)
        (dep / "lib").mkdir()
        src.mkdir()
        (dep / "include/dep.h").write_text('inline const char* dep_file() { return __FILE__; }\n')
        (src / "x.cpp").write_text('#include "dep.h"\nextern "C" const char* f() { return __FILE__; }\n'
                                   'extern "C" const char* g() { return dep_file(); }\n')
        pairs = S.prefix_map(src, [str(dep)])
        prefixes = [o for o, _ in pairs]
        link_only = [f"-Wl,-rpath,{dep}/lib", f"-Wl,-rpath-link,{dep}/lib"]
        link_mix = [f"-Wl,-rpath,$ORIGIN:{dep}/lib", f"-Wl,-R{dep}/lib", f"-Wl,-rpath-link,{dep}/lib"]
        has_readelf = bool(shutil.which("readelf"))
        res = {}
        for arm, cflags, lflags in (
            ("control", [], link_only),
            ("mapped_only", S.prefix_map_flags(pairs), S.strip_host_rpaths(link_only, prefixes)),
            ("mapped_mix", S.prefix_map_flags(pairs), S.strip_host_rpaths(link_mix, prefixes)),
        ):
            obj, so = src / f"{arm}.o", src / f"{arm}.so"
            for cmd in (["g++", "-g", "-O3", "-fPIC", *cflags, "-I", str(dep / "include"), "-c", str(src / "x.cpp"),
                         "-o", str(obj)], ["g++", "-shared", "-g", str(obj), "-o", str(so), *lflags]):
                cp = subprocess.run(cmd, cwd=src, capture_output=True, text=True)
                assert cp.returncode == 0, (arm, cmd, cp.stderr[-1500:])
            blob = obj.read_bytes() + so.read_bytes()
            rp_lines = []
            if has_readelf:
                rc = subprocess.run(["readelf", "-d", str(so)], capture_output=True, text=True)
                assert rc.returncode == 0, (arm, rc.stderr)
                rp_lines = [ln for ln in rc.stdout.splitlines() if "RPATH" in ln or "RUNPATH" in ln]
            res[arm] = (str(src).encode() in blob, str(dep).encode() in blob, rp_lines)
        assert res["control"][:2] == (True, True), f"control lost the host paths: {res}"
        assert res["mapped_only"][:2] == (False, False), f"host path left: {res}"
        assert res["mapped_mix"][:2] == (False, False), f"host path left in mix: {res}"
        if not has_readelf:
            return "SKIP: readelf absent"
        assert res["control"][2] and str(dep) in "\n".join(res["control"][2]), res["control"][2]
        assert not res["mapped_only"][2], res["mapped_only"][2]
        assert len(res["mapped_mix"][2]) == 1 and "[$ORIGIN]" in res["mapped_mix"][2][0], res["mapped_mix"][2]


def _load_tool(name: str):
    spec = importlib.util.spec_from_file_location(f"pqx_tool_{name}", ROOT / "tools" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@test
def retag_wheel_rewrites_tags_metadata_record_and_checks_needed():
    import base64
    import csv
    import hashlib
    import zipfile

    rw = _load_tool("retag_wheel")
    rw.check_needed_list(
        ["libc.so.6", "libstdc++.so.6", "libtorch_cuda.so", "libcudart.so.13", "libcublas.so.13"],
        ["$ORIGIN", "$ORIGIN/../torch/lib"],
        "cuda_ok",
    )
    rw.check_needed_list(
        ["libc.so.6", "libamdhip64.so.7", "libhipblas.so.3", "libhipblaslt.so.1", "libtorch_hip.so"],
        [],
        "rocm_ok",
    )
    rw.check_needed_list(["libamdhip64.so.10", "libtorch_hip.so"], [], "rocm102_ok")
    for bad_needed, bad_rpath, needle in (
        (["libc.so.6", "libfoo_private.so.1"], [], "disallowed DT_NEEDED"),
        (["libc.so.6"], ["/opt/private/lib"], "disallowed RPATH"),
    ):
        try:
            rw.check_needed_list(bad_needed, bad_rpath, "bad")
            raise AssertionError(f"accepted {bad_needed} {bad_rpath}")
        except ValueError as exc:
            assert needle in str(exc), str(exc)

    with tempfile.TemporaryDirectory() as td:
        tp = Path(td)
        def raw_wheel(cp):
            tag = f"cp{cp}-cp{cp}-linux_x86_64"
            wheel = tp / f"pqx_ext-0.4.1-{tag}.whl"
            with zipfile.ZipFile(wheel, "w", compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr("pqx_ext/__init__.py", b'__version__ = "0.4.1"\n')
                z.writestr(f"pqx_ext/_ring.cpython-{cp}-x86_64-linux-gnu.so", b"not-an-elf")
                z.writestr("pqx_ext-0.4.1.dist-info/METADATA",
                           b"Metadata-Version: 2.4\nName: pqx-ext\nVersion: 0.4.1\nLicense-Expression: MIT\n\nBody\n")
                z.writestr("pqx_ext-0.4.1.dist-info/WHEEL",
                           f"Wheel-Version: 1.0\nGenerator: test\nRoot-Is-Purelib: false\nTag: {tag}\n")
                z.writestr("pqx_ext-0.4.1.dist-info/RECORD", b"")
            return wheel

        def check_retag(source, cp, local=None):
            wheel = rw.retag_wheel(source, manylinux="manylinux_2_39", local_version=local, check_elf=False)
            version = "0.4.1" + (f"+{local}" if local else "")
            tag = f"cp{cp}-cp{cp}-manylinux_2_39_x86_64"
            assert wheel.name == f"pqx_ext-{version}-{tag}.whl"
            assert not source.exists() and wheel.is_file()
            info = f"pqx_ext-{version}.dist-info"
            with zipfile.ZipFile(wheel) as z:
                meta = z.read(f"{info}/METADATA").decode()
                assert f"Version: {version}" in meta.splitlines() and "Body" in meta
                assert f"Tag: {tag}" in z.read(f"{info}/WHEEL").decode().splitlines()
                assert z.read(f"pqx_ext/_ring.cpython-{cp}-x86_64-linux-gnu.so") == b"not-an-elf"
                if local:
                    assert not any(n.startswith("pqx_ext-0.4.1.dist-info/") for n in z.namelist())
                rows = list(csv.reader(z.read(f"{info}/RECORD").decode().splitlines()))
                assert sorted(row[0] for row in rows) == sorted(z.namelist())
                assert [f"{info}/RECORD", "", ""] in rows
                for member, digest, size in rows:
                    if member == f"{info}/RECORD":
                        continue
                    payload = z.read(member)
                    sha = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).decode().rstrip("=")
                    assert (digest, size) == ("sha256=" + sha, str(len(payload))), member
            return wheel

        cuda = check_retag(raw_wheel(312), 312)
        check_retag(cuda, 312, "rocm714")
        for cp in (311, 312, 313, 314):
            check_retag(raw_wheel(cp), cp, "rocm102")

        # Real ELF check via g++ + readelf when available
        if shutil.which("g++") and shutil.which("readelf"):
            c_src, so_out = tp / "ok.cpp", tp / "ok.so"
            c_src.write_text('extern "C" int pqx_retag_probe(int x) { return x + 1; }\n')
            cp = subprocess.run(["g++", "-shared", "-fPIC", str(c_src), "-o", str(so_out)], capture_output=True, text=True)
            assert cp.returncode == 0, cp.stderr
            elf_whl = tp / "pqx_ext-0.4.1-cp312-cp312-linux_x86_64.whl"
            with zipfile.ZipFile(elf_whl, "w", compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr("pqx_ext/_ring.so", so_out.read_bytes())
                z.writestr("pqx_ext-0.4.1.dist-info/METADATA", b"Version: 0.4.1\n\n")
                z.writestr("pqx_ext-0.4.1.dist-info/WHEEL", b"Tag: cp312-cp312-linux_x86_64\n")
                z.writestr("pqx_ext-0.4.1.dist-info/RECORD", b"")
            checked = rw.retag_wheel(elf_whl, manylinux="manylinux_2_39", check_elf=True)
            assert checked.name == "pqx_ext-0.4.1-cp312-cp312-manylinux_2_39_x86_64.whl"


@test
def generate_pep503_disjoint_indexes():
    gp = _load_tool("generate_pep503")
    stem = "pqx_ext-0.4.1"
    suffix = "-cp312-cp312-manylinux_2_39_x86_64.whl"
    expected = {
        "cu130": [stem + ".tar.gz", stem + suffix],
        "rocm714": [stem + "+rocm714" + suffix],
        "rocm102": [stem + "+rocm102" + suffix, stem + "+rocm102-1" + suffix],
    }
    traps = ["rocm1020", "rocm102.1", "rocm10", "rocm7140", "rocm71", "rocm714.rocm102", "other"]
    names = [name for files in expected.values() for name in files]
    names += [stem + "+" + local + suffix for local in traps]
    names += ["pqx-ext-rocm102-urtq_hip_gate.json", "pqx-ext-cu130-urtq_gate.json", "gated_so.sha256"]
    hashes = {name: f"{i:064x}" for i, name in enumerate(names)}
    assert gp.wheel_local_version(stem + suffix) is None
    assert gp.wheel_local_version(stem + "+rocm102-1" + suffix) == "rocm102"
    dotted = stem + "+rocm102.1" + suffix
    assert gp.select_artifacts(hashes, "rocm102.1") == {dotted: hashes[dotted]}
    with tempfile.TemporaryDirectory() as td:
        sums = Path(td) / "SHA256SUMS"
        sums.write_text("".join(f"{digest}  {name}\n" for name, digest in hashes.items()))
        base = "https://github.com/RobTand/pqx-ext/releases/download/v0.4.1"
        for tag, files in expected.items():
            out = Path(td) / f"{tag}.html"
            args = ["--sha256sums", str(sums), "--base-url", base, "--match", tag, "--out", str(out)]
            subprocess.run([sys.executable, "-I", "-S", "-B", gp.__file__, *args], check=True)
            page = out.read_text()
            assert page.count("<a ") == len(files)
            for name in files:
                url = f"{base}/{name.replace('+', '%2B')}#sha256={hashes[name]}"
                assert f'<a href="{url}" data-requires-python="&gt;=3.10">{name}</a>' in page, name


@test
def generate_pep503_rejects_invalid_inputs():
    gp = _load_tool("generate_pep503")
    with tempfile.TemporaryDirectory() as td:
        sums, out = Path(td) / "SHA256SUMS", Path(td) / "index.html"
        name = "pqx_ext-0.4.1+rocm102-cp311-cp311-manylinux_2_39_x86_64.whl"
        valid = "A" * 64 + " *" + name + "\n"
        sums.write_text(valid)
        assert gp.parse_sha256sums(sums) == {name: "A" * 64}
        args = ["--sha256sums", str(sums), "--base-url", "https://example.org", "--out", str(out), "--match"]
        for match in ("rocm", "ROCM102", "rocm102.", "rocm.102", "rocm102x", "rocm102.*", "cu131", "", "rocm102\n"):
            assert refused(gp.main, args + [match], need="unsupported --match"), match
        assert refused(gp.main, args + ["rocm999"], need="no artifacts matched")
        sums.write_text(valid + "b" * 64 + "  " + name + "\n")
        assert refused(gp.main, args + ["rocm102"], need="duplicate filename")
        for bad in ("g" * 64 + "  bad", "f" * 63 + "  bad", "f" * 65 + "  bad", "f" * 64, "bad line", ""):
            sums.write_text(valid + bad + "\n")
            assert refused(gp.main, args + ["rocm102"], need="malformed SHA256SUMS"), bad
        stem, suffix = "pqx_ext-0.4.1", "-cp312-cp312-manylinux_2_39_x86_64.whl"
        invalid = [stem + "+" + local + suffix for local in
                   ("rocm102_1", "ROCM102", "rocm102_bad", "rocm102..1", "rocm102-x", "rocm102+other")]
        invalid += ["bad+rocm102.whl", "bad.whl", "torch-2.14.0" + suffix, stem + "+rocm102.tar.gz",
                    "other-1.0.tar.gz", "pqx_ext-invalid" + suffix, stem + "-cp312--any.whl",
                    stem + "-cp312-cp312-any+rocm102.whl", stem + "+rocm102-cp312-cp312-.whl",
                    "pqx_ext-０.4.1" + suffix, "pqx_ext-０.4.1.tar.gz"]
        for bad in invalid:
            sums.write_text(valid + "b" * 64 + "  " + bad + "\n")
            assert refused(gp.main, args + ["rocm102"], need=bad), bad
        assert not out.exists()


def main() -> int:
    skipped = 0
    for fn in TESTS:
        try:
            note = fn()
            if note and note.startswith("SKIP"):
                skipped += 1
                print(f"SKIP {fn.__name__} ({note})")
            else:
                print(f"PASS {fn.__name__}" + (f" ({note})" if note else ""))
        except Exception as exc:
            FAILED.append(fn.__name__)
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {str(exc)[:1500]}")
    passed = len(TESTS) - len(FAILED) - skipped
    print(f"{passed} passed, {skipped} skipped, {len(FAILED)} failed ({len(TESTS)} total)")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
