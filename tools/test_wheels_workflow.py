#!/usr/bin/env python3
"""Rules of .github/workflows/wheels.yml and cpu.yml (not part of the package). Standard library and PyYAML; no
network, docker or GPU. Run with `python -I -B tools/test_wheels_workflow.py [--root TREE]` (TREE: another checkout,
e.g. an older commit). The tests read the real YAML and derive their expected values from setup.py, manifest.json and
tools/ptxas_gate.py of TREE. Exit 0 when every test passes, 1 when one fails."""
import argparse
import ast
import json
import re
import sys
from pathlib import Path

import yaml   # required: a missing PyYAML is an error, never a skip

ROOT = Path(__file__).resolve().parent.parent
WF = {}
SHA_PIN = re.compile(r"[\w.-]+/[\w./-]+\x40[0-9a-f]{40}")
PIPEFAIL = re.compile(r"^set -(euo pipefail|o pipefail)$", re.M)
HEREDOC = re.compile(r"<<'(\w+)'\n(.*?)\n\1$", re.S | re.M)
BUILD = re.compile(r"setup\.py (build_ext|bdist_wheel)")


def jobs(name):
    return WF[name].get("jobs") or {}


def steps(job):
    return job.get("steps") or []


def runs(name):
    """(job name, step, run script) of every run: step of a workflow."""
    return [(j, s, s["run"]) for j, job in jobs(name).items() for s in steps(job) if "run" in s]


def on(name):
    doc = WF[name]
    return doc.get("on", doc.get(True)) or {}


def build_jobs():
    out = {j: job for j, job in jobs("wheels.yml").items() if any(BUILD.search(s.get("run", "")) for s in steps(job))}
    assert out, "wheels.yml has no job that runs setup.py build_ext or bdist_wheel"
    return out


def gh_eval(expr, ctx):
    """Value of a GitHub Actions expression in the subset these workflows use: literals, context paths, !, ==, !=,
    && and || (both return an operand, as GitHub does) and fromJSON. Any other token is refused."""
    m = re.fullmatch(r"\s*\$\{\{(.*)\}\}\s*", expr, re.S)
    if not m:
        return expr
    tok = re.compile(r"\s*(?:(&&|\|\||==|!=|!|\(|\)|,)|'((?:[^']|'')*)'|(true|false|null)\b|(\d+)|([A-Za-z_][\w-]*(?:\.[\w-]+)*))")
    src, pos, body = [], 0, m.group(1).strip()
    while pos < len(body):
        t = tok.match(body, pos)
        assert t and t.end() > pos, f"unsupported expression token at {body[pos:]!r}"
        op, s, lit, num, path = t.groups()
        src.append({"&&": " and ", "||": " or ", "!": " not "}.get(op, op) if op else repr(s.replace("''", "'"))
                   if s is not None else {"true": "True", "false": "False", "null": "None"}[lit] if lit else num
                   if num else "fromJSON" if path == "fromJSON" else f"ctx({path!r})")
        pos = t.end()

    def lookup(path):
        v = ctx
        for part in path.split("."):
            v = v.get(part) if isinstance(v, dict) else None
        return v
    return eval("".join(src), {"__builtins__": {}}, {"fromJSON": json.loads, "ctx": lookup})


def dispatch_defaults():
    inputs = (on("wheels.yml").get("workflow_dispatch") or {}).get("inputs") or {}
    return {k: v.get("default") for k, v in inputs.items()}


def setup_tree():
    return ast.parse((ROOT / "setup.py").read_text(encoding="utf-8"))


def setup_cuda_arch_list(nvcc):
    """The TORCH_CUDA_ARCH_LIST default of setup.py for nvcc version nvcc, evaluated from its own expression."""
    for node in ast.walk(setup_tree()):
        if (isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "setdefault" and node.args
                and isinstance(node.args[0], ast.Constant) and node.args[0].value == "TORCH_CUDA_ARCH_LIST"):
            return eval(compile(ast.Expression(node.args[1]), "setup.py", "eval"), {"__builtins__": {}}, {"v": nvcc})
    raise AssertionError("setup.py sets no TORCH_CUDA_ARCH_LIST default")


def setup_rocm_regex():
    fn = next(n for n in ast.walk(setup_tree()) if isinstance(n, ast.FunctionDef) and n.name == "rocm_arches")
    return next(c.args[0].value for c in ast.walk(fn) if isinstance(c, ast.Call) and getattr(c.func, "attr", "") == "fullmatch")


def arch_check(job_name):
    """(regex, shell default) of the arch-list validation step of a job."""
    for _, s, run in runs("wheels.yml"):
        if s in steps(jobs("wheels.yml")[job_name]) and "ARCH_INPUT:-" in run:
            regex = re.search(r"^re='([^']*)'$", run, re.M)
            default = re.search(r'"\$\{ARCH_INPUT:-([^}]*)\}"', run)
            assert regex and default, f"{job_name}: arch validation without re='...' or ARCH_INPUT default"
            return regex.group(1), default.group(1)
    raise AssertionError(f"{job_name}: no arch validation step")


# ---------------------------------------------------------------- workflow-wide rules
def test_triggers():
    trig = on("wheels.yml")
    assert set(trig) == {"workflow_dispatch", "push"} and trig["push"] == {"tags": ["v*"]}, f"wheels.yml triggers {trig}"
    rtrig = on("release.yml")
    assert rtrig == {"push": {"tags": ["v*"]}}, f"release.yml triggers {rtrig}"
    for name in WF:
        assert "pull_request_target" not in on(name), f"{name}: pull_request_target"


def test_permissions_and_timeouts():
    release_perms = {
        "publish": {"id-token": "write"},
        "github-release": {"contents": "write"},
    }
    for name in WF:
        assert WF[name].get("permissions") == {}, f"{name}: top-level permissions must be {{}}"
        for j, job in jobs(name).items():
            want = release_perms.get(j, {"contents": "read"}) if name == "release.yml" else {"contents": "read"}
            assert job.get("permissions") == want, f"{name}: job {j} permissions {job.get('permissions')} != {want}"
            if name == "release.yml" and j in release_perms:
                assert job.get("if") == "github.repository == 'RobTand/pqx-ext'", f"{name}: {j} missing repo guard"
            t = job.get("timeout-minutes")
            assert isinstance(t, int) and t > 0, f"{name}: job {j} timeout-minutes {t!r}"


def test_concurrency():
    for name in WF:
        assert WF[name].get("concurrency", {}).get("group"), f"{name}: no concurrency group"
    for name in ("wheels.yml", "release.yml"):
        c = WF[name].get("concurrency", {})
        assert c.get("cancel-in-progress") is False, f"{name}: cancel-in-progress must be false, got {c.get('cancel-in-progress')!r}"
        assert "github.ref" in c.get("group", ""), f"{name}: concurrency group {c.get('group')!r} is not per ref"


def test_actions_pinned_and_checkout():
    for name in WF:
        for j, job in jobs(name).items():
            for s in steps(job):
                u = s.get("uses")
                if u is None:
                    continue
                assert SHA_PIN.fullmatch(u), f"{name}: {j} uses an unpinned action {u!r}"
                if u.startswith("actions/checkout"):
                    assert (s.get("with") or {}).get("persist-credentials") is False, f"{name}: {j} checkout keeps credentials"


def test_no_expression_in_run():
    bad = [f"{n}: {j}/{s.get('name')}" for n in WF for j, s, r in runs(n) if "${{" in r]
    assert not bad, f"expression inside run: {bad}"


# ---------------------------------------------------------------- wheels.yml: P0 and P1 of the dispatch audit
def test_builds_run_in_docker_after_disk_cleanup():
    """P0: a job-level container is pulled before the first step, so the build runs in docker run after host cleanup."""
    bad = []
    for j, job in build_jobs().items():
        if "container" in job:
            bad.append(f"{j}: job-level container {job['container']}")
        image = (job.get("env") or {}).get("IMAGE", "")
        if not image or image.endswith("-complete") or "${{" in image:
            bad.append(f"{j}: env IMAGE {image!r} is not one minimal image")
        st = steps(job)
        names = [s.get("run", "") for s in st]
        docker = [i for i, r in enumerate(names) if "docker run" in r]
        clean = [i for i, r in enumerate(names) if "df -h" in r and "rm -rf" in r and "docker run" not in r]
        python = [i for i, s in enumerate(st) if str(s.get("uses", "")).startswith("actions/setup-python")]
        if len(docker) != 1:
            bad.append(f"{j}: {len(docker)} docker run steps, not 1")
            continue
        if not clean or clean[0] > min(docker + python):
            bad.append(f"{j}: no host disk cleanup before setup-python and docker run")
        run = names[docker[0]]
        if '"$IMAGE"' not in run or not re.search(r"docker run -i\b", run):
            bad.append(f"{j}: docker run must take stdin (-i) and the image from env IMAGE")
        cache = "/opt/hostedtoolcache/Python/"
        if any(cache.startswith(d.rstrip("/") + "/") for i in clean for d in re.findall(r"(?<=\s)/[\w./-]+", names[i])):
            bad.append(f"{j}: the cleanup deletes the Python tool cache")
        inner = HEREDOC.search(run)
        if not inner:
            bad.append(f"{j}: docker run without a quoted heredoc script")
            continue
        script = inner.group(2)
        if not script.startswith("set -euo pipefail\n"):
            bad.append(f"{j}: the docker script does not start with set -euo pipefail")
        if "rm -rf var/lib/apt/lists/*" not in script or "g++" not in script:
            bad.append(f"{j}: the docker script must install g++ and delete the apt lists")
        if not BUILD.search(script):
            bad.append(f"{j}: setup.py runs outside docker run")
        if '"$PY_VERSION"' not in script or not re.search(r"\$pythonLocation:\$pythonLocation:ro", run):
            bad.append(f"{j}: the docker script does not check the Python version of the matrix")
        after = run[inner.end():]
        if "pqx_ext-*.whl" not in after or "sha256sum --check" not in after:
            bad.append(f"{j}: no host check of one wheel and of SHA256SUMS after docker run")
    assert not bad, bad


def test_arm64_guard():
    """A private repository schedules the aarch64 leg only when a dispatch sets include_arm64; a public one always."""
    job = jobs("wheels.yml").get("cuda-wheels") or {}
    matrix = (job.get("strategy") or {}).get("matrix") or {}
    defaults = dispatch_defaults()
    cases = {  # name: (event, private, inputs, aarch64 expected)
        "tag push, private": ("push", True, {}, False),
        "default dispatch, private": ("workflow_dispatch", True, defaults, False),
        "include_arm64 dispatch, private": ("workflow_dispatch", True, dict(defaults, include_arm64=True), True),
        "tag push, public": ("push", False, {}, True),
        "default dispatch, public": ("workflow_dispatch", False, defaults, True),
    }
    bad = []
    for case, (event, private, inputs, want) in cases.items():
        ctx = {"github": {"event_name": event, "event": {"repository": {"private": private}}}, "inputs": inputs}
        legs = gh_eval(matrix.get("arch"), ctx) if isinstance(matrix.get("arch"), str) else matrix.get("arch")
        hosts = [gh_eval(job.get("runs-on", ""), dict(ctx, matrix={"arch": leg})) for leg in legs or []]
        expected_hosts = ["ubuntu-24.04", "ubuntu-24.04-arm"] if want else ["ubuntu-24.04"]
        if hosts != expected_hosts:
            bad.append(f"{case}: runners {hosts}")
    inp = ((on("wheels.yml").get("workflow_dispatch") or {}).get("inputs") or {}).get("include_arm64") or {}
    bad += [] if inp.get("type") == "boolean" and inp.get("default") is False else [f"include_arm64 input {inp}"]
    bad += [] if "matrix." not in str(job.get("if", "")) else ["a job-level if cannot read matrix"]
    assert not bad, f"aarch64 scheduling: {bad}"


def test_pipefail():
    """P1: a multi-command script starts with set -euo pipefail; a pipe through tee never hides a build failure."""
    bad = []
    for name in WF:
        for j, s, run in runs(name):
            if "\n" in run.strip() and not run.startswith("set -euo pipefail\n"):
                bad.append(f"{name}: {j}/{s.get('name')}: no set -euo pipefail")
            if "|| true" in run:
                bad.append(f"{name}: {j}/{s.get('name')}: || true")
            for script in [run] + [m.group(2) for m in HEREDOC.finditer(run)]:
                if re.search(r"\btee\b|build_ext", script) and not PIPEFAIL.search(script):
                    bad.append(f"{name}: {j}/{s.get('name')}: tee or build_ext without pipefail")
    assert not bad, bad


def test_arch_regexes():
    """P1: the arch lists are refused unless every CUDA arch has a dot and every ROCm arch is wave32 RDNA."""
    cuda, _ = arch_check("cuda-wheels")
    rocm, _ = arch_check("rocm-wheels")
    controls = {
        cuda: ({"8.0;8.6;8.9;9.0;10.0;12.0;12.1a", "9.0a+PTX", "12.1a", "8.0+PTX;12.0"},
               {"80", "8.0;80", "", "8.0;", ";8.0", "8.0;;8.6", "8.0;rm -rf /", ";rm -rf /", "8.0 8.6", "8.0\n",
                "sm_80", "8.0+ptx", "10.0f", "8.0;10.0f"}),
        rocm: ({"gfx1100;gfx1151;gfx1200;gfx1201", "gfx1030", "gfx1201"},
               {"gfx90a", "gfx942", "gfx1100;gfx90a", "", "gfx1100;", "gfx1100;rm -rf /", ";rm -rf /", "gfx1300", "gfx1100\n"}),
    }
    bad = []
    for rx, (good, evil) in controls.items():
        bad += [f"{rx} refuses {g!r}" for g in good if not re.fullmatch(rx, g)]
        bad += [f"{rx} accepts {e!r}" for e in evil if re.fullmatch(rx, e)]
    setup_rx = setup_rocm_regex()
    bad += [f"setup.py refuses {g!r}" for g in controls[rocm][0] for a in g.split(";") if not re.fullmatch(setup_rx, a)]
    assert not bad, bad


def test_arch_defaults_match_setup():
    """P1: the CUDA default (dispatch input and tag push fallback) is the setup.py list of the image's nvcc."""
    job = jobs("wheels.yml").get("cuda-wheels", {})
    container = job.get("container")
    image = (job.get("env") or {}).get("IMAGE") or (container.get("image") if isinstance(container, dict) else container) or ""
    m = re.fullmatch(r"nvidia/cuda:(\d+)\.(\d+)\.\d+-devel-ubuntu[\d.]+", image)
    assert m, f"cuda-wheels env IMAGE {image!r} names no CUDA version"
    want = setup_cuda_arch_list((int(m.group(1)), int(m.group(2))))
    d = dispatch_defaults()
    cuda_rx, cuda_fallback = arch_check("cuda-wheels")
    rocm_rx, rocm_fallback = arch_check("rocm-wheels")
    got = {"cuda_arch_list input": d.get("cuda_arch_list"), "cuda fallback": cuda_fallback}
    bad = [f"{k} {v!r} != setup.py {want!r}" for k, v in got.items() if v != want]
    bad += [] if d.get("rocm_arch_list") == rocm_fallback else [f"rocm input {d.get('rocm_arch_list')!r} != fallback {rocm_fallback!r}"]
    bad += [] if re.fullmatch(cuda_rx, want) and re.fullmatch(rocm_rx, rocm_fallback) else ["a default fails its own regex"]
    assert not bad, bad


def test_pip_no_cache_and_torch_bounded():
    bad = []
    for name in WF:
        for j, s, run in runs(name):
            for line in run.splitlines():
                if "pip install" in line and "--no-cache-dir" not in line:
                    bad.append(f"{name}: {j}/{s.get('name')}: pip install without --no-cache-dir")
                if "pip install" in line and re.search(r"(^|\s)['\"]?torch\b(?![>=<])", line):
                    bad.append(f"{name}: {j}/{s.get('name')}: unbounded torch")
    for j, job in build_jobs().items():
        spec = (job.get("env") or {}).get("TORCH_SPEC", "")
        if not re.fullmatch(r"torch>=\d+\.\d+,<\d+\.\d+", spec):
            bad.append(f"{j}: TORCH_SPEC {spec!r} is not torch>=A,<B")
        elif tuple(map(int, re.findall(r"\d+", spec)[:2])) >= tuple(map(int, re.findall(r"\d+", spec)[2:])):
            bad.append(f"{j}: empty TORCH_SPEC range {spec!r}")
        if not any('"$TORCH_SPEC"' in r and "--index-url" in r for r in (s.get("run", "") for s in steps(job))):
            bad.append(f"{j}: pip does not install the quoted \"$TORCH_SPEC\" from an index URL")
    assert not bad, bad


def test_sha256sums_locale():
    bad, seen = [], 0
    for name in WF:
        for j, s, run in runs(name):
            for line in run.splitlines():
                if re.search(r"sha256sum\s+--\s+\*", line):
                    seen += 1
                    if not re.search(r"\bLC_ALL=C\b.*\bsha256sum\b", line):
                        bad.append(f"{name}: {j}/{s.get('name')}: SHA256SUMS without LC_ALL=C")
    assert seen >= len(build_jobs()), f"{seen} SHA256SUMS lines for {len(build_jobs())} build jobs"
    assert not bad, bad


def test_gates_and_audits():
    """The tree, workflow, gate and wheel audits stay in every build job, the tree audit before the build. Each job gates
    all four clean-room modules by the exact rosters of tools/kernel_rosters.json, hashes every gated .so into
    gated_so.sha256 for the wheel audit and requires every gate report: CUDA ptxas gates of all four modules, ROCm HIP
    gates of the two URTQ modules across every compiled URTQ RDNA3/3.5/4 arch and of native_fp and ring on PYTORCH_ROCM_ARCH."""
    rosters = json.loads((ROOT / "tools/kernel_rosters.json").read_text(encoding="utf-8"))
    want = {"cuda": ("ptxas_gate.py", ["urtq", "urtq_encode", "native_fp", "ring"], "_gate.json"),
            "rocm": ("hip_resource_gate.py", ["urtq", "urtq_encode", "native_fp", "ring"], "_hip_gate.json")}
    bad, kinds = [], []
    for j, job in build_jobs().items():
        rs = [s.get("run", "") for s in steps(job)]
        build = next(i for i, r in enumerate(rs) if BUILD.search(r))
        pre, post = " ".join(rs[:build]), re.sub(r"\\\n\s*", " ", "\n".join(rs[build:]))
        if "tools/audit_repo.py --check-git --strict-clean --check-workflows" not in pre:
            bad.append(f"{j}: no tree and workflow audit before the build")
        if "tools/test_wheels_workflow.py" not in pre:
            bad.append(f"{j}: tools/test_wheels_workflow.py does not run before the build")
        kind = "cuda" if "nvidia/cuda" in (job.get("env") or {}).get("IMAGE", "") else "rocm"
        kinds.append(kind)
        tool, mods, suffix = want[kind]
        loop = re.search(r"for m in ([a-z_ ]+); do[^\n]*\n\s*so=\$\(one build/lib\*/pqx_ext/_\$\{m\}\.\*so\)\n"
                         r"(?:\s*arch=[^\n]*\n)?\s*python -I -B "
                         rf"tools/{re.escape(tool)} [^\n]*--roster \"\$m\"[^\n]*--out \"/out/dist/\$\{{m\}}{re.escape(suffix)}\"\n"
                         r"\s*sha256sum \"\$so\" >> /out/gated_so\.sha256\n\s*done", post)
        if not loop or loop.group(1).split() != mods or not all(m in rosters for m in mods):
            bad.append(f"{j}: no {tool} roster loop over {mods} that hashes each gated .so")
        if kind == "cuda" and not ("setup.urtq_encode_cuda_arches" in post and '[[ "$m" == "urtq_encode" ]] && arch="$ENC_ARCH_LIST"' in post
                                   and re.search(r'ptxas_gate\.py [^\n]*--expected-arch "\$arch" ', post)):
            bad.append(f"{j}: the encoder gate does not use setup.urtq_encode_cuda_arches")
        if kind == "rocm":
            if "setup.urtq_rocm_arches" not in post:
                bad.append(f"{j}: URTQ_ARCH_LIST is not derived from setup.urtq_rocm_arches")
            if not ('arch="$URTQ_ARCH_LIST"' in post
                    and '[[ "$m" == "native_fp" || "$m" == "ring" ]] && arch="$PYTORCH_ROCM_ARCH"' in post
                    and re.search(r'hip_resource_gate\.py [^\n]*--expected-arch "\$arch" ', post)):
                bad.append(f"{j}: the HIP gate does not cover every compiled URTQ arch and PYTORCH_ROCM_ARCH (native_fp, ring)")
        if not re.search(r"tools/audit_repo\.py --wheel \"\$wheel\" --gated-so /out/gated_so\.sha256", post):
            bad.append(f"{j}: the wheel is not audited against the gated .so digests")
        need = re.search(r"for f in ([^;\n]+); do\s+test -s \"\$DIST_DIR/\$f\"", post)
        if not need or set(need.group(1).split()) != {f"{m}{suffix}" for m in mods} | {"gated_so.sha256"}:
            bad.append(f"{j}: the job does not require every gate report and gated_so.sha256")
    assert sorted(set(kinds)) == ["cuda", "rocm"], kinds
    assert not bad, bad


# ---------------------------------------------------------------- cpu.yml
def test_cpu_csrc_count_from_manifest():
    files = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))["files"]
    assert sum(k.startswith("csrc/") for k in files) > 0, "manifest.json lists no csrc file"
    unpack = [r for _, s, r in runs("cpu.yml") if "find " in r and "csrc" in r]
    assert len(unpack) == 1, f"{len(unpack)} cpu.yml steps count csrc files"
    assert not re.search(r"-eq\s+\d", unpack[0]), "cpu.yml compares the csrc file count with a literal"
    assert "manifest.json" in unpack[0] and re.search(r'test "\$expected" -gt 0', unpack[0]), "count not derived from manifest.json"
    assert any("tools/test_wheels_workflow.py" in r for _, _, r in runs("cpu.yml")), "cpu.yml does not run this test"


def main() -> int:
    global ROOT
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=ROOT, help="tree to test (default: this checkout)")
    ROOT = ap.parse_args().root.resolve()
    for name in ("wheels.yml", "cpu.yml", "release.yml"):
        WF[name] = yaml.safe_load((ROOT / ".github/workflows" / name).read_text(encoding="utf-8"))
    tests, failed = [f for n, f in globals().items() if n.startswith("test_")], []
    for fn in tests:
        try:
            fn()
            print(f"PASS {fn.__name__}")
        except Exception as exc:
            failed.append(fn.__name__)
            print(f"FAIL {fn.__name__}: {type(exc).__name__}: {str(exc)[:1500]}")
    print(f"{len(tests) - len(failed)} passed, {len(failed)} failed ({len(tests)} total)")
    print("WHEELS_WORKFLOW_FAIL" if failed else "WHEELS_WORKFLOW_PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
