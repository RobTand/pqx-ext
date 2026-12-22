#!/usr/bin/env python3
"""Verify ELF DT_NEEDED / RPATH on pqx_ext wheel extensions and stamp manylinux + optional local version.

Standard library only (invokes readelf for ELF dynamic-section inspection). Does NOT run auditwheel repair,
because bundling libtorch or CUDA/ROCm runtime libraries breaks PyTorch's dynamic ABI linkage.
"""
import argparse
import base64
import csv
import hashlib
import io
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ALLOWED_NEEDED = (
    # PEP 600 / glibc / C++ runtime
    re.compile(r"^libc\.so\.6$"),
    re.compile(r"^libm\.so\.6$"),
    re.compile(r"^libdl\.so\.2$"),
    re.compile(r"^librt\.so\.1$"),
    re.compile(r"^libpthread\.so\.0$"),
    re.compile(r"^libgcc_s\.so\.1$"),
    re.compile(r"^libstdc\+\+\.so\.6$"),
    re.compile(r"^ld-linux-(?:x86-64\.so\.2|aarch64\.so\.1)$"),
    # PyTorch runtime (resolved via `import torch`)
    re.compile(r"^lib(?:torch|torch_cpu|torch_cuda|torch_hip|torch_python|c10|c10_cuda|c10_hip)\.so(?:\.\d+)*$"),
    # CUDA & ROCm runtime libraries (resolved via torch / system driver)
    re.compile(r"^lib(?:cudart|cublas|cublasLt)\.so(?:\.\d+)*$"),
    re.compile(r"^lib(?:amdhip64|hipblas|hipblaslt|rocblas|hsa-runtime64)\.so(?:\.\d+)*$"),
)

NEEDED_RX = re.compile(r"\(NEEDED\)\s+Shared library:\s+\[([^\]]+)\]")
RPATH_RX = re.compile(r"\((?:RPATH|RUNPATH)\)\s+Library (?:rpath|runpath):\s+\[([^\]]+)\]")
WHEEL_NAME_RX = re.compile(
    r"^(?P<dist>[^-]+)-(?P<ver>[^-]+)-(?P<py>[^-]+)-(?P<abi>[^-]+)-(?P<plat>[^-]+)\.whl$"
)
LOCAL_VER_RX = re.compile(r"^[a-z0-9]+(?:\.[a-z0-9]+)*$")
MANYLINUX_RX = re.compile(r"^manylinux_\d+_\d+$")


def check_needed_list(needed: list[str], rpaths: list[str], label: str) -> None:
    bad_rpath = [rp for rp in rpaths if rp and not all(e.startswith("$ORIGIN") for e in rp.split(":") if e)]
    if bad_rpath:
        raise ValueError(f"{label}: disallowed RPATH/RUNPATH entries: {bad_rpath}")
    bad = [lib for lib in needed if not any(rx.fullmatch(lib) for rx in ALLOWED_NEEDED)]
    if bad:
        raise ValueError(f"{label}: disallowed DT_NEEDED libraries: {bad}")


def inspect_elf_bytes(data: bytes, label: str) -> tuple[list[str], list[str]]:
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "mod.so"
        p.write_bytes(data)
        cp = subprocess.run(["readelf", "-d", str(p)], check=True, capture_output=True, text=True)
    needed = NEEDED_RX.findall(cp.stdout)
    rpaths = RPATH_RX.findall(cp.stdout)
    check_needed_list(needed, rpaths, label)
    return needed, rpaths


def _record_hash(payload: bytes) -> str:
    digest = base64.urlsafe_b64encode(hashlib.sha256(payload).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={digest}"


def _rewrite_metadata_version(raw: bytes, old_ver: str, new_ver: str) -> bytes:
    text = raw.decode("utf-8")
    head, sep, body = text.partition("\n\n")
    lines = head.splitlines()
    replaced = False
    for idx, line in enumerate(lines):
        if line.startswith("Version:"):
            got = line.split(":", 1)[1].strip()
            if got != old_ver:
                raise ValueError(f"METADATA Version {got!r} != wheel filename version {old_ver!r}")
            lines[idx] = f"Version: {new_ver}"
            replaced = True
            break
    if not replaced:
        raise ValueError("METADATA missing Version header")
    return ("\n".join(lines) + sep + body).encode("utf-8")


def _rewrite_wheel_tag(raw: bytes, old_tag: str, new_tag: str) -> bytes:
    text = raw.decode("utf-8")
    lines = text.splitlines()
    out = []
    seen = False
    for line in lines:
        if line.strip() == f"Tag: {old_tag}":
            out.append(f"Tag: {new_tag}")
            seen = True
        else:
            out.append(line)
    if not seen:
        raise ValueError(f"WHEEL file does not contain Tag: {old_tag}")
    return ("\n".join(out) + "\n").encode("utf-8")


def retag_wheel(
    wheel_path: Path,
    *,
    manylinux: str,
    local_version: str | None = None,
    check_elf: bool = True,
) -> Path:
    if not MANYLINUX_RX.fullmatch(manylinux):
        raise ValueError(f"invalid manylinux prefix: {manylinux!r}")
    if local_version is not None and not LOCAL_VER_RX.fullmatch(local_version):
        raise ValueError(f"invalid local version: {local_version!r}")
    m = WHEEL_NAME_RX.fullmatch(wheel_path.name)
    if not m:
        raise ValueError(f"unexpected wheel filename: {wheel_path.name!r}")
    dist, old_ver, py, abi, old_plat = m.group("dist", "ver", "py", "abi", "plat")
    if old_plat.startswith("linux_"):
        arch = old_plat.removeprefix("linux_")
    elif old_plat.startswith(f"{manylinux}_"):
        arch = old_plat.removeprefix(f"{manylinux}_")
    else:
        raise ValueError(f"expected linux_<arch> or {manylinux}_<arch> platform tag, got {old_plat!r}")
    if arch not in ("x86_64", "aarch64"):
        raise ValueError(f"unexpected Linux arch in wheel tag: {arch!r}")

    new_plat = f"{manylinux}_{arch}"
    base_ver = old_ver.split("+", 1)[0]
    new_ver = f"{base_ver}+{local_version}" if local_version else base_ver
    old_info = f"{dist}-{old_ver}.dist-info"
    new_info = f"{dist}-{new_ver}.dist-info"
    old_tag = f"{py}-{abi}-{old_plat}"
    new_tag = f"{py}-{abi}-{new_plat}"

    entries: list[tuple[zipfile.ZipInfo, bytes]] = []
    so_count = 0
    with zipfile.ZipFile(wheel_path, "r") as zin:
        for zi in zin.infolist():
            name = zi.filename
            if zi.is_dir():
                continue
            payload = zin.read(zi)
            if name.endswith(".so"):
                so_count += 1
                if check_elf:
                    inspect_elf_bytes(payload, name)
            if name == f"{old_info}/RECORD":
                continue
            if name.startswith(old_info + "/"):
                rel = name[len(old_info) + 1:]
                name = f"{new_info}/{rel}"
                if rel == "METADATA" and new_ver != old_ver:
                    payload = _rewrite_metadata_version(payload, old_ver, new_ver)
                elif rel == "WHEEL" and new_tag != old_tag:
                    payload = _rewrite_wheel_tag(payload, old_tag, new_tag)
            new_zi = zipfile.ZipInfo(name, date_time=zi.date_time)
            new_zi.compress_type = zi.compress_type
            new_zi.external_attr = zi.external_attr
            entries.append((new_zi, payload))

    if check_elf and so_count == 0:
        raise ValueError(f"{wheel_path.name}: no .so extensions found to inspect")

    record_name = f"{new_info}/RECORD"
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    for zi, payload in entries:
        writer.writerow([zi.filename, _record_hash(payload), str(len(payload))])
    writer.writerow([record_name, "", ""])
    record_bytes = buf.getvalue().encode("utf-8")

    out_path = wheel_path.with_name(f"{dist}-{new_ver}-{py}-{abi}-{new_plat}.whl")
    tmp_path = wheel_path.with_suffix(".whl.retag_tmp")
    with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zout:
        for zi, payload in entries:
            zout.writestr(zi, payload)
        rec_zi = zipfile.ZipInfo(record_name, date_time=(2026, 1, 1, 0, 0, 0))
        rec_zi.compress_type = zipfile.ZIP_DEFLATED
        rec_zi.external_attr = (0o100644 << 16)
        zout.writestr(rec_zi, record_bytes)
    if out_path != wheel_path and wheel_path.exists():
        wheel_path.unlink()
    tmp_path.replace(out_path)
    return out_path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("wheel", type=Path)
    ap.add_argument("--manylinux", default="manylinux_2_39")
    ap.add_argument("--local-version", default=None)
    ap.add_argument("--skip-elf-check", action="store_true")
    a = ap.parse_args(argv)
    out = retag_wheel(
        a.wheel,
        manylinux=a.manylinux,
        local_version=a.local_version,
        check_elf=not a.skip_elf_check,
    )
    print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
