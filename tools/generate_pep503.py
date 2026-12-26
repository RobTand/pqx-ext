#!/usr/bin/env python3
"""Generate static PEP 503 Simple Repository HTML fragments for GitHub Release wheel assets."""
import argparse
import html
import re
import sys
from pathlib import Path
from urllib.parse import quote

PUBLIC_VER = r"(?:\d+!)?\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?"
WHEEL_RX = re.compile(
    rf"pqx_ext-{PUBLIC_VER}(?:\+(?P<local>[a-z0-9]+(?:\.[a-z0-9]+)*))?"
    r"(?:-\d[a-zA-Z0-9_.]*)?(?:-[a-zA-Z0-9_]+(?:\.[a-zA-Z0-9_]+)*){3}\.whl$", re.ASCII)
SDIST_RX = re.compile(rf"pqx_ext-{PUBLIC_VER}\.tar\.gz$", re.ASCII)


def parse_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        entry = re.fullmatch(r"([0-9a-fA-F]{64}) [ *]([^\s*/\\]+)", line)
        if not entry:
            raise SystemExit(f"{path}:{number}: malformed SHA256SUMS entry")
        digest, name = entry.groups()
        if name in out:
            raise SystemExit(f"{path}:{number}: duplicate filename {name!r}")
        out[name] = digest
    return out


def wheel_local_version(name: str) -> str | None:
    """Return the literal local identifier, or None for a valid public wheel."""
    wheel = WHEEL_RX.fullmatch(name)
    if not wheel:
        raise ValueError(f"invalid wheel filename {name!r}")
    return wheel["local"]


def select_artifacts(sums: dict[str, str], match: str) -> dict[str, str]:
    if match != "cu130" and not re.fullmatch(r"rocm[0-9]+(?:\.[0-9]+)*", match):
        raise SystemExit(f"unsupported --match {match!r}")
    wanted = None if match == "cu130" else match
    selected = {}
    for name, digest in sums.items():
        if name.endswith(".whl"):
            try:
                local = wheel_local_version(name)
            except ValueError as exc:
                raise SystemExit(str(exc)) from exc
        elif name.endswith(".tar.gz"):
            if not SDIST_RX.fullmatch(name):
                raise SystemExit(f"invalid sdist filename {name!r}")
            local = None
        else:
            continue
        if local == wanted:
            selected[name] = digest
    if not selected:
        raise SystemExit(f"no artifacts matched --match={match!r}")
    return selected


def render_pep503(files: dict[str, str], base_url: str, title: str, requires_python: str = ">=3.10") -> str:
    base = base_url.rstrip("/")
    lines = [
        "<!DOCTYPE html>",
        "<html>",
        "<head>",
        '  <meta name="pypi:repository-version" content="1.0">',
        f"  <title>{html.escape(title)}</title>",
        "</head>",
        "<body>",
        f"  <h1>{html.escape(title)}</h1>",
    ]
    for name in sorted(files):
        digest = files[name]
        href = f"{base}/{quote(name, safe='')}#sha256={digest}"
        lines.append(
            f'  <a href="{html.escape(href, quote=True)}" '
            f'data-requires-python="{html.escape(requires_python, quote=True)}">{html.escape(name)}</a><br>'
        )
    lines += ["</body>", "</html>", ""]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sha256sums", type=Path, required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--match", required=True, help="cu130 or an exact ROCm local version such as rocm102")
    ap.add_argument("--title", default="Links for pqx-ext")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    selected = select_artifacts(parse_sha256sums(a.sha256sums), a.match)
    a.out.write_text(render_pep503(selected, a.base_url, a.title), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
