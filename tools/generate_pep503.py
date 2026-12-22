#!/usr/bin/env python3
"""Generate static PEP 503 Simple Repository HTML fragments for GitHub Release wheel assets."""
import argparse
import html
import sys
from pathlib import Path
from urllib.parse import quote


def parse_sha256sums(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(None, 1)
        out[name.lstrip("*").strip()] = digest
    return out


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
    ap.add_argument("--match", required=True, help="Substring filter: 'rocm' selects +rocm wheels, 'cu130' selects non-rocm wheels + sdist")
    ap.add_argument("--title", default="Links for pqx-ext")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)

    sums = parse_sha256sums(a.sha256sums)
    if a.match == "rocm":
        selected = {k: v for k, v in sums.items() if k.endswith(".whl") and "+rocm" in k}
    elif a.match == "cu130":
        selected = {k: v for k, v in sums.items() if (k.endswith(".whl") and "+rocm" not in k) or k.endswith(".tar.gz")}
    else:
        raise SystemExit(f"unsupported --match {a.match!r}")
    if not selected:
        raise SystemExit(f"no artifacts matched --match={a.match!r} in {a.sha256sums}")
    a.out.write_text(render_pep503(selected, a.base_url, a.title), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
