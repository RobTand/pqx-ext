"""V9 (a): the ATGQ encoder codes of two targets must be bit-identical. Usage: atgq_v9_compare.py A.npz B.npz OUT.json"""
import hashlib
import json
import sys

import numpy as np


def main() -> int:
    a, b = np.load(sys.argv[1]), np.load(sys.argv[2])
    rows = {k: {"tiles": int(a[k].shape[0]), "mismatch": int((a[k] != b[k]).sum()), "sha256": hashlib.sha256(a[k].tobytes()).hexdigest()}
            for k in sorted(a.files)}
    ok = sorted(a.files) == sorted(b.files) and all(r["mismatch"] == 0 for r in rows.values())
    open(sys.argv[3], "w").write(json.dumps({"a": sys.argv[1], "b": sys.argv[2], "rows": rows, "pass": ok}, indent=1))
    print("V9_CROSS_SILICON_PASS" if ok else "V9_CROSS_SILICON_FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
