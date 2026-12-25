"""V9 (a): the URTQ encoder codes of the two targets must be bit-identical.
Usage: urtq_v9_compare.py CUDA_ORACLE.json CUDA.npz ROCM_ORACLE.json ROCM.npz OUT.json
Each oracle JSON is the V9x result of one target (its target name, input digests and code digests). The comparison
requires the two targets sm_121a and gfx1201, the 28 arrays (14 rates, each plain [4096, 256] and cut-64 [512, 256],
uint16), equal input digests, code digests that match the arrays, and equal bytes per array."""
import hashlib
import json
import sys

import numpy as np

RATES = (2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)
SHAPES = {**{f"k2_{k}": (4096, 256) for k in RATES}, **{f"k2_{k}_cut64": (512, 256) for k in RATES}}


def side(oracle_json: str, npz: str, want_target: str) -> tuple:
    v9x = json.load(open(oracle_json))["tests"]["V9x"]
    a = np.load(npz)
    errors = []
    if v9x.get("target") != want_target or not v9x.get("pass"):
        errors.append(f"{oracle_json}: target {v9x.get('target')} (want {want_target}), V9x pass {v9x.get('pass')}")
    if sorted(a.files) != sorted(SHAPES):
        errors.append(f"{npz}: arrays {sorted(a.files)}")
    for k, shape in SHAPES.items():
        if k in a.files and (a[k].shape != shape or a[k].dtype != np.uint16):
            errors.append(f"{npz}: {k} is {a[k].dtype} {a[k].shape}")
        elif k in a.files and hashlib.sha256(a[k].tobytes()).hexdigest() != v9x.get("codes_sha256", {}).get(k):
            errors.append(f"{npz}: {k} differs from the digest of its oracle run")
    return a, v9x, errors


def main() -> int:
    a, ja, ea = side(sys.argv[1], sys.argv[2], "sm_121a")
    b, jb, eb = side(sys.argv[3], sys.argv[4], "gfx1201")
    errors = ea + eb
    if ja.get("inputs_sha256") != jb.get("inputs_sha256") or len(ja.get("inputs_sha256", {})) != len(RATES):
        errors.append("the input digests of the two targets differ or are incomplete")
    rows = {}
    for k in SHAPES:
        if k in a.files and k in b.files and a[k].shape == b[k].shape == SHAPES[k]:
            rows[k] = {"rings": int(a[k].shape[0]), "bytes_equal": a[k].tobytes() == b[k].tobytes(),
                       "mismatch": int((a[k] != b[k]).sum()), "sha256": hashlib.sha256(a[k].tobytes()).hexdigest()}
            if not rows[k]["bytes_equal"]:
                errors.append(f"{k}: {rows[k]['mismatch']} codes differ")
        else:
            errors.append(f"{k}: missing or misshaped on a target")
    ok = not errors
    open(sys.argv[5], "w").write(json.dumps({"cuda": sys.argv[1:3], "rocm": sys.argv[3:5], "rows": rows, "errors": errors,
                                             "rings": sum(r["rings"] for r in rows.values()), "pass": ok}, indent=1))
    print("V9_CROSS_SILICON_PASS" if ok else "V9_CROSS_SILICON_FAIL " + "; ".join(errors[:10]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
