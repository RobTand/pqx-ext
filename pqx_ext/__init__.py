"""pqx_ext: clean-room PQX v1.0 kernels for CUDA and ROCm (MIT).

Compiled extension modules:
  pqx_ext._utq         UTQ1 serving ABI v1: utq1_target, Utq1LinearPlan, Utq1MoePlan
                       (CUDA sm_80/86/89/90/120/121a; ROCm gfx1201/1151/1100)
  pqx_ext._native_fp   native FP8 E4M3 kernels, exposed via pqx_ext.native_fp
                       (CUDA sm_80..sm_121a; ROCm gfx1100/1151/1200/1201)
  pqx_ext._ring        clean-room ring embedding sidecars: n-gram hash, coalesced POSIX pread gather,
                       and GPU ring dequantization with optional Walsh-Hadamard rotation
  pqx_ext._utq_encode  UTQ1 trellis encoder, imported on demand by pqx_ext.encode

The public names of _utq, _ring, and the native_fp facade are re-exported at top level.
"""
import torch  # noqa: F401 - loads libtorch before extension modules

from . import _native_fp, _ring, _utq, native_fp

__version__ = "0.3.0"

for _m in (_utq, _ring):
    globals().update({k: v for k, v in vars(_m).items() if not k.startswith("_") and k != "info"})
for _k in (
    "NATIVE_FP_ABI_VERSION",
    "NativeFpMoePlan",
    "native_fp_capabilities",
    "native_fp_dequant",
    "native_fp_linear",
    "native_fp_linear_with_backend",
    "native_fp_linear_workspace_bytes",
    "native_fp_moe",
    "resolve_native_fmt",
):
    if hasattr(native_fp, _k):
        globals()[_k] = getattr(native_fp, _k)
del _m, _k


def info() -> dict:
    """Build facts of the compiled modules."""
    return {
        "version": __version__,
        "utq": _utq.info(),
        "native_fp": _native_fp.info(),
        "ring": _ring.info(),
    }
