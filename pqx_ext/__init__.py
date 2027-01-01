"""pqx_ext: clean-room PQX v1.0 and v1.1 kernels for CUDA and ROCm (MIT).

Compiled extension modules:
  pqx_ext._urtq         URTQ1 serving ABIs 1 and 2: urtq1_target, Urtq1LinearPlan, Urtq1MoePlan,
                       and the MXL1 plans Mxfp4LatticePlan, Mxfp4MoePlan
                       (CUDA sm_80/86/89/90/120/121a; ROCm gfx1201/1151/1100)
  pqx_ext._native_fp   native FP8 E4M3 kernels, exposed via pqx_ext.native_fp
                       (CUDA sm_80..sm_121a; ROCm gfx1100/1151/1200/1201)
  pqx_ext._ring        clean-room ring embedding sidecars: n-gram hash, coalesced POSIX pread gather,
                       and GPU ring dequantization with optional Walsh-Hadamard rotation
  pqx_ext._uva_gather   pinned host row tables with optional FP8 dequantization
  pqx_ext._urtq_encode  URTQ1 trellis encoder, imported on demand by pqx_ext.encode

The public names of _urtq, _ring, and the native_fp and uva_gather facades are re-exported at top level.
"""
import torch  # noqa: F401 - loads libtorch before extension modules

from . import _native_fp, _ring, _urtq, _uva_gather, native_fp, uva_gather

__version__ = "0.4.1"

for _m in (_urtq, _ring):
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
globals().update({k: getattr(uva_gather, k) for k in uva_gather.__all__})
del _m, _k


def info() -> dict:
    """Build facts of the compiled modules."""
    return {
        "version": __version__,
        "urtq": _urtq.info(),
        "native_fp": _native_fp.info(),
        "ring": _ring.info(),
        "uva_gather": _uva_gather.info(),
    }


def __getattr__(name):
    if name in ("urtq_trellis_search_k4", "urtq_trellis_search_workspace_bytes_k4", "urtq_pack_k4"):
        from . import encode
        return getattr(encode, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
