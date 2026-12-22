"""pqx_ext: the PQX v1.0 kernels for CUDA and ROCm (MIT).

PQX v1.0:
pqx_ext._utq         UTQ1 serving ABI v1: utq1_target, Utq1LinearPlan, Utq1MoePlan (sm_80/86/89/90/120/121a, gfx1201/1151/1100)
pqx_ext._native_fp   native FP8 E4M3 kernels, used through pqx_ext.native_fp (sm_80..sm_121a, gfx1151, gfx1201)
pqx_ext._utq_encode  the UTQ1 encoder, loaded only by pqx_ext.encode
Ring sidecars and legacy trellis formats:
pqx_ext._C           mul1_ring and n-gram sidecars, BF16 helpers; legacy GEMM/GEMV, INT8 prefill, Hadamard, reconstruct, uniform-K MoE
pqx_ext._optionb     legacy mixed-K MoE decode: OptionBMoePlan (alias MixedRateMoEPlan; dp4a + MMA, MMA emulated on ROCm)
pqx_ext._ext_rates   legacy extended half rates: ExtRatesPlan (gemv, reconstruct; mma on CUDA only)
The public names of the compiled modules, except _utq_encode, and of the native_fp facade are re-exported here."""
import torch

from . import _C, _utq, _ext_rates, _optionb, _native_fp, native_fp

__version__ = "0.3.0.dev0"

for _m in (_C, _optionb, _ext_rates, _utq):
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
    """Build facts of the compiled modules: platform, MMA support and staging depth."""
    return {"version": __version__, "C": _C.info(), "optionb": _optionb.info(), "ext_rates": _ext_rates.info(),
            "utq": _utq.info(), "native_fp": _native_fp.info()}


def recommend_moe_backend(is_mixed_k: bool) -> str:
    """The decode backend of a legacy trellis MoE layer: "optionb" for mixed per-expert K on CUDA and ROCm; for uniform K,
    "stock_coop" (exl3_moe_coop) on CUDA and "rdna_moe" on ROCm (RDNA4). Refuses a non-bool argument."""
    if not isinstance(is_mixed_k, bool):
        raise TypeError(f"recommend_moe_backend: is_mixed_k must be a bool, not {type(is_mixed_k).__name__}")
    if is_mixed_k:
        return "optionb"
    return "rdna_moe" if torch.version.hip else "stock_coop"
