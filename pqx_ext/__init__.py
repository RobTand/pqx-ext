"""pqx_ext: standalone EXL3 inference kernels for CUDA and ROCm (MIT).

pqx_ext._C          dense GEMM/GEMV, INT8 prefill, Hadamard, reconstruct, mul1_ring/ngram, uniform-K MoE
pqx_ext._optionb    OptionBMoePlan (alias MixedRateMoEPlan): mixed-K MoE decode (dp4a + MMA; MMA emulated on ROCm)
pqx_ext._ext_rates  ExtRatesPlan: extended half rates (gemv, reconstruct; mma on CUDA only)
pqx_ext._atgq       ATGQ1 serving ABI v1: ATGQ1_ABI_VERSION, atgq1_target, Atgq1LinearPlan (sm_121a and gfx1201)
The public names of the four modules are re-exported here."""
import torch

from . import _C, _atgq, _ext_rates, _optionb

__version__ = "0.3.0.dev0"

for _m in (_C, _optionb, _ext_rates, _atgq):
    globals().update({k: v for k, v in vars(_m).items() if not k.startswith("_") and k != "info"})
del _m


def info() -> dict:
    """Build facts of the compiled modules: platform, MMA support and staging depth."""
    return {"version": __version__, "C": _C.info(), "optionb": _optionb.info(), "ext_rates": _ext_rates.info(),
            "atgq": _atgq.info()}


def recommend_moe_backend(is_mixed_k: bool) -> str:
    """The MoE decode backend for a layer: "optionb" for mixed per-expert K on CUDA and ROCm; for uniform K,
    "stock_coop" (exl3_moe_coop) on CUDA and "rdna_moe" on ROCm (RDNA4). Refuses a non-bool argument."""
    if not isinstance(is_mixed_k, bool):
        raise TypeError(f"recommend_moe_backend: is_mixed_k must be a bool, not {type(is_mixed_k).__name__}")
    if is_mixed_k:
        return "optionb"
    return "rdna_moe" if torch.version.hip else "stock_coop"
