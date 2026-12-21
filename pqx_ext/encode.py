"""pqx_ext.encode: the ATGQ encoder of pqx_ext._atgq_encode, imported on first use (vLLM never loads it).

atgq_trellis_search(x, gain, k2, codes_out, values_out, work, *, prev=None, cut=0, affine=False)
    The canonical trellis search of every 256-slot ring (FP16 path metrics; CUDA and ROCm give the same codes).
atgq_trellis_search_workspace_bytes(tiles, k2), atgq_pack(windows, k2, out), atgq_codeword_table(device)"""
import importlib

__all__ = ("atgq_trellis_search", "atgq_trellis_search_workspace_bytes", "atgq_pack", "atgq_codeword_table")


def __getattr__(name):
    if name in __all__:
        return getattr(importlib.import_module("pqx_ext._atgq_encode"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
