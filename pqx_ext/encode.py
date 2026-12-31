"""pqx_ext.encode: the URTQ encoder of pqx_ext._urtq_encode, imported on first use (vLLM never loads it).

urtq_trellis_search(x, gain, k2, codes_out, values_out, work, *, prev=None, cut=0, affine=False, status=None)
    The canonical trellis search of every 256-slot ring (FP16 path metrics; CUDA and ROCm give the same codes).
urtq_trellis_search_workspace_bytes(tiles, k2), urtq_pack(windows, k2, out, *, status=None), urtq_codeword_table(device)

mxfp4_workspace_bytes(tiles, k4)
    Size in bytes of the contiguous 256-byte aligned U8 device workspace for MXL1.
mxfp4_search(x, gain, exponents, plane, k4, work, status=None)
    Use FP32 targets and nonnegative gains [tiles,256] in ring order and U8 exponents [tiles,16]
    in output order. Pass a device copy of pqx_ext.mxfp4_plane(scales, weights) for the full matrix.
    For each exponent e the plane stores FP32 max(1.1 * RMS(W_e) / RMS(book), 3.53125 * 2**(e-127)).
    The floor lets the cubic reach both signed E2M1 extremes. No input rotation is needed.
    For k4 in (8,10,12,13,14,15), return packed I16 [tiles,4*k4] and FP32 values [tiles,256].
    Status bit 0x1 also covers invalid exponent or stretch lookups. Validate the full CPU plane
    with Mxfp4LatticePlan before decode.

status: None, or a device I32 [1] tensor that the kernels OR violation bits into (0x1 nonfinite x or gain, 0x2 FP16
cost overflow or unreachable boundary, 0x4 invalid prev or ring, 0x8 pack overlap) without a host wait; the caller
zeroes it, and reads it once per batch before it uses or serializes the codes. A failed search tile has NaN values.
With None the call waits for its own status word and raises RuntimeError on a nonzero value."""
import importlib

__all__ = ("mxfp4_search", "mxfp4_workspace_bytes",
           "urtq_trellis_search", "urtq_trellis_search_workspace_bytes", "urtq_pack", "urtq_codeword_table",
           "urtq_trellis_search_k4", "urtq_trellis_search_workspace_bytes_k4", "urtq_pack_k4")


def __getattr__(name):
    if name in __all__:
        return getattr(importlib.import_module("pqx_ext._urtq_encode"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
