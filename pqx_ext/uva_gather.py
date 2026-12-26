# SPDX-License-Identifier: MIT
"""Gather rows from immutable pinned host tables on a discrete CUDA or HIP GPU.

Keep the plan and its buffers alive through the last graph replay. Stop replays
before close(). Use close(False) only after fencing all readers yourself.
"""
import torch

from ._uva_gather import (
    CODEC_FP8_E8M0, CODEC_FP8_ROWSCALE, CODEC_RAW16, OOB_SENTINEL_MINUS1, OOB_ZERO_MASK,
    UVA_GATHER_ABI_VERSION, UvaRowTablePlan, uva_device_capabilities as _capabilities,
)

__all__ = (
    "UVA_GATHER_ABI_VERSION", "OOB_ZERO_MASK", "OOB_SENTINEL_MINUS1",
    "CODEC_RAW16", "CODEC_FP8_E8M0", "CODEC_FP8_ROWSCALE", "UvaRowTablePlan",
    "uva_device_capabilities", "validate_discrete_uva_topology", "uva_embed_gather_fwd",
    "uva_fp8_e8m0_gather_dequant_fwd", "uva_fp8_rowscale_gather_dequant_fwd",
)


def uva_device_capabilities(device=None):
    if device is not None and not isinstance(device, int):
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("UVA needs a CUDA or HIP device")
        device = device.index
    return _capabilities(torch.cuda.current_device() if device is None else device)


def validate_discrete_uva_topology(caps):
    """Check an explicit capability record without querying a device."""
    is_hip = caps.get("is_hip", False)
    if type(is_hip) is not bool:
        raise ValueError(f"UVA requires a boolean is_hip flag, got {is_hip!r}")
    if "unified_addressing" in caps and type(caps["unified_addressing"]) not in (bool, int):
        raise ValueError(f"UVA requires an int/bool unified_addressing flag, got {caps['unified_addressing']!r}")
    checks = [("integrated", 0), ("is_uma", 0), ("can_map_host_memory", 1), ("discrete_uva_eligible", 1)]
    if not is_hip:
        checks.insert(2, ("unified_addressing", 1))
    for key, want in checks:
        value = caps.get(key, want if key in ("is_uma", "discrete_uva_eligible") else None)
        if type(value) not in (bool, int) or value != want:
            raise ValueError(f"UVA requires a discrete GPU with {key}={want}, got {value!r}")


def _gather(codec, ids, plan, out, policy, count):
    if not isinstance(plan, UvaRowTablePlan) or plan.codec != codec:
        raise TypeError(f"Expected a bound UvaRowTablePlan for codec {codec}")
    plan.gather_into(ids, out, policy, count)
    return out


def uva_embed_gather_fwd(ids, plan, out, *, oob_policy=OOB_ZERO_MASK, oob_count=None):
    return _gather(CODEC_RAW16, ids, plan, out, oob_policy, oob_count)


def uva_fp8_e8m0_gather_dequant_fwd(ids, plan, out, *, oob_policy=OOB_ZERO_MASK, oob_count=None):
    return _gather(CODEC_FP8_E8M0, ids, plan, out, oob_policy, oob_count)


def uva_fp8_rowscale_gather_dequant_fwd(ids, plan, out, *, oob_policy=OOB_ZERO_MASK, oob_count=None):
    return _gather(CODEC_FP8_ROWSCALE, ids, plan, out, oob_policy, oob_count)
