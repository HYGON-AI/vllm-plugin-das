# SPDX-License-Identifier: Apache-2.0
"""Read channel-FP8 checkpoints for projections consumed as dense weights."""
from __future__ import annotations

import re

import torch


# Match raw names before the target and draft apply their different Core mappers.
# Neither grouped wo_a nor the vocabulary heads go through CT Linear.apply.
_TARGET = re.compile(r"(?:layers\.\d+\.attn\.wo_a|head)")
_DRAFT = re.compile(r"mtp\.\d+\.(?:attn\.wo_a|markov_head\.head)")


def _dense_weight(name, weight, scale, dtype):
    if (weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32
            or scale.shape not in ((weight.shape[0],), (weight.shape[0], 1))):
        raise ValueError(f"{name}: expected FP8 [N,K] and one FP32 scale per row")
    # Bound the FP32 temporary even for the full, unsharded vocabulary matrix.
    output = torch.empty_like(weight, dtype=dtype)
    scale = scale.view(-1, 1).to(weight.device)
    for start in range(0, weight.shape[0], 4096):
        rows = slice(start, start + 4096)
        output[rows].copy_(weight[rows].float().mul_(scale[rows]))
    return output


def dense_channel_projections(weights, *, draft, dtype):
    """Pair either shard order within this load. Leave native dense weights intact."""
    owns = _DRAFT.fullmatch if draft else _TARGET.fullmatch
    pending = {}
    seen = set()
    for name, tensor in weights:
        base, _, leaf = name.rpartition(".")
        if leaf not in ("weight", "weight_scale_inv", "weight_scale", "scale") or not owns(base):
            yield name, tensor
            continue
        is_weight = leaf == "weight"
        if base in seen or (base in pending and pending[base][0] == is_weight):
            raise ValueError(f"{base}: duplicate projection or scale")
        if is_weight and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
            if base in pending:
                raise ValueError(f"{base}: unexpected scale for dense weight")
            seen.add(base)
            yield name, tensor
            continue
        if base not in pending:
            pending[base] = (is_weight, tensor)
            continue
        _, other = pending.pop(base)
        seen.add(base)
        weight, scale = (tensor, other) if is_weight else (other, tensor)
        yield base + ".weight", _dense_weight(base, weight, scale, dtype)
        del weight, scale, other
    if pending:
        raise ValueError(f"Incomplete channel projection pair: {sorted(pending)}")
