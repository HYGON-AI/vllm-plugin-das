# SPDX-License-Identifier: Apache-2.0
"""Load per-channel projections consumed as dense weights."""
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
    return dequantize_channel_rows(weight, scale, dtype)


def dequantize_channel_rows(weight: torch.Tensor, scale: torch.Tensor,
                            dtype: torch.dtype) -> torch.Tensor:
    """Convert a validated FP8 or INT8 matrix with one scale per output row."""
    # Stage the cast and apply the scale in the same bounded FP32 buffer.
    # Both inputs write to scratch, so Core's load planner routes both through
    # load_weights instead of losing the scale behind a fused expression.
    output = torch.empty_like(weight, dtype=dtype)
    scale = scale.view(-1, 1).to(device=weight.device, dtype=torch.float32)
    chunk_rows = 4096
    scratch = torch.empty(
        (min(weight.shape[0], chunk_rows), weight.shape[1]),
        device=weight.device, dtype=torch.float32,
    )
    for start in range(0, weight.shape[0], chunk_rows):
        stop = min(start + chunk_rows, weight.shape[0])
        rows = slice(start, stop)
        block = scratch[:stop - start]
        block.copy_(weight[rows])
        block.mul_(scale[rows])
        output[rows].copy_(block)
    return output


class _Pairs:
    def __init__(self):
        self.pending = {}
        self.seen = set()

    def validate(self):
        if self.pending:
            raise ValueError(f"Incomplete channel projection pair: {sorted(self.pending)}")


class ChannelProjections:
    """Keep receive state on the selected model for one Worker update."""

    def __init__(self, model, *, draft, dtype):
        self.draft = draft
        self.dtype = dtype
        self.state = None
        self.previous = getattr(model, "_hcu_ple_weight_update", None)
        model._hcu_ple_weight_update = self.update

    def update(self, action):
        if action in ("end", "abort"):
            self.state = None
        if self.previous is not None:
            self.previous(action)
        if action == "start":
            if self.state is not None:
                raise RuntimeError("Channel projection update already active")
            self.state = _Pairs()
        elif action == "validate" and self.state is not None:
            self.state.validate()

    def __call__(self, weights):
        return dense_channel_projections(
            weights, draft=self.draft, dtype=self.dtype, update=self.state
        )


def dense_channel_projections(weights, *, draft, dtype, update=None):
    """Pair raw names before Core maps them. Offline iterators are self-contained."""
    owns = _DRAFT.fullmatch if draft else _TARGET.fullmatch
    state = _Pairs() if update is None else update
    pending, seen = state.pending, state.seen
    received = set()
    for name, tensor in weights:
        base, _, leaf = name.rpartition(".")
        if leaf not in ("weight", "weight_scale_inv", "weight_scale", "scale") or not owns(base):
            yield name, tensor
            continue
        is_weight = leaf == "weight"
        # Core maps all draft Markov head aliases to one parameter. Pair
        # halves by their raw names, but reject a second write to that head.
        destination = "markov_head.head" if base.endswith(".markov_head.head") else base
        if destination in seen or (base in pending and pending[base][0] == is_weight):
            raise ValueError(f"{base}: duplicate projection or scale")
        if is_weight and tensor.dtype in (torch.bfloat16, torch.float16, torch.float32):
            if base in pending:
                raise ValueError(f"{base}: unexpected scale for dense weight")
            seen.add(destination)
            yield name, tensor
            continue
        if base not in pending:
            pending[base] = (is_weight, tensor)
            if update is not None:
                received.add(base)
            continue
        _, other = pending.pop(base)
        seen.add(destination)
        weight, scale = (tensor, other) if is_weight else (other, tensor)
        yield base + ".weight", _dense_weight(base, weight, scale, dtype)
        del weight, scale, other
    if update is None:
        state.validate()
    else:
        # Core owns this receive buffer until load_weights returns. Copy only
        # unmatched halves, before the next callback can reuse the buffer.
        for base in received.intersection(pending):
            is_weight, tensor = pending[base]
            pending[base] = (is_weight, tensor.detach().clone())
