# SPDX-License-Identifier: Apache-2.0
"""Offline R0 placement for the 41 sparse HY4 Flash target layers.

Core's modular runner calls select_experts immediately before forward_modular.
Wrap only this instance, after any Flash gate specialization. Core's routing
capture and replay buffers retain logical IDs, including during calibration.
"""

import re
from types import MethodType

import torch

from .flash_static import (
    KEY, LAYERS, get_counter, placement_for, record_counts, recording_for,
)


def _physical_ids(ids, table):
    # index_select accepts the Core router's int32 and int64 ID types. Never
    # index with a negative sentinel or alter the original logical tensor.
    indices = ids.clamp_min(0).reshape(-1)
    mapped = table.index_select(0, indices).view_as(ids)
    return torch.where(ids < 0, ids, mapped.to(ids.dtype))


def _placed_select(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
    weights, logical = self._flash_select(
        hidden_states=hidden_states, router_logits=router_logits,
        topk_indices_dtype=topk_indices_dtype, input_ids=input_ids,
    )
    return weights, _physical_ids(logical, self._flash_placement)


def _calibration_ids(ids, padding, active):
    # These masks are written in place before each graph replay. Only mask
    # the copy used by the counter, never the IDs returned for dispatch.
    if active is not None:
        padding = padding | ~active
    return ids.clamp_min(-1).masked_fill(padding[:, None], -1)


def _recording_select(self, hidden_states, router_logits, topk_indices_dtype=None, *, input_ids=None):
    from vllm.forward_context import get_forward_context

    weights, logical = self._flash_select(
        hidden_states=hidden_states, router_logits=router_logits,
        topk_indices_dtype=topk_indices_dtype, input_ids=input_ids,
    )
    method = self._flash_decoder_method
    # Native LL binds its live device scalar after the model is loaded. Mirror
    # its inactive-rank suppression, which otherwise happens after selection.
    active = getattr(method, "_active_mask", None)
    if method is not None and active is None:
        from .deepep1536_phase import is_active

        if not is_active():  # Eager-only LL request scope.
            record_counts(self._flash_counter, torch.full_like(logical, -1))
            return weights, logical
    padding = get_forward_context().is_padding
    if padding is None or padding.ndim != 1 or padding.shape[0] != logical.shape[0]:
        raise RuntimeError("Expected one MRV2 padding flag per local Flash MoE row")
    ids = _calibration_ids(logical, padding, active)
    record_counts(self._flash_counter, ids)
    return weights, logical


def bind_static_routing(runner, config, prefix, device, *, decoder):
    """Allocate all persistent tensors at construction, before graph capture."""
    if KEY not in (getattr(config, "additional_config", None) or {}):
        return
    # Prefix is the target decoder's absolute layer number. DFly has its own
    # dense MLP and must never share a counter or placement with the target.
    if any(part.startswith(("draft", "dfly")) for part in prefix.lower().split(".")):
        return
    match = re.search(r"(?:^|\.)layers\.([0-9]+)\.mlp$", prefix)
    layer = int(match[1]) if match else None
    if layer not in LAYERS:
        raise ValueError(f"Unexpected Flash sparse layer prefix {prefix!r}")
    router = runner.router
    method = runner.routed_experts.quant_method
    if method.is_monolithic or hasattr(router, "_flash_select"):
        raise RuntimeError("Flash placement requires an unbound modular router")
    if recording_for(config):
        # Count after native LL graph masking. Its MRV2 mask also covers idle ranks.
        if not decoder or not getattr(method,"_runner_owned",False):
            raise RuntimeError("Expected MRV2 decode-only calibration")
        method._ep8_counter=get_counter(config,layer,torch.device("cuda",torch.cuda.current_device()))
        return
    else:
        row = placement_for(config, layer)
        if row is None:
            raise RuntimeError("Flash placement requested without an expert map")
        if not decoder or not getattr(method, "_runner_owned",False):
            raise RuntimeError("only the DP8 decode runner owns the remap")
        method._lb_map=torch.tensor(row, device=torch.device("cuda",torch.cuda.current_device()),dtype=torch.int64)
        return
    router._flash_select = router.select_experts
    router.select_experts = MethodType(select, router)
