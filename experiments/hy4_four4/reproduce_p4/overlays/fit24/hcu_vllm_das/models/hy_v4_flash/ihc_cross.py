# SPDX-License-Identifier: Apache-2.0
"""Fuse Flash iHC mlp-post of layer i with attn-pre of layer i+1.

The live C34 path already fuses attn-post with mlp-pre inside a layer.
The remaining split is ``hc_mlp_layer.post`` followed by the next layer's
standalone ``pre_norm``. Engram layers need the posted 3D residual, so those
four boundaries stay unfused. The last layer still posts before ``hc_head``.
"""
from __future__ import annotations

import os
from typing import Any


CROSS_TOKEN = "ihc_cross"


def cross_enabled() -> bool:
    return os.environ.get("HCU_HY4_FLASH_IHC_CROSS") == "1"


def pack_cross(attn_pre, defer_mlp_post: bool):
    return (CROSS_TOKEN, attn_pre, bool(defer_mlp_post))


def unpack_cross(residual):
    if isinstance(residual, tuple) and residual and residual[0] == CROSS_TOKEN:
        return residual[1], bool(residual[2])
    return None, False


def run_engram_ihc_layers(
    layers,
    positions,
    hidden,
    hash_indices: dict[int, int],
    hashes,
    ep_rows,
    try_fused_post_pre_norm,
):
    """Run the Flash Engram backbone loop with optional cross-layer iHC fusion."""
    if not cross_enabled():
        for index, layer in enumerate(layers):
            if index in hash_indices:
                hidden = layer.hc_attn_layer.prepare_input(hidden)
                h = hash_indices[index]
                if ep_rows is None:
                    hidden = layer.engram_layer(hidden, hashes[h])
                else:
                    hidden = layer.engram_layer(hidden, hashes[h], ep_rows[h])
            hidden, _ = layer(positions, hidden, None)
        return hidden

    pending = None
    prev = None
    last = len(layers) - 1
    for index, layer in enumerate(layers):
        attn_pre = None
        if pending is not None:
            fused = None
            if index not in hash_indices:
                fused = try_fused_post_pre_norm(
                    getattr(prev.hc_mlp_layer, "hc_post", None),
                    getattr(layer.hc_attn_layer, "hc_pre", None),
                    layer.input_layernorm,
                    pending[0],
                    pending[1],
                    pending[2],
                )
            if fused is not None:
                attn_pre = fused
                hidden = fused[0]
            else:
                hidden = prev.hc_mlp_layer.post(*pending)
            pending = None
        if index in hash_indices:
            hidden = layer.hc_attn_layer.prepare_input(hidden)
            h = hash_indices[index]
            if ep_rows is None:
                hidden = layer.engram_layer(hidden, hashes[h])
            else:
                hidden = layer.engram_layer(hidden, hashes[h], ep_rows[h])
        defer = index != last
        result = layer(positions, hidden, pack_cross(attn_pre, defer))
        if defer:
            mlp_out, residual, gates = result
            pending = (mlp_out, residual, gates)
            prev = layer
            hidden = mlp_out
        else:
            hidden, _ = result
    if pending is not None:
        raise RuntimeError("iHC cross fusion left an unposted last layer")
    return hidden
