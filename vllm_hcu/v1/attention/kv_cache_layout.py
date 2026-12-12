# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Compatibility helpers for vLLM 0.28 KV-cache layout descriptors."""

from __future__ import annotations


# Each worker serves one engine. Cache allocation runs under the engine config
# context, but model forwards and Graph replay need not retain that context.
_worker_kv_cache_layout: str | None = None


def is_hnd_layout(cache_config, *, allow_requested: bool = False) -> bool:
    if cache_config.kv_cache_layout is None:
        # Core resolves the common layout after constructing the model. The
        # layer's query quantizer is initialized before that resolution.
        from vllm import envs

        return allow_requested and envs.VLLM_KV_CACHE_LAYOUT in ("HND", "LBHNC")
    order = cache_config.get_resolved_kv_cache_layout().layer_view_order
    return order.index(1) < order.index(2)


def get_kv_cache_layout() -> str:
    """Return the active per-layer cache layout in flash-attn terminology."""
    from vllm.config import get_current_vllm_config_or_none

    global _worker_kv_cache_layout

    vllm_config = get_current_vllm_config_or_none()
    if vllm_config is None:
        return _worker_kv_cache_layout or "NHD"
    if vllm_config.cache_config.kv_cache_layout is None:
        # Do not let a temporary, unresolved config replace the worker layout.
        return "NHD"
    _worker_kv_cache_layout = "HND" if is_hnd_layout(vllm_config.cache_config) else "NHD"
    return _worker_kv_cache_layout


__all__ = ["get_kv_cache_layout", "is_hnd_layout"]
