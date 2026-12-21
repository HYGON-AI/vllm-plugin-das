"""Publish the MiniMax M2.5 channel-FP8 quantization provider."""
from __future__ import annotations

from importlib import import_module

from hcu_adapter.extensions import ExtensionSpec

from ..extension import _require_vllm_033_release_line

NAME = "hcu_minimax_m2_channel_fp8"
_published = None


def activate(context):
    global _published
    _require_vllm_033_release_line(context.vllm_version)
    if _published is not None:
        check_health()
        return
    config = import_module(
        "hcu_vllm_das.quantization.minimax_m2_channel_fp8"
    ).MiniMaxM2ChannelConfig
    registry = import_module("vllm.model_executor.layers.quantization")
    try:
        existing = registry.get_quantization_config(NAME)
    except ValueError:
        existing = None
    if existing is not None and existing is not config:
        raise RuntimeError(f"{NAME} quantization method already has another owner")
    registry.register_quantization_config(NAME)(config)
    _published = config
    check_health()


def check_health():
    if _published is None:
        raise RuntimeError(f"{NAME} has no healthy publication")
    registry = import_module("vllm.model_executor.layers.quantization")
    if registry.get_quantization_config(NAME) is not _published:
        raise RuntimeError(f"{NAME} quantization owner changed")


def extension_spec():
    return ExtensionSpec(
        name=NAME,
        api_version=1,
        priority=71,
        capabilities=frozenset({"hcu-minimax-m2-channel-fp8"}),
        activate=activate,
        check_health=check_health,
    )
