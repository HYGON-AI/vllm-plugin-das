"""Publish the MiniMax M2.5 channel-FP8 quantization provider."""
from __future__ import annotations

from importlib import import_module

from hcu_adapter.extensions import ExtensionSpec

from ..extension import _require_vllm_033_release_line

NAME = "hcu_minimax_m2_channel_fp8"
_published = None


def _uses_checkpoint_transfer(context):
    config = context.vllm_config
    transfer = getattr(config, "weight_transfer_config", None)
    if getattr(transfer, "backend", None) not in ("nccl", "ipc"):
        return False
    draft = getattr(getattr(config, "speculative_config", None), "draft_model_config", None)
    return any(getattr(model, "quantization", None) == NAME
               for model in (config.model_config, draft))


def _install_transfer_guard(context):
    from .minimax_m2_channel_fp8 import install_transfer_guard

    worker = context.worker
    engine = worker.weight_transfer_engine
    if not callable(getattr(worker, "_abort_ple_update", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Adapter update abort support")
    if not callable(getattr(engine, "drain_pending", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Core drain_pending support")
    if getattr(context.vllm_config.model_config, "quantization", None) == NAME:
        install_transfer_guard(engine.model)
    draft = getattr(getattr(context.vllm_config, "speculative_config", None),
                    "draft_model_config", None)
    if getattr(draft, "quantization", None) == NAME and engine.supports_draft_weight_update:
        draft_model = worker.get_draft_model()
        if draft_model is not None:
            install_transfer_guard(draft_model)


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
    from hcu_adapter.bridges.vllm_model_load import register_post_model_load

    register_post_model_load(NAME, _install_transfer_guard, applies_to=_uses_checkpoint_transfer)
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
