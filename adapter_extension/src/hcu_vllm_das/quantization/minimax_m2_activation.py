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


def _guard_dispatch(worker, guards, parallel):
    # Adapter checks this before executing, sampling or running a dummy batch,
    # including graph replay where model.forward hooks would not run.
    check = worker._check_graph_dispatch
    start = worker._start_weight_update

    def guarded_start(is_draft=False):
        # Core can fail while replacing live tensors, before the model's
        # "start" callback. Arm the same dispatch check on every TP rank.
        guard = guards.get("draft" if is_draft else "target")
        if guard is not None:
            guard.ready = False
            guard.pending_dispatch = True
        return start(is_draft=is_draft)

    def checked_dispatch():
        pending = [guard for guard in guards.values() if guard.pending_dispatch]
        if pending:
            # Vote once before the first inference after a transfer, never
            # inside abort: other ranks can still be receiving weights there.
            groups = []
            if getattr(parallel, "tensor_parallel_size", 1) > 1:
                from vllm.distributed import get_tp_group

                groups.append(get_tp_group())
            if getattr(parallel, "pipeline_parallel_size", 1) > 1:
                from vllm.distributed import get_pp_group

                groups.append(get_pp_group())
            # Every TP peer must propagate the stage verdict along its PP
            # lane. Never return early on failure before the second vote.
            for group in groups:
                import torch

                states = {role: guard.ready for role, guard in guards.items()}
                votes = [None] * group.world_size
                with torch.inference_mode(False):
                    torch.distributed.all_gather_object(votes, states, group=group.cpu_group)
                for role, guard in guards.items():
                    if not all(vote.get(role, False) for vote in votes):
                        guard.ready = False
            for guard in pending:
                guard.pending_dispatch = False
        if any(not guard.ready for guard in guards.values()):
            raise RuntimeError(
                "MiniMax weight update incomplete. Reload the complete checkpoint "
                "before serving."
            )
        return check()

    worker._start_weight_update = guarded_start
    worker._check_graph_dispatch = checked_dispatch


def _install_transfer_guard(context):
    from .minimax_m2_channel_fp8 import install_transfer_guard

    worker = context.worker
    engine = worker.weight_transfer_engine
    if not callable(getattr(worker, "_abort_ple_update", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Adapter update abort support")
    if not callable(getattr(engine, "drain_pending", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Core drain_pending support")
    if not callable(getattr(worker, "_check_graph_dispatch", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Adapter dispatch checks")
    guards = getattr(worker, "_minimax_transfer_guards", None)
    if guards is None:
        guards = worker._minimax_transfer_guards = {}
        _guard_dispatch(worker, guards, context.vllm_config.parallel_config)
    if getattr(context.vllm_config.model_config, "quantization", None) == NAME:
        install_transfer_guard(engine.model)
        guards["target"] = engine.model._hcu_ple_weight_update
    draft = getattr(getattr(context.vllm_config, "speculative_config", None),
                    "draft_model_config", None)
    if getattr(draft, "quantization", None) == NAME and engine.supports_draft_weight_update:
        draft_model = worker.get_draft_model()
        if draft_model is not None:
            install_transfer_guard(draft_model)
            guards["draft"] = draft_model._hcu_ple_weight_update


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
