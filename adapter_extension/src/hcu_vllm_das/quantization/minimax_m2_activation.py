"""Publish the MiniMax M2.5 channel-FP8 quantization provider."""
from __future__ import annotations

import logging
from contextlib import contextmanager
from functools import wraps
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


@contextmanager
def _drain_broadcasts(model):
    # Both packed and unpacked NCCL call load_weights between broadcasts.
    # A PP stage can reject a tensor that its peers legitimately skip.
    load = model.load_weights
    overridden = "load_weights" in vars(model)
    error = None

    @wraps(load)
    def receive(*args, **kwargs):
        nonlocal error
        if error is None:
            try:
                return load(*args, **kwargs)
            except Exception as exc:
                # Do not pin checkpoint tensors through a saved traceback.
                error = f"{type(exc).__name__}: {exc}"
        return set()

    model.load_weights = receive
    try:
        yield
    finally:
        if overridden:
            model.load_weights = load
        else:
            del model.load_weights
    if error is not None:
        raise RuntimeError(f"MiniMax checkpoint receive failed: {error}")


def _transfer_stage(worker, guard, parallel, operation, call):
    if guard is None:
        return call()
    group = None
    # MiniMax channel FP8 supports DP=PCP=1. Include all TP and PP ranks.
    if (getattr(parallel, "tensor_parallel_size", 1) > 1
            or getattr(parallel, "pipeline_parallel_size", 1) > 1):
        from vllm.distributed.parallel_state import get_world_group

        group = get_world_group()
        if group.world_size != parallel.world_size or group.cpu_group is None:
            raise RuntimeError("MiniMax transfer requires the executor CPU group")

    result = error = None
    try:
        result = call()
    except Exception as exc:
        error = exc

    if group is None and error is None:
        return result
    if group is not None:
        import torch

        rank = group.rank_in_group
        with torch.inference_mode(False):
            vote = torch.tensor([rank if error is not None else group.world_size],
                                dtype=torch.int32, device="cpu")
            torch.distributed.all_reduce(
                vote, op=torch.distributed.ReduceOp.MIN, group=group.cpu_group,
            )
        failed = vote.item()
        if failed == group.world_size:
            return result

    # Core resets only the rank that threw. Retire successful peers' sessions
    # too, so the next full checkpoint starts with no live partial updates.
    guard.ready = False
    guard.pending_dispatch = True
    if getattr(worker, "_ple_update", None) is guard:
        from vllm.config import set_current_vllm_config

        try:
            with set_current_vllm_config(worker.vllm_config):
                worker._abort_ple_update()
        except Exception as exc:
            # Cleanup errors must follow the same MP reply ordering.
            logging.getLogger(__name__).exception("MiniMax transfer cleanup failed")
            if error is None:
                error = exc

    # v0.33 MP stops reading ordered replies at the first error. Leave no
    # stale responses queued for the retry.
    if (group is not None and parallel.distributed_executor_backend == "mp"
            and not getattr(parallel, "enable_fault_tolerance", False)
            and rank != group.world_size - 1):
        if error is not None:
            logging.getLogger(__name__).error(
                "MiniMax %s failed on rank %d: %s", operation, rank, error,
            )
        return None
    if error is not None:
        raise error
    raise RuntimeError(f"MiniMax {operation} failed on rank {failed}")


def _guard_receives(worker, guards, parallel):
    start = worker._start_weight_update
    update = worker.update_weights
    finish = worker.finish_weight_update

    def guarded_start(is_draft=False):
        guard = guards.get("draft" if is_draft else "target")
        return _transfer_stage(worker, guard, parallel, "start_weight_update",
                               lambda: start(is_draft=is_draft))

    def current_guard():
        return guards.get("draft" if worker._weight_update_is_draft else "target")

    def guarded_update(update_info):
        guard = current_guard()

        def receive():
            if (guard is not None and worker._weight_update_active
                    and worker.vllm_config.weight_transfer_config.backend == "nccl"):
                with _drain_broadcasts(worker.weight_transfer_engine.model):
                    return update(update_info)
            return update(update_info)

        return _transfer_stage(worker, guard, parallel, "update_weights", receive)

    def guarded_finish():
        return _transfer_stage(worker, current_guard(), parallel, "finish_weight_update", finish)

    worker._start_weight_update = guarded_start
    worker.update_weights = guarded_update
    worker.finish_weight_update = guarded_finish


def _uses_checkpoint_updates(context):
    if _uses_checkpoint_transfer(context):
        return True
    if getattr(context.vllm_config.model_config, "quantization", None) != NAME:
        return False
    # Do not change cold-start admission for workers without this seam.
    # Core preflight rejects unguarded in-place reloads on those workers.
    from hcu_adapter.bridges.vllm_model_load import post_model_load_unavailable_reason

    return post_model_load_unavailable_reason(context.vllm_config) is None


def _reload_checkpoint(guard, reload, args, kwargs):
    from .minimax_m2_channel_fp8 import _RELOAD_LAYERS

    model = guard.model()
    load = model.load_weights
    overridden = "load_weights" in vars(model)
    started = False

    @wraps(load)
    def checked_load(*a, **kw):
        nonlocal started
        # Core calls load_weights after installing meta tensors and before
        # finalize_layerwise_reload discards the layerwise coverage records.
        if not started:
            started = True
            guard("start")
        result = load(*a, **kw)
        guard("validate")
        return result

    token = _RELOAD_LAYERS.set(frozenset(model.modules()))
    try:
        model.load_weights = checked_load
        result = reload(*args, **kwargs)
        if not started:
            raise RuntimeError("MiniMax checkpoint reload bypassed model.load_weights")
        guard("end")
        return result
    except BaseException:
        if started:
            guard("abort")
        raise
    finally:
        _RELOAD_LAYERS.reset(token)
        if overridden:
            model.load_weights = load
        elif "load_weights" in vars(model):
            del model.load_weights


def _guard_reload(worker, guards, parallel):
    reload = worker.reload_weights

    @wraps(reload)
    def checked(*args, **kwargs):
        guard = guards.get("target")
        if guard is None:
            return reload(*args, **kwargs)
        if getattr(worker, "_weight_update_active", False):
            raise RuntimeError("Cannot reload MiniMax during an active weight update")
        checkpoint = args[2] if len(args) > 2 else kwargs.get("is_checkpoint_format", True)
        if not checkpoint:
            raise RuntimeError("MiniMax M2.5 AITER requires checkpoint reload")
        guard.ready = False
        guard.pending_dispatch = True
        return _transfer_stage(worker, guard, parallel, "reload_weights",
                               lambda: _reload_checkpoint(guard, reload, args, kwargs))

    worker.reload_weights = checked


def _install_transfer_guard(context):
    from .minimax_m2_channel_fp8 import install_transfer_guard

    worker = context.worker
    transfer = _uses_checkpoint_transfer(context)
    engine = worker.weight_transfer_engine if transfer else None
    if transfer and not callable(getattr(worker, "_abort_ple_update", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Adapter update abort support")
    if transfer and not callable(getattr(engine, "drain_pending", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Core drain_pending support")
    if not callable(getattr(worker, "_check_graph_dispatch", None)):
        raise RuntimeError("MiniMax checkpoint transfer requires Adapter dispatch checks")
    guards = getattr(worker, "_minimax_transfer_guards", None)
    if guards is None:
        guards = worker._minimax_transfer_guards = {}
        _guard_dispatch(worker, guards, context.vllm_config.parallel_config)
        _guard_reload(worker, guards, context.vllm_config.parallel_config)
        if transfer:
            _guard_receives(worker, guards, context.vllm_config.parallel_config)
    if getattr(context.vllm_config.model_config, "quantization", None) == NAME:
        model = engine.model if transfer else worker.model_runner.get_model()
        install_transfer_guard(model)
        guards["target"] = model._hcu_ple_weight_update
    if not transfer:
        return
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

    register_post_model_load(NAME, _install_transfer_guard, applies_to=_uses_checkpoint_updates)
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
