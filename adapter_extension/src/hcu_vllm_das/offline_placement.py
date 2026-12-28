# SPDX-License-Identifier: Apache-2.0
"""One-time Core EPLB transfer for models with a linear checkpoint loader.

Only target models without a native initial-placement loader are eligible.
Graph capture and request handling use the unchanged Core router and EPLB state.
"""
from functools import wraps

from .environment import optional_custom_ops_allowed


def _plan_rows(model, plan, world):
    import torch

    ids = [layer.layer_id for layer in model.moe_layers]
    if (not ids or len(ids) != model.num_moe_layers or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 for i in ids)):
        raise ValueError("Offline EPLB requires one distinct ID per MoE layer")
    logical, physical = model.num_logical_experts, model.num_physical_experts
    if (logical != model.num_routed_experts or physical % world
            or physical != logical + model.num_redundant_experts):
        raise ValueError("Offline EPLB requires a linear, evenly sharded expert layout")
    rows = [plan.row(i, logical, physical, world).tolist() for i in ids]
    return torch.tensor(rows, dtype=torch.int64, device="cpu")


def _transfer(model, rows, group, backend):
    import torch
    from vllm.distributed.eplb.eplb_communicator import create_eplb_communicator
    from vllm.distributed.eplb.eplb_state import EplbState
    from vllm.distributed.eplb.rebalance_execute import rearrange_expert_weights_inplace

    initial = EplbState.build_initial_global_physical_to_logical_map(
        model.num_routed_experts, model.num_redundant_experts)
    old = torch.tensor(initial, device="cpu", dtype=torch.int64).expand_as(rows)
    weights = model.expert_weights
    local = model.num_physical_experts // group.world_size
    shapes = [[(tuple(w.shape), w.dtype) for w in layer] for layer in weights]
    if (len(weights) != len(rows) or not shapes[0]
            or any(s != shapes[0] for s in shapes)
            or any(not shape or shape[0] != local for shape, _ in shapes[0])):
        raise ValueError("Offline EPLB requires homogeneous, per-expert weight views")
    # Core intentionally creates no dedicated transfer group for static plans.
    # All ranks are still in synchronous model loading, before the first forward.
    reference = rows.clone()
    torch.distributed.broadcast(reference, src=group.ranks[0], group=group.cpu_group)
    mismatch = torch.tensor(int(not torch.equal(rows, reference)), device="cpu")
    torch.distributed.all_reduce(mismatch, group=group.cpu_group)
    if mismatch.item():
        raise ValueError("Offline EPLB placement differs across EP ranks")
    if torch.equal(old, rows):
        return
    buffer = [torch.empty_like(t) for t in weights[0]]
    comm = create_eplb_communicator(group, backend or "torch_nccl", weights, buffer)
    rearrange_expert_weights_inplace(
        old, rows, weights, buffer, group.device_group, comm)


def _register(register, controller, model, model_config):
    parallel = controller.parallel_config
    if not parallel.enable_eplb or not optional_custom_ops_allowed():
        return register(controller, model, model_config)
    cfg = parallel.eplb_config
    if (not cfg.initial_placement or cfg.rebalance or parallel.enable_elastic_ep
            or parallel.expert_placement_strategy != "linear"):
        return register(controller, model, model_config)

    from vllm.distributed import get_ep_group
    from vllm.distributed.eplb import initial_placement
    from vllm.model_executor.models.interfaces import get_mixture_of_experts_model

    moe = get_mixture_of_experts_model(model)
    if moe is None or hasattr(moe, "initial_physical_to_logical_map"):
        return register(controller, model, model_config)
    if cfg.communicator not in (None, "torch_nccl", "torch_gloo"):
        raise ValueError("Unsupported communicator for one-time offline EPLB transfer")
    group = get_ep_group()
    plan = initial_placement.load(initial_placement.resolve(cfg.initial_placement))
    rows = _plan_rows(moe, plan, group.world_size)
    # Core collects the post-quantization weight views and constructs its own
    # logical maps. Transfer on those same views before publication to the runner.
    moe.initial_physical_to_logical_map = lambda: rows
    try:
        if not register(controller, model, model_config):
            raise RuntimeError("Core skipped the requested offline EPLB registration")
        _transfer(moe, rows, group, cfg.communicator)
    finally:
        del moe.initial_physical_to_logical_map
    from vllm.logger import init_logger
    init_logger("vllm." + __name__).info(
        "Applied static EPLB placement %s to %d MoE layers on EP%d",
        cfg.initial_placement, len(rows), group.world_size)
    return True


def install():
    from vllm.v1.worker.gpu.eplb_utils import EPLBController

    register = EPLBController.maybe_register_model
    if getattr(register, "_hcu_static_placement", False):
        return

    @wraps(register)
    def wrapped(self, model, model_config):
        return _register(register, self, model, model_config)

    wrapped._hcu_static_placement = True
    EPLBController.maybe_register_model = wrapped
