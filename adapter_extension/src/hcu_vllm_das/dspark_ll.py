# SPDX-License-Identifier: Apache-2.0
"""Single native target buffer sized for both W4A8 LL passes.

Keep the native cache entry and destructor. For complete model entries,
use a fixed signaling layout if DeepEP supports it. Otherwise capture a clean
in each graph. Unknown entries retain a clean per dispatch.
This transport policy is limited to single-node legacy IPC.
"""
from __future__ import annotations

import logging
import os
import weakref
from functools import lru_cache
from typing import NamedTuple


class _LayoutDecision(NamedTuple):
    geometry: tuple[int, int]
    # None means the native state may have changed without group confirmation.
    pinned: bool | None
    # A native clean may already be queued on a subset of ranks. The same
    # buffer cannot safely be used to attempt another device barrier.
    clean_failed: bool = False


_MODEL_ENTRY_OWNERS = weakref.WeakKeyDictionary()
# A captured graph keeps the original offsets, even when its Python entry
# hook is never called again. Keep the decision for the native buffer's life.
_SHARED_LAYOUTS = weakref.WeakKeyDictionary()


def validate_legacy_ipc(buffer_cls, world_size):
    if type(world_size) is not int or world_size <= 1:
        raise ValueError('W4A8 shared LL requires actual DP/EP membership')
    if os.environ.get('ROCSHMEM_BACKEND', 'ipc') != 'ipc':
        raise ValueError('W4A8 shared LL requires ROCSHMEM IPC')
    for name in ('is_ll_layered_opt_enabled', 'is_ll_layered_develop_enabled'):
        select = getattr(buffer_cls, name, None)
        if not callable(select) or select(world_size):
            raise ValueError('W4A8 shared LL requires native legacy IPC selection')
    for name in ('ROCSHMEM_IPC_MNVL', 'DEEP_EP_NORMAL_MNVL'):
        if os.environ.get(name, '0').strip().lower() not in ('0', 'false', 'off', ''):
            raise ValueError('W4A8 shared LL does not support ' + name)
    if os.environ.get('DEEPEP_TEST_FORCE_ROUTE_MODE', '').strip():
        raise ValueError('W4A8 shared LL does not support forced routes')


def _agree_on_layout(group, check, *, capacity=None):
    """Vote on eligibility and geometry before mutation, then on readback."""
    import torch

    error = None
    try:
        if capacity is None:
            fields = [int(check())]
        else:
            can_pin, can_fallback, capturing = check()
            # A single MIN also yields max(capacity) via -min(-capacity).
            # Even the original entry clean needs identical offsets on all ranks.
            # All peers must either record the clean or execute it immediately.
            fields = [int(can_pin), capacity, -capacity,
                      int(can_fallback and not capturing), int(can_fallback and capturing)]
        vote = torch.tensor(fields, dtype=torch.int64, device="cpu")
    except Exception as exc:
        # Publish the failure with the same collective shape as our peers.
        error = exc
        vote = torch.full((1 if capacity is None else 5,), -1,
                          dtype=torch.int64, device="cpu")
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group)
    status, *details = vote.tolist()
    if status < 0:
        raise RuntimeError("DeepEP shared LL layout setup failed on an EP rank") from error
    if capacity is not None:
        smallest, neg_largest, eager, captured = details
        if smallest != -neg_largest:
            raise RuntimeError(
                "DeepEP shared LL token capacity differs across EP ranks: "
                f"min={smallest}, max={-neg_largest}")
        if not (status or eager or captured):
            raise RuntimeError(
                "Unsafe DeepEP shared LL layout fallback. Retry eager setup or rebuild the buffer.")
    return bool(status)


def _layout_readbacks(buffer, runtime):
    """Check each available view, including when only one side has the API."""
    method = "get_low_latency_layout_num_experts"
    native = getattr(runtime, method, None)
    wrapper = getattr(buffer, method, None)
    values = [native()] if callable(native) else []
    if callable(wrapper):
        try:
            values.append(wrapper())
        except AttributeError as exc:
            # A new Python wrapper may delegate to a symbol absent from an
            # older binary. Do not swallow unrelated failures in the getter.
            if callable(native) or exc.obj is not runtime or exc.name != method:
                raise
    return values


def _pin_shared_layout(buffer, experts, capacity, group):
    """Negotiate once on the EP CPU group, before either model records a graph."""
    import torch

    geometry = (capacity, experts)
    previous = _SHARED_LAYOUTS.get(buffer)
    if previous is not None and previous.clean_failed:
        raise RuntimeError("DeepEP initial clean failed, rebuild the shared LL buffer")
    if previous is not None and previous.pinned is not None:
        if previous.geometry != geometry:
            raise RuntimeError("DeepEP shared LL geometry changed on a live buffer")
        return previous.pinned

    def supported():
        if previous is not None and previous.geometry != geometry:
            raise RuntimeError("DeepEP shared LL geometry changed during retry")
        # A pre-pinned native buffer cannot safely use the per-model offsets,
        # even if capture or an incomplete API prevents us from pinning it.
        runtime = getattr(buffer, "runtime", None)
        layouts = _layout_readbacks(buffer, runtime)
        if len(set(layouts)) > 1 or any(value not in (0, experts) for value in layouts):
            raise RuntimeError("Conflicting DeepEP shared LL layout")
        can_fallback = previous is None and not any(layouts)
        capturing = torch.cuda.is_current_stream_capturing()
        can_pin = (not capturing and len(layouts) == 2
                   and all(callable(getattr(obj, "set_low_latency_layout_num_experts", None))
                           for obj in (buffer, runtime)))
        if can_pin:
            required = buffer.get_low_latency_rdma_size_hint(capacity, 5120, 8, experts)
            can_pin = buffer.num_rdma_bytes >= required
        return can_pin, can_fallback, capturing

    def pin():
        runtime = buffer.runtime
        current = runtime.get_low_latency_layout_num_experts()
        if (current not in (0, experts)
                or buffer.get_low_latency_layout_num_experts() != current):
            raise RuntimeError("Conflicting DeepEP shared LL layout")
        if current == 0:
            buffer.set_low_latency_layout_num_experts(experts)
        return (runtime.get_low_latency_layout_num_experts() == experts
                and buffer.get_low_latency_layout_num_experts() == experts)

    # A failed read or a partially successful setter leaves the native layout
    # unverified. Only a full eager retry can clear this state on a live buffer.
    if previous is None:
        _SHARED_LAYOUTS[buffer] = _LayoutDecision(geometry, None)
    fixed = _agree_on_layout(group, supported, capacity=capacity)
    if fixed and not _agree_on_layout(group, pin):
        raise RuntimeError("DeepEP did not apply the shared LL layout on every EP rank")
    if fixed:
        # Both entries address the same two signaling spans. Only the first
        # eager owner initializes them. A second owner must not record another
        # collective clean in just one graph.
        def initialize():
            buffer.clean_low_latency_buffer(capacity, 5120, experts,
                                            quant_group_size=0, num_topk=6)
            return True

        # No rank may skip the entry clean on retry if the first attempt
        # returned on some ranks and raised on others. Keep this buffer
        # unusable unless every rank confirms submission. This is a host
        # agreement, not a synchronization of the device stream.
        _SHARED_LAYOUTS[buffer] = _LayoutDecision(geometry, None, clean_failed=True)
        try:
            initialized = _agree_on_layout(group, initialize)
        except Exception as exc:
            raise RuntimeError(
                "DeepEP initial clean failed on an EP rank, rebuild the shared LL buffer"
            ) from exc
        if not initialized:
            raise RuntimeError("DeepEP initial clean unconfirmed, rebuild the shared LL buffer")
    _SHARED_LAYOUTS[buffer] = _LayoutDecision(geometry, fixed)
    return fixed


def install_model_entry_reset(model, config, num_experts):
    """Initialize a fixed layout once, or clean on every model entry.

    With fixed offsets, dispatch/combine clean the full shared signaling
    span even on graph replay. Without that guarantee the clean must be
    captured in every graph because replay does not execute Python.
    """
    from .dspark_backend import native_draft_ll_requested
    if not native_draft_ll_requested(config):
        return False
    mc = config.model_config
    hf = getattr(mc, "hf_text_config", None)
    if hf is None:
        hf = getattr(mc.hf_config, "text_config", mc.hf_config)
    names = ("hidden_size", "n_routed_experts", "num_experts_per_tok",
             "dspark_n_routed_experts", "dspark_num_experts_per_tok",
             "num_hidden_layers")
    if tuple(getattr(hf, n, None) for n in names) != (5120, 384, 6, 128, 3, 40):
        return False
    if num_experts not in (128, 384):
        raise ValueError("Unsupported model entry IPC expert count")
    from vllm.model_executor.layers.fused_moe.all2all_utils import (
        get_ep_all2all_manager,
    )

    from .dspark_graph import token_capacity
    manager = get_ep_all2all_manager()
    capacity = token_capacity(config).query_rows
    policy = SharedIPCManager(manager, capacity)
    pin = (policy.world_size == 8
           and getattr(getattr(mc, "hf_config", None), "model_type", None) == "deepseek_v41")
    shared_experts = max(hf.n_routed_experts, hf.dspark_n_routed_experts)
    entry_topk = (hf.num_experts_per_tok if num_experts == hf.n_routed_experts
                  else hf.dspark_num_experts_per_tok)
    owners = _MODEL_ENTRY_OWNERS.setdefault(manager, {})
    previous = owners.get(num_experts)
    if previous is not None and previous() is not None:
        raise ValueError("Duplicate live model entry IPC reset owner")
    buffer = None
    fixed = False
    kwargs = dict(max_num_tokens_per_dp_rank=capacity, token_hidden_size=5120,
                  num_ep_ranks=policy.world_size, num_global_experts=num_experts,
                  num_local_experts=num_experts // policy.world_size)

    def clean_at_entry(_module, _args):
        nonlocal buffer, fixed
        if fixed:
            return
        first = buffer is None
        handle = policy.get_handle(kwargs) if first else buffer
        pinned = first and pin and _pin_shared_layout(
            handle, shared_experts, capacity, manager.cpu_group)
        if not pinned:
            handle.clean_low_latency_buffer(capacity, hf.hidden_size, num_experts,
                                            quant_group_size=0, num_topk=entry_topk)
        if first:
            buffer, fixed = handle, pinned
            logging.getLogger("vllm." + __name__).info(
                "HCU W4A8 model entry IPC ready: experts=%d "
                "capacity=%d buffer_id=%d pinned_layout=%s",
                num_experts, capacity, id(buffer), fixed)

    model.register_forward_pre_hook(clean_at_entry)
    owners[num_experts] = weakref.ref(model)
    return True


@lru_cache(maxsize=64)
def _record_layout(experts, capacity, buffer_id):
    # Keep only an integer identity, never another owner of the native buffer.
    logging.getLogger("vllm." + __name__).info(
        "HCU W4A8 shared IPC LL admitted: experts=%d capacity=%d "
        "buffer_id=%d wire=%s", experts, capacity, buffer_id,
        "BF16/native-AGRS-receiver" if experts == 128 else "INT8/native-target")


class SharedIPCManager:
    """Native factory argument; never replaces the EP group's manager."""

    def __init__(self, manager, capacity):
        import deep_ep
        from vllm.distributed.device_communicators.all2all import DeepEPLLAll2AllManager

        if (not isinstance(manager, DeepEPLLAll2AllManager)
                or manager.internode or type(manager.world_size) is not int
                or manager.world_size <= 1
                or manager.dp_world_size != manager.world_size
                or manager.support_fault_tolerance):
            raise ValueError("W4A8 shared LL requires matching single-node DP/EP groups")
        if any(experts % manager.world_size for experts in (128, 384)):
            raise ValueError("W4A8 shared LL requires evenly sharded target and draft experts")
        validate_legacy_ipc(deep_ep.Buffer, manager.world_size)
        if type(capacity) is not int or capacity <= 0:
            raise ValueError('W4A8 shared LL capacity must be a positive integer')
        self.capacity = capacity
        self.native = manager
        self.world_size = manager.world_size
        self.dp_world_size = manager.dp_world_size

    def has_model_entry_reset(self, num_experts):
        owner = _MODEL_ENTRY_OWNERS.get(self.native, {}).get(num_experts)
        return owner is not None and owner() is not None

    def get_handle(self, kwargs):
        expected = dict(max_num_tokens_per_dp_rank=self.capacity, token_hidden_size=5120,
                        num_ep_ranks=self.world_size, num_global_experts=384,
                        num_local_experts=384 // self.world_size)
        experts = kwargs.get("num_global_experts")
        actual = dict(expected, num_global_experts=experts,
                      num_local_experts=experts // self.world_size if type(experts) is int else None)
        if experts not in (128, 384) or kwargs != actual:
            raise ValueError("W4A8 shared LL geometry disagrees with configured capacity")
        # Request the same native cache key for both layouts. Adding a second
        # cache alias would give the native manager two destruction owners.
        buffer = self.native.get_handle(expected)
        _record_layout(experts, self.capacity, id(buffer))
        return buffer
