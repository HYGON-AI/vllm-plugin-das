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


def _agree_on_layout(group, check):
    """Keep all ranks out of DeepEP's device barrier if one rank fails setup."""
    import torch

    error = None
    try:
        status = int(check())
    except Exception as exc:
        # Publish the failure before re-raising. Otherwise peers could enter
        # clean_low_latency_buffer while this rank exits the model.
        error, status = exc, -1
    vote = torch.tensor(status, dtype=torch.int32, device="cpu")
    torch.distributed.all_reduce(vote, op=torch.distributed.ReduceOp.MIN, group=group)
    consensus = vote.item()
    if consensus < 0:
        raise RuntimeError("DeepEP shared LL layout setup failed on an EP rank") from error
    return bool(consensus)


def _pin_shared_layout(buffer, experts, capacity, group):
    """Negotiate once on the EP CPU group, before either model records a graph."""
    import torch

    if buffer in _SHARED_LAYOUTS:
        previous = _SHARED_LAYOUTS[buffer]
        if previous is None:
            return False
        if previous != (capacity, experts):
            raise RuntimeError("DeepEP shared LL geometry changed on a live buffer")
        return True

    runtime = getattr(buffer, "runtime", None)

    def supported():
        # A clean recorded during capture may never run. Keep both graphs
        # on their original layouts if the first invocation skipped warmup.
        if torch.cuda.is_current_stream_capturing():
            return False
        methods = ("get_low_latency_layout_num_experts",
                   "set_low_latency_layout_num_experts")
        if not all(callable(getattr(obj, name, None))
                   for obj in (buffer, runtime) for name in methods):
            return False
        required = buffer.get_low_latency_rdma_size_hint(capacity, 5120, 8, experts)
        return buffer.num_rdma_bytes >= required

    def pin():
        current = runtime.get_low_latency_layout_num_experts()
        if (current not in (0, experts)
                or buffer.get_low_latency_layout_num_experts() != current):
            raise RuntimeError("Conflicting DeepEP shared LL layout")
        if current == 0:
            buffer.set_low_latency_layout_num_experts(experts)
        return (runtime.get_low_latency_layout_num_experts() == experts
                and buffer.get_low_latency_layout_num_experts() == experts)

    if not _agree_on_layout(group, supported):
        _SHARED_LAYOUTS[buffer] = None
        return False
    if not _agree_on_layout(group, pin):
        raise RuntimeError("DeepEP did not apply the shared LL layout on every EP rank")
    _SHARED_LAYOUTS[buffer] = (capacity, experts)
    return True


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
        layout = shared_experts if pinned else num_experts
        topk = hf.num_experts_per_tok if pinned else entry_topk
        handle.clean_low_latency_buffer(capacity, hf.hidden_size, layout,
                                        quant_group_size=0, num_topk=topk)
        if first:
            buffer, fixed = handle, pinned
            logging.getLogger("vllm." + __name__).info(
                "HCU W4A8 model entry IPC clean executing: experts=%d "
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
