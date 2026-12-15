# SPDX-License-Identifier: Apache-2.0
"""Shared-expert scheduling on the native auxiliary stream or LL receive hook.

No IPC kernel, pinned-layout, or Down-GEMM/combine-SBO interface is required.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps

import torch

from ..environment import shared_expert_overlap_mode as shared_mode


_active = ContextVar("hcu_ct_ll_shared_forward", default=None)


class StreamBranch:
    """Reusable events for a branch joined by its caller in the same forward."""

    def __init__(self, stream):
        self.stream = stream
        self.ready = torch.cuda.Event()
        self.done = torch.cuda.Event()

    def fork(self, main):
        self.ready.record(main)

    def finish(self):
        self.done.record(self.stream)

    def join(self, main):
        self.done.wait(main)


def active_forward():
    return _active.get()


def apply_ll_overlap(kernel, kwargs):
    # OFF and AUX leave the kernel/communication path unchanged. AUX is
    # scheduled by native SharedExperts.maybe_forward_async and its wait().
    if shared_mode() != "dispatch":
        return kernel.apply(**kwargs)
    shared = kwargs["shared_experts"]
    branch = getattr(shared, "_hcu_ct_dispatch_branch", None)
    if branch is None:
        return kernel.apply(**kwargs)
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
    from vllm.v1.worker.ubatching import dbo_enabled

    shared_input = kwargs["shared_experts_input"]
    if (dbo_enabled() or shared._determine_shared_experts_order(shared_input)
            != SharedExpertsOrder.MK_INTERNAL_OVERLAPPED):
        return kernel.apply(**kwargs)
    prepare = kernel.prepare_finalize
    # Only our LL prepare installs the matching dispatch receive-hook seam.
    from .ct_w4a8_prepare import HcuCTLLPrepareAndFinalize
    if not isinstance(prepare, HcuCTLLPrepareAndFinalize):
        return kernel.apply(**kwargs)
    if shared._output[shared._output_idx] is not None:
        raise RuntimeError("DSV4.1 LL shared output slot is already occupied")
    compute = getattr(shared, "_run_layer", shared._layer)
    main = torch.cuda.current_stream(kwargs["hidden_states"].device)
    forward = LLForward(prepare, main, (branch, lambda: compute(shared_input)))
    with forward.scope():
        output = kernel.apply(**dict(kwargs, shared_experts=None))
    if forward.shared_output is None or shared._output[shared._output_idx] is not None:
        raise RuntimeError("DSV4.1 LL shared output slot disagrees with dispatch scheduling")
    shared._output[shared._output_idx] = forward.shared_output
    return output


@contextmanager
def _on_exit(cleanup):
    """Run cleanup exactly once while preserving the first failure."""
    try:
        yield
    except BaseException as error:
        try:
            cleanup()
        except Exception as cleanup_error:
            error.add_note(f"Shared expert cleanup failed: {cleanup_error}")
        raise
    else:
        cleanup()


def _drain_stream(stream, error):
    try:
        stream.synchronize()
    except Exception as cleanup_error:
        error.add_note(f"Shared expert synchronization failed: {cleanup_error}")


class LLForward:
    """Launch shared compute before dispatch recv; join before publishing output."""

    def __init__(self, prepare, main, shared):
        self.prepare = prepare
        self.main = main
        self.shared = shared
        self.shared_output = None
        self._shared_pending = False
        self._done_recorded = False

    @contextmanager
    def scope(self):
        if _active.get() is not None:
            raise RuntimeError("DSV4.1 LL overlap requires a non-reentrant forward")
        token = _active.set(self)
        try:
            with _on_exit(self._join_shared):
                yield
        finally:
            _active.reset(token)

    def _join_shared(self):
        if not self._shared_pending:
            return
        branch = self.shared[0]
        if not self._done_recorded:
            # The event may still describe a previous forward. Drain only
            # after the native receive hook has had a chance to run.
            branch.stream.synchronize()
            return
        try:
            branch.join(self.main)
        except BaseException as error:
            _drain_stream(branch.stream, error)
            raise

    def _record_done(self):
        self.shared[0].finish()
        self._done_recorded = True

    def launch_shared(self):
        branch, compute = self.shared
        branch.fork(self.main)
        with torch.cuda.stream(branch.stream):
            branch.ready.wait(branch.stream)
            self._shared_pending = True
            with _on_exit(self._record_done):
                self.shared_output = compute()

    def receive_after_shared_launch(self, hook):
        # Even a partial MLP launch must drain the outstanding LL receive.
        with _on_exit(hook):
            self.launch_shared()


def bind_shared_overlap(model):
    """Bind only admitted TP1 W4A8 target instances; Core classes stay native."""
    mode = shared_mode()
    if mode == "off":
        return
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner
    from vllm.model_executor.layers.fused_moe.runner.shared_experts import SharedExpertsOrder
    from vllm.models.deepseek_v4.amd.model import DeepseekV4MLP
    from ..quantization.ct_w4a8_method import HcuCTW4A8MoEMethod

    for runner in model.modules():
        if not isinstance(runner, MoERunner):
            continue
        method = runner.routed_experts.quant_method
        if (not isinstance(method, HcuCTW4A8MoEMethod)
                or method._backend != "deepep_low_latency"
                or method.moe.num_experts != 384):
            continue
        shared = runner.shared_experts
        if (shared is None or shared.enable_dbo or getattr(shared, "_stream", None) is None
                or hasattr(shared, "_hcu_ct_dispatch_branch")):
            continue
        if mode == "aux" and not (
                callable(getattr(runner, "_forward_impl", None))
                and callable(getattr(shared, "maybe_forward_async", None))
                and callable(getattr(shared, "wait", None))
                and callable(getattr(shared, "_determine_shared_experts_order", None))):
            continue
        layer = shared._layer
        if (type(layer) is not DeepseekV4MLP
                or layer.down_proj.reduce_results
                or getattr(layer, "shard_sequence_parallel", False)
                or any(proj.tp_size != 1 for proj in (layer.gate_up_proj, layer.down_proj))):
            continue
        shared._hcu_ct_dispatch_branch = StreamBranch(shared._stream)
        if mode == "aux":
            _bind_aux_cleanup(runner, shared)
            _bind_aux_order(shared, SharedExpertsOrder)


def _bind_aux_order(shared, order):
    from vllm import envs

    original = shared._determine_shared_experts_order

    def determine(hidden_states):
        selected = original(hidden_states)
        # Core returns MK_INTERNAL before checking its auxiliary-stream size limit.
        if (selected == order.MK_INTERNAL_OVERLAPPED and shared_mode() == "aux"
                and hidden_states is not None
                and hidden_states.shape[0] <= envs.VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD):
            return order.MULTI_STREAM_OVERLAPPED
        return selected

    shared._determine_shared_experts_order = determine


def _bind_aux_cleanup(runner, shared):
    # Core launches before the gate and consumes the result after routing.
    # Track only a successful launch within this instance's current forward.
    forward = runner._forward_impl
    launch = shared.maybe_forward_async
    idle = object()
    pending = ContextVar("hcu_ct_aux_output", default=idle)

    @wraps(launch)
    def maybe_launch(*args, **kwargs):
        idx = shared._output_idx
        if shared._output[idx] is not None:
            # Preserve Core's assertion and the previous owner's output.
            return launch(*args, **kwargs)
        try:
            started = launch(*args, **kwargs)
        except BaseException as error:
            # Either the MLP or recording its completion event can fail.
            try:
                _drain_stream(shared._stream, error)
            finally:
                shared._output[idx] = None
            raise
        if started and pending.get() is not idle:
            pending.set((idx, shared._output[idx]))
        return started

    @wraps(forward)
    def run(*args, **kwargs):
        token = pending.set(None)
        try:
            return forward(*args, **kwargs)
        except BaseException as error:
            launched = pending.get()
            if launched is not None:
                idx, output = launched
                # Core may have consumed it before a later combine failed.
                if output is not None and shared._output[idx] is output:
                    try:
                        shared.wait()
                    except Exception as cleanup_error:
                        error.add_note(f"Shared expert wait failed: {cleanup_error}")
                        _drain_stream(shared._stream, error)
                    finally:
                        shared._output[idx] = None
            raise
        finally:
            pending.reset(token)

    shared.maybe_forward_async = maybe_launch
    runner._forward_impl = run
