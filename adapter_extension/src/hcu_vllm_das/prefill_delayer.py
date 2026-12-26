# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Bounded DP prefill admission for vLLM 0.33, installed via the DAS plugin.

Like SGLang's PrefillDelayerSinglePassExecutor, every scheduling attempt votes
exactly once, including attempts with no candidate. Admission is checked after
KV capacity validation but before allocating/adopting blocks. A second vote on
the actual schedule distinguishes CPU waiting from required EP dummy forwards.
No scheduler output is discarded or rolled back. Output futures keep progressing
while prefill chunks wait for a peer, without treating a delay as KV exhaustion.
"""

from __future__ import annotations

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

import ast
import functools
from importlib import import_module
import inspect
import json
import logging
import math
import os
import textwrap
import time
from pathlib import Path
from types import MethodType, ModuleType

import torch
import torch.distributed as dist

from .environment import (
    prefill_delayer_enabled,
    prefill_delayer_max_wait_ms,
    prefill_delayer_trace_dir,
)

logger = logging.getLogger(__name__)
TARGET_MODULE = "vllm.v1.engine.core"
_ATTR = "_hcu_prefill_delayer"
_MARKER = "_hcu_prefill_delayer_applied"
_WRAPPER = "_hcu_prefill_delayer_wrapper"


class PrefillDelayerCompatibilityError(RuntimeError):
    """Raised when an expected vLLM EngineCore/Scheduler/KVCache seam drifts."""


class _PrefillDeferred(Exception):
    """Skip a RUNNING prefill without entering the KV preemption path."""


def supported_config(config: object) -> bool:
    """Support P-only TP/PP/CP=1, DP>1, AgRs or fixed DeepEP HT EP, V2 runner."""
    transfer = getattr(config, "kv_transfer_config", None)
    if getattr(transfer, "kv_role", None) != "kv_producer":
        return False
    parallel = config.parallel_config
    return bool(
        parallel.enable_expert_parallel
        and parallel.data_parallel_size > 1
        and parallel.all2all_backend
        in ("allgather_reducescatter", "deepep_high_throughput")
        and not parallel.enable_dbo
        and not getattr(parallel, "enable_eplb", False)
        and not getattr(parallel, "enable_elastic_ep", False)
        and all(
            getattr(parallel, field, 1) == 1
            for field in (
                "tensor_parallel_size",
                "pipeline_parallel_size",
                "prefill_context_parallel_size",
                "decode_context_parallel_size",
            )
        )
        and config.scheduler_config.prefill_schedule_interval == 1
        and uses_gpu_model_runner(config)
    )


class PrefillDelayer:
    """One controller per DP EngineCore; all collectives use its CPU group."""

    def __init__(
        self,
        group,
        rank: int,
        size: int,
        max_wait_ms: float,
        trace_dir: str | None = None,
        clock=time.monotonic,
    ):
        if not math.isfinite(max_wait_ms) or max_wait_ms < 0:
            raise ValueError("prefill delayer max wait must be finite and nonnegative")
        self.group, self.rank, self.size = group, rank, size
        self.max_wait_us = round(max_wait_ms * 1000)
        self.clock = clock
        self.wait_started = None
        self.epoch = 0
        self.active = False
        self.voted = False
        self.finalized = False
        self.global_tokens = 0
        # A request admitted by timeout must be able to finish its long prompt
        # without paying the same timeout for every subsequent chunk.
        self.unpaired_requests: set[str] = set()
        self.trace = None
        self.counts = dict(passes=0, delayed=0, timeouts=0, real=0, dummy=0, idle=0)
        if trace_dir:
            Path(trace_dir).mkdir(parents=True, exist_ok=True)
            self.trace = open(
                Path(trace_dir) / f"rank-{rank}-pid-{os.getpid()}.jsonl",
                "a",
                buffering=1,
            )

    def _gather(self, phase: int, value: int, elapsed_us: int = 0):
        vote = torch.tensor(
            [self.epoch, phase, value, elapsed_us, self.max_wait_us],
            dtype=torch.int64,
            device="cpu",
        )
        received = [torch.empty_like(vote) for _ in range(self.size)]
        with torch.profiler.record_function("hcu_prefill_delayer.agree"):
            dist.all_gather(received, vote, group=self.group)
        rows = [tensor.tolist() for tensor in received]
        if any(
            row[0] != self.epoch or row[1] != phase or row[4] != self.max_wait_us
            for row in rows
        ):
            raise RuntimeError(f"prefill delayer protocol/config mismatch: {rows}")
        return rows

    def begin(self):
        if self.active:
            raise RuntimeError("nested prefill delayer scheduling pass")
        self.epoch += 1
        self.active, self.voted, self.finalized = True, False, False
        self.global_tokens = 0
        self.event = dict(epoch=self.epoch, rank=self.rank)

    def negotiate(self, ready: bool) -> bool:
        if self.voted:
            return self.allowed
        if not self.active:
            raise RuntimeError("prefill admission outside EngineCore step")
        now = self.clock()
        elapsed = (
            0
            if self.wait_started is None
            else max(0, round((now - self.wait_started) * 1_000_000))
        )
        rows = self._gather(0, int(ready), elapsed)
        votes = [bool(row[2]) for row in rows]
        waited = max(row[3] for row in rows)
        if all(votes):
            self.allowed, reason = True, "all_ready"
            self.wait_started = None
        elif not any(votes):
            self.allowed, reason = True, "none_ready"
            self.wait_started = None
        elif waited >= self.max_wait_us:
            self.allowed, reason = True, "timeout"
            self.wait_started = None
            self.counts["timeouts"] += 1
        else:
            self.allowed, reason = False, "wait"
            if self.wait_started is None:
                self.wait_started = now
            self.counts["delayed"] += 1
        self.voted = True
        self.event.update(
            ready=votes,
            allowed=self.allowed,
            reason=reason,
            waited_ms=waited / 1000,
        )
        return self.allowed

    def finalize(self, tokens: int):
        if self.finalized:
            raise RuntimeError("prefill delayer schedule finalized twice")
        if not self.voted:
            self.negotiate(False)
        rows = self._gather(1, tokens)
        actual = [row[2] for row in rows]
        self.global_tokens = sum(actual)
        self.finalized = True
        action = "real" if tokens else "dummy" if self.global_tokens else "idle"
        self.counts["passes"] += 1
        self.counts[action] += 1
        self.event.update(tokens=actual, action=action, monotonic=self.clock())
        if self.trace and (any(self.event["ready"]) or self.global_tokens):
            self.trace.write(json.dumps(self.event) + "\n")

    def end(self):
        self.active = False

    def close(self):
        trace = self.trace
        self.trace = None
        if trace is not None:
            trace.close()


def _allow_prefill(manager, request, num_new_tokens):
    controller = getattr(manager, _ATTR, None)
    if controller is None or not controller.active or num_new_tokens <= 0:
        return True
    status = request.status.name
    if status == "RUNNING":
        if request.is_prefill_chunk:
            allowed = controller.negotiate(True)
            # vLLM can admit several tiny chunks in one token-budget-limited
            # schedule. Their remaining long prefills are RUNNING next time,
            # so blindly copying SGLang's chunk bypass still skews DP rounds.
            # Once a RUNNING chunk is released by timeout (e.g. an initially
            # paired shorter peer finished first), exempt its remaining chunks
            # until the request completes.
            if allowed:
                event = getattr(controller, "event", None)
                if isinstance(event, dict) and event.get("reason") == "timeout":
                    controller.unpaired_requests.add(request.request_id)
            elif request.request_id not in controller.unpaired_requests:
                raise _PrefillDeferred
        return True
    if status in ("WAITING", "PREEMPTED"):
        allowed = controller.negotiate(True)
        if allowed:
            event = getattr(controller, "event", None)
            if isinstance(event, dict) and event.get("reason") == "timeout":
                controller.unpaired_requests.add(request.request_id)
            else:
                controller.unpaired_requests.discard(request.request_id)
        return allowed
    return True


def _has_requests(engine, predicate):
    result = predicate()
    controller = getattr(engine, _ATTR)
    if not result and not controller.finalized:
        # Must happen BEFORE waiting for an old future. The peer may need our
        # CPU vote before it can submit the forward completing that future.
        controller.finalize(0)
    return result


def _compile_bound(original, transform, helpers):
    """Compile an audited method in memory; never rewrite vLLM source files."""
    function = original.__func__
    if function.__closure__:
        raise PrefillDelayerCompatibilityError(
            "prefill delayer cannot rewrite a closure"
        )
    lines, start = inspect.getsourcelines(function)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    definition = tree.body[0]
    definition.decorator_list = []
    transform(tree)
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, start - 1)
    namespace = dict(function.__globals__)
    namespace.update(helpers)
    exec(compile(tree, function.__code__.co_filename, "exec"), namespace)
    rewritten = functools.update_wrapper(namespace[definition.name], function)
    return MethodType(rewritten, original.__self__)


def _guard_allocation(tree):
    # 0.36 folds watermark and full-sequence shortfall into a deficit.
    # Negotiate only after Core can admit the request, including reclaim.
    condition = ast.parse(
        "deficit > 0 and (self.reclaim_blocks is None or any(new_computed_block_list) "
        "or not self.reclaim_blocks(request.request_id, deficit, "
        "available_blocks - watermark_blocks))", mode="eval"
    ).body
    anchors = [
        node for node in tree.body[0].body
        if isinstance(node, ast.If) and ast.dump(node.test) == ast.dump(condition)
    ]
    if len(anchors) != 1 or not (
        len(anchors[0].body) == 1
        and isinstance(anchors[0].body[0], ast.Return)
        and isinstance(anchors[0].body[0].value, ast.Constant)
        and anchors[0].body[0].value.value is None
    ):
        raise PrefillDelayerCompatibilityError(
            "prefill delayer KV admission anchor changed"
        )
    guard = ast.parse(
        "if not _hcu_allow_prefill(self, request, num_new_tokens):\n    return None"
    ).body[0]
    ast.copy_location(guard, anchors[0])
    for parent in ast.walk(tree):
        for _, value in ast.iter_fields(parent):
            if isinstance(value, list) and anchors[0] in value:
                value.insert(value.index(anchors[0]) + 1, guard)
                return
    raise PrefillDelayerCompatibilityError(
        "prefill delayer KV admission parent missing"
    )


def _guard_step(tree):
    queued = tree.body[0].name == "step_with_batch_queue"
    predicate = "self.scheduler.should_schedule" if queued else "self.scheduler.has_requests"

    class Rewrite(ast.NodeTransformer):
        count = 0

        def visit_Call(self, node):
            if (
                ast.dump(node.func)
                == ast.dump(ast.parse(predicate, mode="eval").body)
                and not node.args
                and not node.keywords
            ):
                self.count += 1
                return ast.copy_location(
                    ast.Call(
                        func=ast.Name(id="_hcu_has_requests", ctx=ast.Load()),
                        args=[ast.Name(id="self", ctx=ast.Load()), node.func],
                        keywords=[],
                    ),
                    node,
                )
            return self.generic_visit(node)

    rewrite = Rewrite()
    rewrite.visit(tree)
    expected = {"step": 1, "step_with_batch_queue": 2}.get(tree.body[0].name)
    if rewrite.count != expected:
        raise PrefillDelayerCompatibilityError(
            "prefill delayer EngineCore step contract changed"
        )


def _guard_running_chunks(tree):
    anchors = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.With)
        and len(node.items) == 1
        and isinstance(node.items[0].context_expr, ast.Call)
        and ast.dump(node.items[0].context_expr)
        == ast.dump(
            ast.parse(
                'record_function_or_nullcontext("schedule: allocate_slots")',
                mode="eval",
            ).body
        )
    ]
    if len(anchors) != 1:
        raise PrefillDelayerCompatibilityError(
            "prefill delayer RUNNING allocation anchor changed"
        )
    anchor = anchors[0]
    calls = [node for node in ast.walk(anchor) if isinstance(node, ast.Call)]
    for expression in ("self.kv_cache_manager.allocate_slots", "self._preempt_request"):
        expected = ast.dump(ast.parse(expression, mode="eval").body)
        if sum(ast.dump(node.func) == expected for node in calls) != 1:
            raise PrefillDelayerCompatibilityError(
                "prefill delayer RUNNING preemption contract changed"
            )
    handler = ast.ExceptHandler(
        type=ast.Name(id="_HcuPrefillDeferred", ctx=ast.Load()),
        name=None,
        body=ast.parse("req_index += 1\ncontinue").body,
    )
    guarded = ast.copy_location(
        ast.Try(body=[anchor], handlers=[handler], orelse=[], finalbody=[]), anchor
    )
    for parent in ast.walk(tree):
        for _, value in ast.iter_fields(parent):
            if isinstance(value, list) and anchor in value:
                value[value.index(anchor)] = guarded
                return
    raise PrefillDelayerCompatibilityError(
        "prefill delayer RUNNING allocation parent missing"
    )


def _compile_schedule(original):
    return _compile_bound(
        original, _guard_running_chunks, {"_HcuPrefillDeferred": _PrefillDeferred}
    )


def install(engine, max_wait_ms: float, trace_dir: str | None = None):
    """Install per-instance hooks after DP initialization and model warmup."""
    if hasattr(engine, _ATTR):
        return
    controller = PrefillDelayer(
        engine.dp_group, engine.dp_rank, engine.dp_size, max_wait_ms, trace_dir
    )
    manager = engine.scheduler.kv_cache_manager
    # Validate/compile every source-dependent hook before mutating the instance.
    allocate = _compile_bound(
        manager.allocate_slots,
        _guard_allocation,
        {"_hcu_allow_prefill": _allow_prefill},
    )
    step = _compile_bound(
        engine.step_fn, _guard_step, {"_hcu_has_requests": _has_requests}
    )
    schedule = _compile_schedule(engine.scheduler.schedule)
    dummy = engine.execute_dummy_batch
    unfinished = engine._has_global_unfinished_reqs

    @functools.wraps(schedule)
    def schedule_with_agreement(*args, **kwargs):
        output = schedule(*args, **kwargs)
        controller.finalize(output.total_num_scheduled_tokens)
        return output

    @functools.wraps(step)
    def step_with_delayer():
        controller.begin()
        try:
            # Deferred sampling short-circuits both scheduler predicates.
            # Cast the idle vote before the queued future can block.
            if getattr(engine, "deferred_step", None) is not None:
                controller.finalize(0)
            result = step()
            if not controller.finalized:
                raise RuntimeError("EngineCore step bypassed prefill agreement")
            return result
        finally:
            controller.unpaired_requests.intersection_update(
                getattr(engine.scheduler, "requests", {})
            )
            controller.end()

    @functools.wraps(dummy)
    def dummy_if_peer_runs():
        if controller.global_tokens:
            return dummy()
        # Preserve the busy loop's input polling, future completion, wave and
        # pause consensus, while avoiding an all-idle GPU forward.
        return None

    @functools.wraps(unfinished)
    def unfinished_with_pending_outputs(local_unfinished):
        return unfinished(
            local_unfinished
            or bool(engine.batch_queue)
            or engine.scheduler.has_requests()
        )

    setattr(engine, _ATTR, controller)
    setattr(manager, _ATTR, controller)
    manager.allocate_slots = allocate
    engine.scheduler.schedule = schedule_with_agreement
    engine.step_fn = step_with_delayer
    engine.execute_dummy_batch = dummy_if_peer_runs
    engine._has_global_unfinished_reqs = unfinished_with_pending_outputs
    shutdown = getattr(engine, "shutdown", None)
    if callable(shutdown):
        @functools.wraps(shutdown)
        def shutdown_with_delayer(*args, **kwargs):
            try:
                return shutdown(*args, **kwargs)
            finally:
                controller.close()

        engine.shutdown = shutdown_with_delayer
    logger.info(
        "HCU prefill delayer enabled: DP rank %s/%s, max_wait_ms=%s",
        engine.dp_rank,
        engine.dp_size,
        max_wait_ms,
    )


def _validate_config(vllm_config: object) -> None:
    role = getattr(
        getattr(vllm_config, "kv_transfer_config", None), "kv_role", None
    )
    if role == "kv_producer" and not supported_config(vllm_config):
        raise ValueError(
            "HCU prefill delayer requires P-only TP/PP/PCP/DCP=1, DP>1, EP, "
            "all2all backend allgather_reducescatter or deepep_high_throughput, "
            "V2 runner, no DBO/EPLB, prefill interval=1"
        )


def _ensure_installed(engine: object, vllm_config: object) -> bool:
    if hasattr(engine, _ATTR):
        return False
    if not prefill_delayer_enabled():
        return False
    _validate_config(vllm_config)
    if supported_config(vllm_config):
        install(
            engine,
            prefill_delayer_max_wait_ms(),
            prefill_delayer_trace_dir(),
        )
        return True
    return False


def apply_to_module(module: ModuleType) -> bool:
    """Attach the opt-in DP prefill delayer hooks to DPEngineCoreProc."""
    if not isinstance(module, ModuleType) or module.__name__ != TARGET_MODULE:
        raise PrefillDelayerCompatibilityError(
            f"prefill delayer requires module {TARGET_MODULE}"
        )
    proc = getattr(module, "DPEngineCoreProc", None)
    if not isinstance(proc, type):
        raise PrefillDelayerCompatibilityError(
            f"{TARGET_MODULE}.DPEngineCoreProc is unavailable"
        )
    original_init = getattr(proc, "__init__", None)
    if not callable(original_init):
        raise PrefillDelayerCompatibilityError(
            f"{TARGET_MODULE}.DPEngineCoreProc.__init__ is unavailable"
        )
    original_run = getattr(proc, "run_busy_loop", None)
    if not callable(original_run):
        raise PrefillDelayerCompatibilityError(
            f"{TARGET_MODULE}.DPEngineCoreProc.run_busy_loop is unavailable"
        )
    if (
        getattr(module, _MARKER, False)
        and getattr(original_init, _WRAPPER, False)
        and getattr(original_run, _WRAPPER, False)
    ):
        return False
    params = tuple(inspect.signature(original_init).parameters)
    if params[:2] != ("self", "vllm_config"):
        raise PrefillDelayerCompatibilityError(
            f"{TARGET_MODULE}.DPEngineCoreProc.__init__ signature changed: {params}"
        )
    run_params = tuple(inspect.signature(original_run).parameters)
    if not run_params or run_params[0] != "self":
        raise PrefillDelayerCompatibilityError(
            f"{TARGET_MODULE}.DPEngineCoreProc.run_busy_loop signature changed: {run_params}"
        )

    @functools.wraps(original_init)
    def init(self, vllm_config, *args, **kwargs):
        if prefill_delayer_enabled():
            _validate_config(vllm_config)
        result = original_init(self, vllm_config, *args, **kwargs)
        _ensure_installed(self, vllm_config)
        return result

    @functools.wraps(original_run)
    def run_busy_loop(self, *args, **kwargs):
        # Default vLLM spawn children activate plugins inside EngineCore.__init__,
        # after DPEngineCoreProc.__init__ has already entered its original frame.
        # Ensure validation and installation complete before the first loop step.
        _ensure_installed(self, self.vllm_config)
        return original_run(self, *args, **kwargs)

    setattr(init, _WRAPPER, True)
    setattr(run_busy_loop, _WRAPPER, True)
    proc.__init__ = init
    proc.run_busy_loop = run_busy_loop
    setattr(module, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    target = import_module(TARGET_MODULE) if module is None else module
    return apply_to_module(target)
