# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Mooncake PD stability fixes and Qwen4Exp QSA BLHNC layout for vLLM 0.33.

Adapts v0.28.1 plugin fixes (a72edcd, a6f9f0d, e87fd99) onto vLLM 0.33's
Core MooncakeConnector without mutating Core files:
1. Select ``BLHNC`` layout when Qwen4Exp QSA is active (QSA supports only
   block-first ``BLNHC``/``BLHNC``, while Mooncake requires contiguous
   per-layer ``[H, N, C]`` pages).
2. Surface exceptions from fire-and-forget ``run_coroutine_threadsafe`` tasks
   (``_start_load_kv``, ``record_send_reqs``) via ``_watch_bg_coroutine``.
3. Make ``get_finished()`` non-blocking across engine steps using reusable
   Futures with bounded poll timeout and throttled stall logging.
4. Guard ``record_send_reqs()`` against dropped ``transfer_id`` entries so
   producer KV blocks are never pinned indefinitely.
5. Track finished/abandoned decode request IDs in a bounded map so stale
   peer receive failures do not pollute live failure counters or abort
   already-completed requests.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Collection, Coroutine
from concurrent.futures import Future as CFuture
from concurrent.futures import TimeoutError as CFutureTimeoutError
import functools
from importlib import import_module
import logging
import os
import time
from types import ModuleType
from typing import Any

from .environment import _MASTER_SWITCH, _flag

logger = logging.getLogger(f"vllm.{__name__}")

TARGET_MODULE = "vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector"
_MARKER = "_hcu_mooncake_pd_applied"
_WRAPPER = "_hcu_mooncake_pd_wrapper"

_POLL_TIMEOUT_S = 0.05
_POLL_STALL_LOG_INTERVAL_S = 10.0
_ABANDONED_PRUNE_AT = 1024
_ABANDONED_MAX = 65536


class MooncakePDCompatibilityError(RuntimeError):
    """Raised when vLLM's MooncakeConnector seams drift unexpectedly."""


def _uses_qwen4_exp_qsa(model_config: Any) -> bool:
    """Match Qwen4Exp's QSA activation rule."""
    if os.environ.get("VLLM_HCU_DISABLE_QSA", "0") == "1":
        return False
    hf_config = getattr(model_config, "hf_text_config", None) or getattr(
        model_config, "hf_config", None
    )
    return getattr(hf_config, "indexer_n_heads", None) is not None


def _watch_bg_coroutine(fut: CFuture, what: str) -> CFuture:
    """Attach an exception logger to a fire-and-forget threadsafe future."""

    def _report(done: CFuture) -> None:
        if done.cancelled():
            return
        exc = done.exception()
        if exc is not None:
            logger.error(
                "Mooncake background coroutine %s failed; the peer will now "
                "block until VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT expires: %r",
                what,
                exc,
                exc_info=exc,
            )

    fut.add_done_callback(_report)
    return fut


def _abandoned_retention_seconds() -> float:
    try:
        from vllm import envs

        abort_timeout = float(getattr(envs, "VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT", 480))
    except Exception:
        abort_timeout = 480.0
    return 2.0 * abort_timeout + 300.0


def _ensure_worker_state(worker: Any) -> None:
    if not hasattr(worker, "_hcu_pending_polls"):
        worker._hcu_pending_polls = {}
    if not hasattr(worker, "_hcu_poll_started_at"):
        worker._hcu_poll_started_at = {}
    if not hasattr(worker, "_hcu_poll_stall_logged_at"):
        worker._hcu_poll_stall_logged_at = {}
    if not hasattr(worker, "_hcu_abandoned_pull_reqs"):
        worker._hcu_abandoned_pull_reqs = {}
    if not hasattr(worker, "_hcu_abandoned_retention_s"):
        worker._hcu_abandoned_retention_s = _abandoned_retention_seconds()


def _submit_poll(
    worker: Any,
    name: str,
    coro_factory: Callable[[], Coroutine[Any, Any, set[str]]],
    loop: asyncio.AbstractEventLoop,
) -> None:
    _ensure_worker_state(worker)
    if name in worker._hcu_pending_polls:
        return
    worker._hcu_pending_polls[name] = asyncio.run_coroutine_threadsafe(
        coro_factory(), loop
    )
    worker._hcu_poll_started_at[name] = time.monotonic()


def _collect_poll(
    worker: Any,
    name: str,
    *,
    timeout_s: float = _POLL_TIMEOUT_S,
    stall_interval_s: float = _POLL_STALL_LOG_INTERVAL_S,
) -> set[str] | None:
    _ensure_worker_state(worker)
    fut = worker._hcu_pending_polls.get(name)
    if fut is None:
        return None
    try:
        result = fut.result(timeout=timeout_s)
    except CFutureTimeoutError:
        now = time.monotonic()
        last_logged = worker._hcu_poll_stall_logged_at.get(name, 0.0)
        if now - last_logged >= stall_interval_s:
            waited = now - worker._hcu_poll_started_at.get(name, now)
            worker._hcu_poll_stall_logged_at[name] = now
            logger.warning(
                "Rank %s: Mooncake %s poll pending for %.1fs -- the "
                "connector event loop is not making progress. Engine steps "
                "continue, but KV completions are reported late.",
                getattr(worker, "tp_rank", "?"),
                name,
                waited,
            )
        return None
    except BaseException:
        worker._hcu_pending_polls.pop(name, None)
        worker._hcu_poll_started_at.pop(name, None)
        worker._hcu_poll_stall_logged_at.pop(name, None)
        raise
    worker._hcu_pending_polls.pop(name, None)
    worker._hcu_poll_started_at.pop(name, None)
    worker._hcu_poll_stall_logged_at.pop(name, None)
    return result


def note_finished_requests(worker: Any, finished_req_ids: Collection[str]) -> None:
    """Record finished/aborted decode requests in a bounded retention map."""
    if getattr(worker, "is_kv_producer", False):
        return
    _ensure_worker_state(worker)
    abandoned: dict[str, float] = worker._hcu_abandoned_pull_reqs
    if finished_req_ids:
        now = time.monotonic()
        for req_id in finished_req_ids:
            abandoned[req_id] = now
    prune_at = getattr(worker, "_ABANDONED_PRUNE_AT", _ABANDONED_PRUNE_AT)
    if len(abandoned) <= prune_at:
        return
    retention = getattr(
        worker, "_hcu_abandoned_retention_s", _abandoned_retention_seconds()
    )
    cutoff = time.monotonic() - retention
    for req_id, noted_at in list(abandoned.items()):
        if noted_at < cutoff:
            del abandoned[req_id]
    max_entries = getattr(worker, "_ABANDONED_MAX", _ABANDONED_MAX)
    overflow = len(abandoned) - max_entries
    if overflow > 0:
        oldest = sorted(abandoned.items(), key=lambda kv: kv[1])
        for req_id, _ in oldest[:overflow]:
            del abandoned[req_id]


def apply_to_module(module: ModuleType) -> bool:
    if not isinstance(module, ModuleType) or module.__name__ != TARGET_MODULE:
        raise MooncakePDCompatibilityError(
            f"Mooncake PD patch requires module {TARGET_MODULE}"
        )
    connector_cls = getattr(module, "MooncakeConnector", None)
    worker_cls = getattr(module, "MooncakeConnectorWorker", None)
    if not isinstance(connector_cls, type) or not isinstance(worker_cls, type):
        raise MooncakePDCompatibilityError(
            f"{TARGET_MODULE} missing MooncakeConnector or MooncakeConnectorWorker"
        )
    if getattr(module, _MARKER, False):
        return False

    orig_layout_raw = connector_cls.__dict__.get("get_required_kvcache_layout")
    if not isinstance(orig_layout_raw, classmethod):
        raise MooncakePDCompatibilityError(
            "MooncakeConnector.get_required_kvcache_layout is not a classmethod"
        )
    orig_layout_fn = orig_layout_raw.__func__

    orig_conn_get_finished = getattr(connector_cls, "get_finished", None)
    orig_conn_get_results = getattr(connector_cls, "get_transfer_results", None)
    orig_worker_get_finished = getattr(worker_cls, "get_finished", None)
    orig_worker_start_load = getattr(worker_cls, "start_load_kv", None)
    orig_worker_record_send = getattr(worker_cls, "record_send_reqs", None)
    orig_worker_handle_failed = getattr(worker_cls, "_handle_failed_recv", None)
    if not all(
        callable(fn)
        for fn in (
            orig_conn_get_finished,
            orig_worker_get_finished,
            orig_worker_start_load,
            orig_worker_record_send,
            orig_worker_handle_failed,
        )
    ):
        raise MooncakePDCompatibilityError(
            "MooncakeConnector/Worker methods drifted from expected vLLM 0.33 API"
        )

    # 1. Qwen4Exp QSA BLHNC layout selection (a72edcd).
    @functools.wraps(orig_layout_fn)
    def get_required_kvcache_layout(cls, vllm_config):
        if not _flag(_MASTER_SWITCH, default=True):
            return orig_layout_fn(cls, vllm_config)
        model_config = getattr(vllm_config, "model_config", None)
        if model_config is None or getattr(model_config, "use_mla", False):
            return orig_layout_fn(cls, vllm_config)
        if _uses_qwen4_exp_qsa(model_config):
            logger.info(
                "HCU MooncakeConnector setting KV cache layout to BLHNC for "
                "Qwen4Exp QSA heterogeneous TP-safe KV transfer."
            )
            return "BLHNC"
        return orig_layout_fn(cls, vllm_config)

    # 2. Connector-level forwarding of finished_req_ids (e87fd99).
    @functools.wraps(orig_conn_get_finished)
    def conn_get_finished(self, finished_req_ids: set[str]):
        if _flag(_MASTER_SWITCH, default=True) and self.connector_worker is not None:
            note_finished_requests(self.connector_worker, finished_req_ids or ())
        return orig_conn_get_finished(self, finished_req_ids)

    if callable(orig_conn_get_results):
        @functools.wraps(orig_conn_get_results)
        def conn_get_transfer_results(self, finished_req_ids: set[str]):
            if _flag(_MASTER_SWITCH, default=True) and self.connector_worker is not None:
                note_finished_requests(self.connector_worker, finished_req_ids or ())
            return orig_conn_get_results(self, finished_req_ids)

        setattr(conn_get_transfer_results, _WRAPPER, True)
        connector_cls.get_transfer_results = conn_get_transfer_results

    # 3. Non-blocking cross-step reusable polls in worker.get_finished (a6f9f0d).
    @functools.wraps(orig_worker_get_finished)
    def worker_get_finished(self):
        if not _flag(_MASTER_SWITCH, default=True):
            return orig_worker_get_finished(self)
        if not self.is_kv_producer:
            _submit_poll(
                self, "recv", self.fetch_finished_recving_reqs, self.receiver_loop
            )
        if not self.is_kv_consumer:
            _submit_poll(
                self, "send", self.fetch_finished_sending_reqs, self.sender_loop
            )
        finished_recving_reqs = _collect_poll(self, "recv") or set()
        finished_sending_reqs = _collect_poll(self, "send") or set()
        if finished_sending_reqs or finished_recving_reqs:
            logger.debug(
                "Rank %s, get_finished: %s requests done sending "
                "and %s requests done recving",
                getattr(self, "tp_rank", "?"),
                len(finished_sending_reqs),
                len(finished_recving_reqs),
            )
        return finished_sending_reqs or None, finished_recving_reqs or None

    # 4. Watch fire-and-forget background coroutines in start_load_kv (a6f9f0d).
    @functools.wraps(orig_worker_start_load)
    def worker_start_load_kv(self, metadata):
        if not _flag(_MASTER_SWITCH, default=True):
            return orig_worker_start_load(self, metadata)
        if not self.is_kv_producer and metadata.reqs_to_recv:
            _watch_bg_coroutine(
                asyncio.run_coroutine_threadsafe(
                    self._start_load_kv(metadata.reqs_to_recv), self.receiver_loop
                ),
                "_start_load_kv",
            )
        if not self.is_kv_consumer and (
            metadata.reqs_to_send or metadata.reqs_not_processed
        ):
            _watch_bg_coroutine(
                asyncio.run_coroutine_threadsafe(
                    self.record_send_reqs(metadata), self.sender_loop
                ),
                "record_send_reqs",
            )

    # 5. Defensive record_send_reqs against dropped transfer_ids (a6f9f0d).
    @functools.wraps(orig_worker_record_send)
    async def worker_record_send_reqs(self, metadata):
        if not _flag(_MASTER_SWITCH, default=True):
            return await orig_worker_record_send(self, metadata)
        from vllm import envs

        send_meta_cls = getattr(module, "SendBlockMeta")
        for p_req_id, (transfer_id, block_ids) in metadata.reqs_to_send.items():
            if block_ids:
                send_meta = self.reqs_need_send.get(transfer_id)
                if send_meta is None:
                    logger.warning(
                        "Mooncake record_send_reqs: no pending send entry for "
                        "transfer_id=%s (req %s); freeing its blocks without "
                        "sending. A consumer waiting on this transfer will "
                        "report a failed KV load.",
                        transfer_id,
                        p_req_id,
                    )
                    self.finished_sending_reqs.add(p_req_id)
                    continue
                send_meta.p_req_id = p_req_id
                send_meta.local_block_ids = block_ids
                send_meta.expire_time = (
                    time.perf_counter() + envs.VLLM_MOONCAKE_ABORT_REQUEST_TIMEOUT
                )
                send_meta.ready.set()
            else:
                if transfer_id not in self.reqs_need_send:
                    self.reqs_need_send[transfer_id] = send_meta_cls(
                        p_req_id=p_req_id,
                        transfer_id=transfer_id,
                        local_block_ids=[],
                        ready=asyncio.Event(),
                    )
        for transfer_id in metadata.reqs_not_processed:
            send_meta = self.reqs_need_send.pop(transfer_id, None)
            if send_meta is not None:
                assert not send_meta.ready.is_set()

    # 6. Separate stale (already finished/aborted) vs live recv errors (e87fd99).
    @functools.wraps(orig_worker_handle_failed)
    def worker_handle_failed_recv(self, pull_metas, req_ids, reason):
        if not _flag(_MASTER_SWITCH, default=True):
            return orig_worker_handle_failed(self, pull_metas, req_ids, reason)
        _ensure_worker_state(self)
        abandoned = self._hcu_abandoned_pull_reqs
        live_err_reqs = []
        stale_err_reqs = []
        for req_id in req_ids:
            pull_meta = pull_metas.get(req_id)
            if (
                pull_meta is None
                or not any(group for group in pull_meta.local_block_ids)
                or pull_meta.d_req_id in abandoned
            ):
                stale_err_reqs.append(req_id)
            else:
                live_err_reqs.append(req_id)
        if stale_err_reqs:
            logger.warning(
                "Ignoring stale Mooncake KV receive error for %s: %s. The "
                "requests are finished/aborted, notification-only, or "
                "unknown locally, so the failure is not propagated.",
                stale_err_reqs,
                reason,
            )
            for req_id in stale_err_reqs:
                pull_meta = pull_metas.get(req_id)
                if pull_meta is None:
                    continue
                has_blocks = any(group for group in pull_meta.local_block_ids)
                if pull_meta.pull_tasks_count > 1:
                    pull_meta.pull_tasks_count -= 1
                    continue
                pull_metas.pop(req_id, None)
                pull_meta.pull_tasks_count = 0
                if has_blocks:
                    self.finished_recving_reqs.add(pull_meta.d_req_id)
        if live_err_reqs:
            return orig_worker_handle_failed(self, pull_metas, live_err_reqs, reason)

    setattr(get_required_kvcache_layout, _WRAPPER, True)
    setattr(conn_get_finished, _WRAPPER, True)
    setattr(worker_get_finished, _WRAPPER, True)
    setattr(worker_start_load_kv, _WRAPPER, True)
    setattr(worker_record_send_reqs, _WRAPPER, True)
    setattr(worker_handle_failed_recv, _WRAPPER, True)

    connector_cls.get_required_kvcache_layout = classmethod(get_required_kvcache_layout)
    connector_cls.get_finished = conn_get_finished
    worker_cls.note_finished_requests = note_finished_requests
    worker_cls.get_finished = worker_get_finished
    worker_cls.start_load_kv = worker_start_load_kv
    worker_cls.record_send_reqs = worker_record_send_reqs
    worker_cls._handle_failed_recv = worker_handle_failed_recv
    setattr(module, _MARKER, True)
    return True


def apply(module: ModuleType | None = None) -> bool:
    target = import_module(TARGET_MODULE) if module is None else module
    return apply_to_module(target)
