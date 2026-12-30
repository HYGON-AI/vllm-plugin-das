# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Cross-layer async UVA PLE prefetch stream for Qwen4Exp HCU on vLLM 0.33.

Ported from vLLM 0.28.1 ``patch_qwen4_exp_ple_prefetch.py`` and
``patch_qwen4_exp_ple_cudagraph.py`` onto vLLM 0.33.0's
``Qwen4ExpPLEPinnedHostEmbedding`` + ``direct_register_custom_op`` contract.

Enable with ``VLLM_HCU_PLE_PREFETCH_STREAM=1``.
"""

from __future__ import annotations

import functools
import logging
import os
import threading
from types import ModuleType
from weakref import WeakSet

import torch

try:
    from vllm.logger import init_logger

    logger = init_logger(__name__)
except Exception:
    logger = logging.getLogger(__name__)

ENV_VAR = "VLLM_HCU_PLE_PREFETCH_STREAM"
_TRUTHY = frozenset({"1", "true", "yes", "on"})

_INSTALLED = False
_CUSTOM_OPS_REGISTERED = False
_PREFETCH_OWNERS: WeakSet[object] = WeakSet()
_INSTALL_LOCK = threading.Lock()

_MODEL_MARKER = "_hcu_vllm_das_ple_prefetch_applied"
_PLE_MARKER = "_hcu_vllm_das_ple_prefetch_applied"
_CG_MARKER = "_hcu_vllm_das_ple_cudagraph_applied"


def ple_prefetch_enabled() -> bool:
    return os.environ.get(ENV_VAR, "0").strip().lower() in _TRUTHY


def _register_env_var() -> None:
    try:
        from vllm import envs as vllm_envs
    except Exception:
        return
    env_map = getattr(vllm_envs, "environment_variables", None)
    if isinstance(env_map, dict) and ENV_VAR not in env_map:
        env_map[ENV_VAR] = ple_prefetch_enabled


def _get_ple_owner(layer_name: str):
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    ngram = getattr(layer, "ple_embedding", None)
    if ngram is None:
        raise TypeError(f"{layer_name} is not a Qwen4Exp PLE owner")
    return ngram


def _ensure_prefetch_state(ngram) -> None:
    if getattr(ngram, "_hcu_prefetch_ready", False):
        return
    lock = getattr(ngram, "_hcu_prefetch_alloc_lock", None)
    if lock is None:
        lock = threading.Lock()
        ngram._hcu_prefetch_alloc_lock = lock
    with lock:
        if getattr(ngram, "_hcu_prefetch_ready", False):
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"PLE prefetch workspace for {ngram.layer_name} must be "
                "allocated eagerly before CUDA graph capture"
            )
        embedding = ngram.ngram_embedding
        device = embedding._uva_weight.device
        max_tokens = int(getattr(ngram, "max_total_tokens", 0) or 0)
        if max_tokens <= 0:
            max_tokens = int(getattr(embedding, "_prefetch_rows", 0) or 0)
        etp_dp = int(getattr(embedding, "etp_data_parallel_size", 1) or 1)
        rows_cap = max(max_tokens * etp_dp, int(getattr(embedding, "_prefetch_rows", 0) or 0))
        lookup_dtype = embedding.embedding_method.lookup_dtype(embedding)

        ngram._hcu_prefetch_stream = torch.cuda.Stream(device=device)
        ngram._hcu_prefetch_fork_event = torch.cuda.Event()
        ngram._hcu_prefetch_done_event = torch.cuda.Event()
        ngram._hcu_prefetch_ids_buffer = torch.empty(
            (max_tokens, ngram.ngram_heads), dtype=torch.int64, device=device
        )
        ngram._hcu_prefetch_rows_buffer = torch.empty(
            (rows_cap, ngram.ngram_heads, ngram.head_dim),
            dtype=lookup_dtype,
            device=device,
        )
        ngram._hcu_prefetch_pending = False
        ngram._hcu_prefetch_ready = True
        _PREFETCH_OWNERS.add(ngram)

        ws_bytes = (
            ngram._hcu_prefetch_ids_buffer.numel()
            * ngram._hcu_prefetch_ids_buffer.element_size()
            + ngram._hcu_prefetch_rows_buffer.numel()
            * ngram._hcu_prefetch_rows_buffer.element_size()
        )
        logger.info(
            "Qwen4Exp PLE UVA prefetch active: %.3f MiB workspace for %s "
            "(ids=%s, rows=%s)",
            ws_bytes / (1024**2),
            ngram.layer_name,
            tuple(ngram._hcu_prefetch_ids_buffer.shape),
            tuple(ngram._hcu_prefetch_rows_buffer.shape),
        )


def _start_prefetch_impl(
    ngram,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> None:
    from vllm.forward_context import get_forward_context, is_forward_context_available
    from vllm.models.qwen4_exp.amd.ple_layer import ple_ngram_ids

    # When a rank runs with skip_compiled=True (e.g. prefill_ep_idle's _EagerModel)
    # while peer DP ranks run compiled graphs where the void prefetch op is absent,
    # launching the cross-layer DP all_gather ahead of Layer 0 reverses collective
    # order across communicators and deadlocks. Fall back to sync_lookup at finalize.
    if is_forward_context_available() and getattr(
        get_forward_context(), "skip_compiled", False
    ):
        return

    embedding = ngram.ngram_embedding
    if not getattr(embedding, "supports_prefetch", False):
        return
    if getattr(ngram, "_hcu_prefetch_pending", False):
        raise RuntimeError(f"Duplicate PLE prefetch launch for {ngram.layer_name}")

    _ensure_prefetch_state(ngram)

    flat_ids = input_ids.reshape(-1)
    num_tokens = flat_ids.shape[0]
    ids_buf = ngram._hcu_prefetch_ids_buffer
    if num_tokens > ids_buf.shape[0]:
        raise ValueError(
            f"PLE prefetch received {num_tokens} tokens, exceeding "
            f"workspace capacity {ids_buf.shape[0]}"
        )
    ngram_ids = ids_buf[:num_tokens]
    ple_ngram_ids(
        input_ids=flat_ids,
        query_start_loc=query_start_loc,
        ngram_context=ngram_context,
        layer_multipliers=ngram.layer_multipliers,
        ngram_heads_vocab_sizes=ngram.ngram_heads_vocab_sizes,
        ngram_heads_offsets=ngram.ngram_heads_offsets,
        eos_token_id=ngram.eos_token_id,
        heads_per_ngram=ngram.heads_per_ngram,
        output=ngram_ids,
    )

    # Keep DP/ETP all-gather on the main stream so NCCL never runs on the
    # side stream, then fork the pinned UVA lookup onto the side stream with
    # an explicit ROCm-safe event.
    slot_size, _ = embedding._get_dp_gather_slot(num_tokens)
    gathered_ids = embedding._gather_dp_ids(ngram_ids, slot_size)
    rows_buf = ngram._hcu_prefetch_rows_buffer
    if gathered_ids.shape[0] > rows_buf.shape[0]:
        raise ValueError(
            f"PLE prefetch gathered {gathered_ids.shape[0]} rows, exceeding "
            f"workspace capacity {rows_buf.shape[0]}"
        )
    active_output = rows_buf[: gathered_ids.shape[0]]

    main = torch.cuda.current_stream()
    side = ngram._hcu_prefetch_stream
    fork_event = ngram._hcu_prefetch_fork_event
    done_event = ngram._hcu_prefetch_done_event

    main.record_event(fork_event)
    side.wait_event(fork_event)
    if gathered_ids.device.type != "cpu":
        gathered_ids.record_stream(side)

    ngram._hcu_prefetch_pending = True
    try:
        with torch.cuda.stream(side):
            embedding._lookup(gathered_ids, output=active_output)
            done_event.record(side)
    except BaseException:
        ngram._hcu_prefetch_pending = False
        raise


def _finalize_prefetch_impl(
    ngram,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
) -> None:
    embedding = ngram.ngram_embedding
    if not getattr(ngram, "_hcu_prefetch_pending", False):
        # Fallback for direct unit/layer calls that bypassed Qwen4ExpModel.forward.
        from vllm.models.qwen4_exp.amd.ple_layer import ple_ngram_ids

        flat_ids = input_ids.reshape(-1)
        ngram_ids = flat_ids.new_empty(
            (flat_ids.shape[0], ngram.ngram_heads), dtype=torch.int64
        )
        ple_ngram_ids(
            input_ids=flat_ids,
            query_start_loc=query_start_loc,
            ngram_context=ngram_context,
            layer_multipliers=ngram.layer_multipliers,
            ngram_heads_vocab_sizes=ngram.ngram_heads_vocab_sizes,
            ngram_heads_offsets=ngram.ngram_heads_offsets,
            eos_token_id=ngram.eos_token_id,
            heads_per_ngram=ngram.heads_per_ngram,
            output=ngram_ids,
        )
        result = embedding.sync_lookup(ngram_ids).flatten(-2)
        output.copy_(result)
        return

    try:
        torch.cuda.current_stream().wait_event(ngram._hcu_prefetch_done_event)
        total_tokens = output.shape[0]
        slot_size, slot_offset = embedding._get_dp_gather_slot(total_tokens)
        embeddings = ngram._hcu_prefetch_rows_buffer[
            : slot_size * embedding.etp_data_parallel_size
        ]
        if embedding.reduce_results:
            embeddings = embedding._reduce_etp_embeddings(embeddings)
        else:
            assert embedding.etp_data_parallel_size == 1
        selected = embedding._select_embeddings(
            embeddings,
            total_tokens,
            slot_offset,
        )
        output.copy_(selected.flatten(-2))
    finally:
        ngram._hcu_prefetch_pending = False


def join_pending_prefetches() -> None:
    """Drain any in-flight PLE side-stream work at CUDA graph boundaries."""
    if not _PREFETCH_OWNERS:
        return
    main = torch.cuda.current_stream()
    for ngram in tuple(_PREFETCH_OWNERS):
        if not getattr(ngram, "_hcu_prefetch_pending", False):
            continue
        done_event = getattr(ngram, "_hcu_prefetch_done_event", None)
        if done_event is not None:
            main.wait_event(done_event)


def _hcu_qwen4_exp_ple_prefetch_op(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_name: str,
) -> None:
    ngram = _get_ple_owner(layer_name)
    _start_prefetch_impl(ngram, input_ids, query_start_loc, ngram_context)


def _hcu_qwen4_exp_ple_finalize_prefetch_op(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    ngram = _get_ple_owner(layer_name)
    _finalize_prefetch_impl(ngram, input_ids, query_start_loc, ngram_context, output)


def _hcu_qwen4_exp_ple_prefetch_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    layer_name: str,
) -> None:
    return None


def _hcu_qwen4_exp_ple_finalize_prefetch_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    return None


def _ensure_custom_ops_registered() -> None:
    global _CUSTOM_OPS_REGISTERED
    if _CUSTOM_OPS_REGISTERED:
        return
    from vllm.utils.torch_utils import direct_register_custom_op

    direct_register_custom_op(
        op_name="hcu_qwen4_exp_ple_prefetch",
        op_func=_hcu_qwen4_exp_ple_prefetch_op,
        mutates_args=[],
        fake_impl=_hcu_qwen4_exp_ple_prefetch_fake,
    )
    direct_register_custom_op(
        op_name="hcu_qwen4_exp_ple_finalize_prefetch",
        op_func=_hcu_qwen4_exp_ple_finalize_prefetch_op,
        mutates_args=["output"],
        fake_impl=_hcu_qwen4_exp_ple_finalize_prefetch_fake,
    )
    _CUSTOM_OPS_REGISTERED = True


def _bind_model_ple_chain(model) -> tuple[object, ...]:
    local = []
    layers = model.layers
    for index in range(model.start_layer, model.end_layer):
        layer = layers[index]
        ple = getattr(layer, "ple", None)
        ngram = getattr(ple, "ple_embedding", None)
        if ngram is not None and getattr(
            getattr(ngram, "ngram_embedding", None), "supports_prefetch", False
        ):
            local.append(ngram)
    for current, successor in zip(local, local[1:]):
        current._hcu_prefetch_successor = successor
    if local:
        local[-1]._hcu_prefetch_successor = None
    model._hcu_local_ple_chain = tuple(local)
    model._hcu_first_local_ple = local[0] if local else None
    return tuple(local)


def _patch_rocm_model(model_module: ModuleType) -> bool:
    if getattr(model_module, _MODEL_MARKER, False):
        return False
    model_cls = getattr(model_module, "Qwen4ExpModel", None)
    if model_cls is None:
        return False

    orig_init = vars(model_cls).get("__init__")
    orig_forward = vars(model_cls).get("forward")
    if orig_init is None or orig_forward is None:
        return False

    @functools.wraps(orig_init)
    def hcu_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        _bind_model_ple_chain(self)

    @functools.wraps(orig_forward)
    def hcu_forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        query_start_loc=None,
        ngram_context=None,
        deepstack_input_embeds=None,
    ):
        first = getattr(self, "_hcu_first_local_ple", None)
        if (
            first is not None
            and input_ids is not None
            and query_start_loc is not None
            and ngram_context is not None
        ):
            torch.ops.vllm.hcu_qwen4_exp_ple_prefetch(
                input_ids,
                query_start_loc,
                ngram_context,
                first.layer_name,
            )
        return self._hcu_pre_ple_forward(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            query_start_loc,
            ngram_context,
            deepstack_input_embeds,
        )

    model_cls.__init__ = hcu_init
    # Keep the replaced method out of the AOT-serialized forward closure.
    model_cls._hcu_pre_ple_forward = orig_forward
    model_cls.forward = hcu_forward
    setattr(model_module, _MODEL_MARKER, True)
    return True


def _patch_rocm_ple_layer(ple_module: ModuleType) -> bool:
    if getattr(ple_module, _PLE_MARKER, False):
        return False
    ngram_cls = getattr(ple_module, "Qwen4ExpNGramEmbedding", None)
    if ngram_cls is None:
        return False

    orig_forward = vars(ngram_cls).get("forward")
    if orig_forward is None:
        return False

    @functools.wraps(orig_forward)
    def hcu_ngram_forward(
        self,
        input_ids: torch.Tensor,
        query_start_loc: torch.Tensor,
        ngram_context: torch.Tensor,
    ) -> torch.Tensor:
        embedding = self.ngram_embedding
        if not getattr(embedding, "supports_prefetch", False):
            return orig_forward(self, input_ids, query_start_loc, ngram_context)

        successor = getattr(self, "_hcu_prefetch_successor", None)
        if successor is not None:
            torch.ops.vllm.hcu_qwen4_exp_ple_prefetch(
                input_ids,
                query_start_loc,
                ngram_context,
                successor.layer_name,
            )

        flat_ids = input_ids.reshape(-1)
        output = flat_ids.new_empty(
            (flat_ids.shape[0], self.embedding_dim),
            dtype=embedding.embedding_method.lookup_dtype(embedding),
        )
        torch.ops.vllm.hcu_qwen4_exp_ple_finalize_prefetch(
            flat_ids,
            query_start_loc,
            ngram_context,
            output,
            self.layer_name,
        )
        if not self.use_sequence_parallel:
            return output
        return self._sp_shard_embeddings(output)

    ngram_cls.forward = hcu_ngram_forward
    setattr(ple_module, _PLE_MARKER, True)
    return True


def _will_capture(cudagraph_module: ModuleType, wrapper: object) -> bool:
    if not cudagraph_module.is_forward_context_available():
        return False
    forward_context = cudagraph_module.get_forward_context()
    runtime_mode = forward_context.cudagraph_runtime_mode
    if (
        runtime_mode == cudagraph_module.CUDAGraphMode.NONE
        or runtime_mode != wrapper.runtime_mode
    ):
        return False
    batch_descriptor = forward_context.batch_descriptor
    if batch_descriptor is None:
        return False
    entry = wrapper.concrete_cudagraph_entries.get(batch_descriptor)
    return entry is None or entry.cudagraph is None


def _patch_cudagraph_wrapper(cudagraph_module: ModuleType) -> bool:
    if getattr(cudagraph_module, _CG_MARKER, False):
        return False
    wrapper_cls = getattr(cudagraph_module, "CUDAGraphWrapper", None)
    if wrapper_cls is None:
        return False
    orig_call = vars(wrapper_cls).get("__call__")
    if orig_call is None:
        return False

    @functools.wraps(orig_call)
    def hcu_cg_call(self, *args, **kwargs):
        if not _will_capture(cudagraph_module, self):
            return orig_call(self, *args, **kwargs)

        join_pending_prefetches()
        runnable = self.runnable

        @functools.wraps(runnable)
        def runnable_with_ple_join(*runnable_args, **runnable_kwargs):
            out = runnable(*runnable_args, **runnable_kwargs)
            join_pending_prefetches()
            return out

        self.runnable = runnable_with_ple_join
        try:
            return orig_call(self, *args, **kwargs)
        finally:
            self.runnable = runnable

    wrapper_cls.__call__ = hcu_cg_call
    setattr(cudagraph_module, _CG_MARKER, True)
    return True


def install() -> bool:
    """Install Qwen4Exp ROCm PLE async prefetch stream when enabled by env."""
    global _INSTALLED
    _register_env_var()
    if not ple_prefetch_enabled():
        return False
    with _INSTALL_LOCK:
        if _INSTALLED:
            return True
        import vllm.compilation.cuda_graph as cg_mod
        from importlib import import_module

        from .mamba_prefill_checkpoint import PLE_TARGET_MODULE

        model_mod = import_module("..model", package=PLE_TARGET_MODULE)
        ple_mod = import_module(PLE_TARGET_MODULE)

        _ensure_custom_ops_registered()
        _patch_rocm_model(model_mod)
        _patch_rocm_ple_layer(ple_mod)
        _patch_cudagraph_wrapper(cg_mod)
        _INSTALLED = True
        logger.info("Installed HCU Qwen4Exp PLE async prefetch stream")
        return True
