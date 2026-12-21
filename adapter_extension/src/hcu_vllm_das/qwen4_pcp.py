# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Qwen4Exp long-context PCP on vLLM 0.33.

Partitioning strategy for Qwen4Exp's hybrid architecture (QSA + GDN + PLE + MoE):
- HC, RMSNorm, and MoE stay token-sharded across PCP ranks (EP spans PCP).
- GDN supports three modes:
  * ``head`` (default): projections, conv1d, and recurrent state are sharded by
    key/value heads across PCP ranks; each rank sees the full ordered sequence
    and reduce-scatters back to token shards.
  * ``prefix_scan``: token-owned causal conv + associative FP32 affine summary
    recursive doubling over the 2P DualChunkSwap virtual chunks, exporting
    replicated final and checkpoint states.
  * ``replicated``: reference full-sequence execution on every rank.
- QSA keeps queries local (``local`` mode, default) while gathering compact K/V
  for global full-cache updates, or runs ``replicated`` for comparison.
- PLE runs in global request order with vocabulary tables sharded across the
  PCP group (``etp_data_parallel_size = 1``).
- Hybrid KV/Mamba/QSA side caches always own full contexts (logical PCP1).
"""

from __future__ import annotations

import copy
import inspect
import logging
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache, wraps
from types import MethodType, ModuleType
from typing import Any

import torch

from .environment import gdn_master_enabled
from .qwen4_pcp_config import (
    is_qwen4_pcp,
    qwen4_gdn_head_size,
    qwen4_gdn_mode,
    qwen4_qsa_mode,
    validate_qwen4_pcp,
)

logger = logging.getLogger(f"vllm.{__name__}")

_OWNER_ATTR = "_hcu_qwen4_pcp_replicated_width"
_CONFIG_MARKER = "_hcu_qwen4_pcp_config_patched"
_HYBRID_CACHE_MARKER = "_hcu_qwen4_pcp_hybrid_cache_patched"
_QSA_INIT_MARKER = "_hcu_qwen4_pcp_qsa_init_patched"
_GDN_INIT_MARKER = "_hcu_qwen4_pcp_gdn_init_patched"
_PLE_INIT_MARKER = "_hcu_qwen4_pcp_ple_init_patched"
_RUNNER_MARKER = "_hcu_qwen4_pcp_runner_patched"


@dataclass
class Qwen4PCPBatch:
    """Per-step view connecting rank-local PCP rows to the global batch."""

    manager: Any
    local_batch: Any
    indices: torch.Tensor
    positions: torch.Tensor | None = None

    @property
    def global_batch(self):
        return self.manager._global_batch

    @property
    def is_decode(self) -> bool:
        return not getattr(self.global_batch, "has_prefill", True)

    @property
    def is_replicated_decode(self) -> bool:
        return self.is_decode and not getattr(
            self.manager, "shard_decode_requests", False
        )

    @property
    def pcp_group(self):
        group = getattr(self.manager, "_pcp_group", None)
        if group is not None:
            return group
        from vllm.distributed import get_pcp_group

        return get_pcp_group()

    def gather(self, tensor: torch.Tensor) -> torch.Tensor:
        """Restore global causal token order from rank-local PCP rows."""
        if self.is_replicated_decode:
            return tensor[: self.global_batch.num_tokens].contiguous()
        return self.manager.restore_hidden_states(tensor.contiguous())

    def localize(self, tensor: torch.Tensor) -> torch.Tensor:
        """Select this rank's local PCP rows from a global-order tensor."""
        return tensor.index_select(0, self.indices)


_BATCH: ContextVar[Qwen4PCPBatch | None] = ContextVar("qwen4_pcp_batch", default=None)


def current_qwen4_pcp_batch() -> Qwen4PCPBatch | None:
    return _BATCH.get()


@contextmanager
def qwen4_pcp_step_scope():
    token = _BATCH.set(None)
    try:
        yield
    finally:
        _BATCH.reset(token)


@contextmanager
def qwen4_pcp_batch_scope(batch: Qwen4PCPBatch | None):
    token = _BATCH.set(batch)
    try:
        yield
    finally:
        _BATCH.reset(token)


def bind_qwen4_pcp_batch(manager, local_batch) -> Qwen4PCPBatch:
    width = int(local_batch.num_tokens_after_padding)
    padded_gather_idx = manager._padded_gather_idx
    if padded_gather_idx is None:
        raise RuntimeError("Qwen4 PCP manager has no _padded_gather_idx for batch")
    padded_num_tokens = getattr(manager, "_padded_num_tokens", None)
    if padded_num_tokens is None:
        padded_num_tokens = padded_gather_idx.shape[0] // manager.pcp_world_size
    start = manager.pcp_rank * padded_num_tokens
    indices = padded_gather_idx[start : start + width]
    batch = Qwen4PCPBatch(manager, local_batch, indices)
    _BATCH.set(batch)
    return batch


@lru_cache(None)
def full_cache_backend(base):
    """Advertise PCP compatibility for backends receiving full-cache metadata."""

    class Qwen4FullCacheBackend(base):
        @classmethod
        def supports_pcp(cls):
            return True

    Qwen4FullCacheBackend.__name__ = f"Qwen4FullCache_{base.__name__}"
    return Qwen4FullCacheBackend


def mark_qwen4_cache_ownership(kv_cache_config, vllm_config) -> None:
    if hasattr(kv_cache_config, _OWNER_ATTR):
        delattr(kv_cache_config, _OWNER_ATTR)
    if is_qwen4_pcp(vllm_config):
        setattr(
            kv_cache_config,
            _OWNER_ATTR,
            vllm_config.parallel_config.prefill_context_parallel_size,
        )


def query_metadata(metadata, batch: Qwen4PCPBatch):
    """Retain global request/cache addressing while selecting local queries."""
    result = copy.copy(metadata)
    result.num_actual_tokens = batch.indices.numel()
    for name in ("token_to_req", "logical_positions", "visible_blocks"):
        setattr(result, name, batch.localize(getattr(metadata, name)))
    return result


def _prepare_global_attn_for_runner(runner, global_batch):
    block_tables = runner.block_tables.gather_block_tables(
        global_batch.idx_mapping,
        num_reqs_padded=global_batch.num_reqs_after_padding,
        num_computed_tokens=runner.req_states.num_computed_tokens.gpu,
    )
    slot_mappings = runner.block_tables.compute_slot_mappings(
        global_batch.idx_mapping,
        global_batch.query_start_loc,
        global_batch.positions,
        num_tokens_padded=global_batch.num_tokens_after_padding,
    )
    return block_tables, slot_mappings


def _prepare_attn(
    self,
    input_batch,
    cudagraph_mode,
    block_tables,
    slot_mappings,
    attn_groups,
    kv_cache_config,
    for_capture=False,
    ubatch_idx=0,
):
    batch = _BATCH.get()
    if batch is not None:
        input_batch = batch.global_batch
        prepare_global = getattr(batch.manager, "prepare_global_attn", None)
        if callable(prepare_global):
            block_tables, slot_mappings = prepare_global()
    return self._qwen4_pcp_prepare_attn(
        input_batch,
        cudagraph_mode,
        block_tables,
        slot_mappings,
        attn_groups,
        kv_cache_config,
        for_capture,
        ubatch_idx,
    )


def _preprocess_state(
    self, input_batch, block_tables, kv_cache_config, num_computed_tokens
):
    batch = _BATCH.get()
    if batch is not None:
        input_batch = batch.global_batch
        prepare_global = getattr(batch.manager, "prepare_global_attn", None)
        if callable(prepare_global):
            block_tables, _ = prepare_global()
    return self._qwen4_pcp_preprocess_state(
        input_batch, block_tables, kv_cache_config, num_computed_tokens
    )


def _prepare_inputs(self, input_batch, req_states):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_prepare_inputs(input_batch, req_states)
    inputs = self._qwen4_pcp_prepare_inputs(batch.global_batch, req_states)
    positions = inputs.get("positions", batch.global_batch.positions)
    batch.positions = positions[..., : batch.global_batch.num_tokens]
    inputs["positions"] = positions.index_select(-1, batch.indices)
    return inputs


def _gdn_forward(self, hidden_states):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_forward(hidden_states)
    if getattr(self, "_qwen4_pcp_prefix_scan", False):
        from .qwen4_gdn_prefix_scan import try_forward

        output = try_forward(self, hidden_states, batch)
        if output is not None:
            return output
    full_hidden = batch.gather(hidden_states)
    output = self._qwen4_pcp_forward(full_hidden)
    if getattr(self, "_qwen4_pcp_head_sharded", False):
        group = batch.pcp_group
        if batch.is_replicated_decode:
            output = group.all_reduce(output)
            return batch.localize(output)
        # Permute into each PCP rank's local row slots before reduce-scatter.
        scatter_input = output.index_select(0, batch.manager._padded_gather_idx)
        return group.reduce_scatter(scatter_input, dim=0)
    return batch.localize(output)


def _ple_forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_forward(
            hidden_states, input_ids, query_start_loc, ngram_context
        )
    full_hidden = batch.gather(hidden_states)
    global_ids = batch.global_batch.input_ids[: batch.global_batch.num_tokens]
    output = self._qwen4_pcp_forward(
        full_hidden, global_ids, query_start_loc, ngram_context
    )
    return batch.localize(output)


def _ple_prefetch(self, input_ids, query_start_loc, ngram_context):
    batch = _BATCH.get()
    if batch is not None:
        input_ids = batch.global_batch.input_ids[: batch.global_batch.num_tokens]
    return self._qwen4_pcp_start_prefetch_impl(
        input_ids, query_start_loc, ngram_context
    )


def _replicated_qsa_forward(self, positions, hidden_states):
    """Reference alternative for measuring the QSA partition boundary."""
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_forward(positions, hidden_states)
    global_positions = batch.positions
    if global_positions is None:
        global_positions = batch.global_batch.positions[
            ..., : batch.global_batch.num_tokens
        ]
    output = self._qwen4_pcp_forward(global_positions, batch.gather(hidden_states))
    return batch.localize(output)


def _run_qsa(
    self,
    hidden_states,
    positions,
    query,
    key,
    value,
    output,
    qkv=None,
    gate=None,
):
    batch = _BATCH.get()
    if batch is None:
        return self._qwen4_pcp_run_qsa(
            hidden_states,
            positions,
            query,
            key,
            value,
            output,
            qkv=qkv,
            gate=gate,
        )
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    if isinstance(metadata, list):
        metadata = metadata[0]
    if not isinstance(metadata, dict):
        output.zero_()
        if gate is not None:
            gate.zero_()
        return
    raw = metadata[self.indexer.raw_key_cache.prefix]
    compressed = metadata[self.indexer.compressed_key_cache.prefix]
    main = metadata[self.layer_name]
    if self.kv_cache.numel() == 0:
        raise RuntimeError("QSA main K/V cache is not bound")

    q, token_k = self.indexer.project_qk(hidden_states, positions)
    full_k = batch.gather(token_k)
    global_positions = batch.positions
    if global_positions is None:
        global_positions = batch.global_batch.positions[
            ..., : batch.global_batch.num_tokens
        ]
    self.indexer._update_and_compress(full_k, global_positions, raw, compressed)
    local_compressed = query_metadata(compressed, batch)
    width = query.shape[0]
    self.indexer._select(q, local_compressed, self.topk_indices_buffer[:width])

    # Gather compact K/V across PCP ranks so every rank keeps the full main
    # cache identical while queries remain token-sharded.
    full_kv = batch.gather(torch.cat((key, value), dim=-1))
    full_key, full_value = full_kv.chunk(2, dim=-1)
    octave_enabled = getattr(self.impl, "octave_fmt", None) is not None
    if octave_enabled:
        flat = (
            global_positions[0]
            if global_positions.dim() == 2
            else global_positions
        )
        self.impl._octave_positions = flat.to(torch.int32)
    slot_mapping = main.slot_mapping[: full_key.shape[0]]
    self.impl.do_kv_cache_update(
        self,
        full_key.contiguous(),
        full_value.contiguous(),
        self.kv_cache,
        slot_mapping,
    )
    if octave_enabled:
        local_flat = positions[0] if positions.dim() == 2 else positions
        self.impl._octave_positions = local_flat[:width].to(torch.int32)
    local_main = copy.copy(main)
    local_main.num_actual_tokens = width
    self.impl.forward_qsa(
        self,
        query,
        key,
        value,
        self.kv_cache,
        local_main,
        output,
        token_to_req=local_compressed.token_to_req,
    )


def _wrap(instance, name: str, wrapper) -> None:
    saved = "_qwen4_pcp_" + name.lstrip("_")
    if not hasattr(instance, saved):
        setattr(instance, saved, getattr(instance, name))
        setattr(instance, name, MethodType(wrapper, instance))


def _install_backend(layer) -> None:
    backend = full_cache_backend(layer.get_attn_backend())
    layer.get_attn_backend = MethodType(lambda self: backend, layer)


def _patch_qwen4_gdn_state_shape() -> None:
    # Always import amd.model BEFORE amd.qsa to avoid Core's circular import.
    from vllm.models.qwen4_exp.amd.model import Qwen4ExpForCausalLM

    cls = Qwen4ExpForCausalLM
    if getattr(cls, "_qwen4_pcp_head_shapes", False):
        return
    original_shape = cls.get_gdn_mamba_state_shape_from_config.__func__
    original_specs = cls.get_mamba_specs_from_config.__func__

    def state_shape(owner, config):
        size = qwen4_gdn_head_size(config)
        if size == 1:
            return original_shape(owner, config)
        local = copy.copy(config)
        local.parallel_config = copy.copy(config.parallel_config)
        local.parallel_config.tensor_parallel_size = size
        return original_shape(owner, local)

    @wraps(original_specs)
    def planning_specs(owner, vllm_config):
        # Core 0.33 sizes hybrid attention blocks from the largest Mamba
        # page. Mooncake transfers replicated QSA/PLE pages by block ID,
        # so use the same logical block size for every PCP width. Only the
        # sizing query sees full heads. Runtime GDN states stay sharded.
        transfer = getattr(vllm_config, "kv_transfer_config", None)
        if (
            getattr(transfer, "kv_connector", None) == "MooncakeConnector"
            and qwen4_gdn_head_size(vllm_config) > 1
        ):
            plan = copy.copy(vllm_config)
            plan.parallel_config = copy.copy(vllm_config.parallel_config)
            plan.parallel_config.prefill_context_parallel_size = 1
            return original_specs(owner, plan)
        return original_specs(owner, vllm_config)

    cls.get_mamba_specs_from_config = classmethod(planning_specs)
    cls.get_gdn_mamba_state_shape_from_config = classmethod(state_shape)
    cls._qwen4_pcp_head_shapes = True


def install_qwen4_pcp(runner) -> None:
    """Install Qwen4 PCP wrappers on ``runner`` after target/draft models load."""
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    # Import amd.model before amd.qsa to prevent Core circular import.
    from vllm.models.qwen4_exp.amd import model as _qwen4_model  # noqa: F401
    from vllm.models.qwen4_exp.amd.qsa import Qwen4ExpQSAAttention
    from vllm.models.qwen4_exp.common.qsa_cache import (
        QSACompressedKeyCache,
        QSAKeyStateCache,
    )

    if getattr(runner, "_hcu_qwen4_pcp_installed", False):
        return

    head_size = qwen4_gdn_head_size(runner.vllm_config)
    gdn_mode = qwen4_gdn_mode(runner.vllm_config)
    qsa_mode = qwen4_qsa_mode(runner.vllm_config)
    if head_size > 1:
        _patch_qwen4_gdn_state_shape()

    if getattr(runner, "pcp_manager", None) is not None:
        runner.pcp_manager._hcu_qwen4_pcp = True

    state = runner.model_state
    _wrap(state, "prepare_attn", _prepare_attn)
    _wrap(state, "preprocess_state", _preprocess_state)
    _wrap(state, "prepare_inputs", _prepare_inputs)

    counts = [0, 0, 0]
    for layer in runner.model.modules():
        if isinstance(layer, QwenGatedDeltaNetAttention):
            layer._qwen4_pcp_prefix_scan = gdn_mode == "prefix_scan"
            _install_backend(layer)
            _wrap(layer, "forward", _gdn_forward)
            counts[0] += 1
        elif isinstance(layer, Qwen4ExpQSAAttention):
            _install_backend(layer)
            if qsa_mode == "local":
                layer.use_fused_qsa_prepare = False
                _wrap(layer, "_run_qsa", _run_qsa)
            else:
                _wrap(layer, "forward", _replicated_qsa_forward)
            counts[1] += 1
        elif isinstance(layer, (QSAKeyStateCache, QSACompressedKeyCache)):
            _install_backend(layer)
        if getattr(layer, "ple", None) is not None:
            _wrap(layer.ple, "forward", _ple_forward)
            ngram = getattr(layer.ple, "ple_embedding", None)
            if ngram is not None and hasattr(ngram, "_start_prefetch_impl"):
                _wrap(ngram, "_start_prefetch_impl", _ple_prefetch)
            counts[2] += 1
            for child in layer.ple.modules():
                if hasattr(child, "get_attn_backend"):
                    _install_backend(child)

    if not all(counts[:2]):
        raise RuntimeError(f"Qwen4 PCP expected GDN and QSA layers, got {counts}")

    # Draft model executes step-0 prefill on local PCP tokens (under
    # qwen4_pcp_batch_scope) and steps 1+ replicated (scope=None). Wrap its QSA
    # layers and side caches identically so both paths share the full-cache contract.
    draft = getattr(getattr(runner, "speculator", None), "model", None)
    if draft is not None:
        for layer in draft.modules():
            if isinstance(layer, Qwen4ExpQSAAttention):
                _install_backend(layer)
                if qsa_mode == "local":
                    layer.use_fused_qsa_prepare = False
                    _wrap(layer, "_run_qsa", _run_qsa)
                else:
                    _wrap(layer, "forward", _replicated_qsa_forward)
            elif isinstance(layer, (QSAKeyStateCache, QSACompressedKeyCache)):
                _install_backend(layer)

    runner._hcu_qwen4_pcp_installed = True
    logger.info(
        "Qwen4 PCP: %d GDN (%s), %d QSA (%s queries), %d ordered PLE; "
        "HC/MoE token sharded",
        counts[0],
        gdn_mode,
        counts[1],
        qsa_mode,
        counts[2],
    )


def apply_config_and_kv_cache() -> bool:
    """Patch PCPManager validation/layout, VllmConfig, and HybridKVCacheCoordinator."""
    from vllm.config import VllmConfig
    from vllm.v1.core import kv_cache_coordinator as coord_mod
    from vllm.v1.core import kv_cache_utils as kv_utils_mod
    from vllm.v1.worker.gpu import pcp_manager as pcp_mod

    changed = False

    # 1. VllmConfig.__post_init__: validate and freeze Qwen4 PCP policy options.
    if not getattr(VllmConfig.__post_init__, _CONFIG_MARKER, False):
        orig_post_init = VllmConfig.__post_init__

        @wraps(orig_post_init)
        def post_init(self, *args, **kwargs):
            orig_post_init(self, *args, **kwargs)
            if is_qwen4_pcp(self):
                validate_qwen4_pcp(self)

        setattr(post_init, _CONFIG_MARKER, True)
        VllmConfig.__post_init__ = post_init
        changed = True

    # 2. PCPManager.validate_config + _build_batch_layout + get_dummy_slot_mappings.
    pm_cls = pcp_mod.PCPManager
    if not getattr(pm_cls, _CONFIG_MARKER, False):
        orig_validate = pm_cls.validate_config

        @staticmethod
        def validate_config(vllm_config, supports_mm_inputs: bool) -> None:
            if is_qwen4_pcp(vllm_config):
                validate_qwen4_pcp(vllm_config)
                return
            orig_validate(vllm_config, supports_mm_inputs)

        orig_build_layout = pm_cls._build_batch_layout

        @wraps(orig_build_layout)
        def build_batch_layout(self, *args, **kwargs):
            segments_by_rank, per_rank_num_tokens = orig_build_layout(
                self, *args, **kwargs
            )
            self._hcu_segments_by_rank = segments_by_rank
            self._hcu_local_segments = segments_by_rank[self.pcp_rank]
            return segments_by_rank, per_rank_num_tokens

        orig_get_dummy_slots = pm_cls.get_dummy_slot_mappings

        @wraps(orig_get_dummy_slots)
        def get_dummy_slot_mappings(self, num_tokens: int):
            if getattr(self, "_hcu_qwen4_pcp", False) and self._block_tables is not None:
                return self._block_tables.get_dummy_slot_mappings(num_tokens)
            return orig_get_dummy_slots(self, num_tokens)

        pm_cls.validate_config = validate_config
        pm_cls._build_batch_layout = build_batch_layout
        pm_cls.get_dummy_slot_mappings = get_dummy_slot_mappings
        setattr(pm_cls, _CONFIG_MARKER, True)
        changed = True

    # 3. HybridKVCacheCoordinator.__init__: enforce logical PCP1 for replicated
    # Qwen4 PCP hybrid caches.
    coord_cls = coord_mod.HybridKVCacheCoordinator
    if not getattr(coord_cls.__init__, _HYBRID_CACHE_MARKER, False):
        orig_coord_init = coord_cls.__init__
        sig = inspect.signature(orig_coord_init)

        @wraps(orig_coord_init)
        def coord_init(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            cache = bound.arguments["kv_cache_config"]
            size = getattr(cache, _OWNER_ATTR, None)
            if size is not None:
                if bound.arguments["pcp_world_size"] not in (1, size):
                    raise ValueError("Qwen4 cache ownership/PCP width mismatch")
                if bound.arguments["dcp_world_size"] != 1:
                    raise ValueError("Qwen4 replicated PCP caches require DCP1")
                bound.arguments["pcp_world_size"] = 1
            return orig_coord_init(*bound.args, **bound.kwargs)

        setattr(coord_init, _HYBRID_CACHE_MARKER, True)
        coord_cls.__init__ = coord_init
        changed = True

    # 4. Mark ownership on generated KV cache configs if get_kv_cache_config exists.
    for fn_name in ("get_kv_cache_config", "get_kv_cache_configs"):
        orig_fn = getattr(kv_utils_mod, fn_name, None)
        if callable(orig_fn) and not getattr(orig_fn, _HYBRID_CACHE_MARKER, False):
            sig = inspect.signature(orig_fn)

            @wraps(orig_fn)
            def wrapped_get_kv(*args, _orig=orig_fn, _sig=sig, **kwargs):
                result = _orig(*args, **kwargs)
                bound = _sig.bind(*args, **kwargs)
                vllm_config = bound.arguments.get("vllm_config")
                if vllm_config is not None:
                    if isinstance(result, list):
                        for item in result:
                            mark_qwen4_cache_ownership(item, vllm_config)
                    elif result is not None:
                        mark_qwen4_cache_ownership(result, vllm_config)
                return result

            setattr(wrapped_get_kv, _HYBRID_CACHE_MARKER, True)
            setattr(kv_utils_mod, fn_name, wrapped_get_kv)
            changed = True

    return changed


def apply_qsa_init_to_module(module: ModuleType) -> bool:
    cls = module.Qwen4ExpQSAAttention
    original = cls.__init__
    if getattr(original, _QSA_INIT_MARKER, False):
        return False

    @wraps(original)
    def initialize(self, *, vllm_config, **kwargs):
        if not is_qwen4_pcp(vllm_config):
            return original(self, vllm_config=vllm_config, **kwargs)
        local_config = copy.copy(vllm_config)
        local_config.parallel_config = copy.copy(vllm_config.parallel_config)
        local_config.parallel_config.prefill_context_parallel_size = 1
        original(self, vllm_config=local_config, **kwargs)
        self.attn_backend = full_cache_backend(self.attn_backend)
        self.impl.supports_pcp = True

    setattr(initialize, _QSA_INIT_MARKER, True)
    cls.__init__ = initialize
    return True


def apply_gdn_init_to_module(module: ModuleType) -> bool:
    cls = module.QwenGatedDeltaNetAttention
    original = cls.__init__
    if getattr(original, _GDN_INIT_MARKER, False):
        return False
    signature = inspect.signature(original)
    orig_qkvz = cls.create_qkvz_proj
    orig_ba = cls.create_ba_proj

    @wraps(original)
    def initialize(self, *args, **kwargs):
        bound = signature.bind(self, *args, **kwargs)
        config = bound.arguments["vllm_config"]
        size = qwen4_gdn_head_size(config)
        self._qwen4_pcp_construct_heads = size
        original(self, *args, **kwargs)
        if size > 1:
            if self.gqa_interleaved_layout or self.disable_tp_for_ba_proj:
                raise ValueError(
                    "Qwen4 PCP requires non-interleaved native GDN projections"
                )
            from vllm.distributed import get_pcp_group

            from .qwen4_gdn_cp import finish_head_construction

            finish_head_construction(self, module, size, get_pcp_group().rank_in_group)

    def project_qkvz(self, hidden_size, key_dim, value_dim, quant_config, prefix):
        size = getattr(self, "_qwen4_pcp_construct_heads", 1)
        if size == 1:
            return orig_qkvz(self, hidden_size, key_dim, value_dim, quant_config, prefix)
        from vllm.distributed import get_pcp_group

        from .qwen4_gdn_cp import Qwen4HeadMergedLinear

        return Qwen4HeadMergedLinear(
            hidden_size,
            [key_dim, key_dim, value_dim, value_dim],
            head_size=size,
            head_rank=get_pcp_group().rank_in_group,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    def project_ba(self, hidden_size, num_v_heads, quant_config, prefix):
        size = getattr(self, "_qwen4_pcp_construct_heads", 1)
        if size == 1:
            return orig_ba(self, hidden_size, num_v_heads, quant_config, prefix)
        from vllm.distributed import get_pcp_group

        from .qwen4_gdn_cp import Qwen4HeadMergedLinear

        return Qwen4HeadMergedLinear(
            hidden_size,
            [num_v_heads, num_v_heads],
            head_size=size,
            head_rank=get_pcp_group().rank_in_group,
            bias=False,
            quant_config=quant_config,
            prefix=prefix,
        )

    setattr(initialize, _GDN_INIT_MARKER, True)
    cls.__init__ = initialize
    cls.create_qkvz_proj = project_qkvz
    cls.create_ba_proj = project_ba
    return True


def apply_ple_vocab_to_module(module: ModuleType) -> bool:
    cls = module.Qwen4ExpPLEEmbedding
    original = cls.__init__
    if getattr(original, _PLE_INIT_MARKER, False):
        return False

    @wraps(original)
    def initialize(
        self,
        num_embeddings: int,
        embedding_dim: int,
        *,
        params_dtype: torch.dtype,
        padding_size: int,
        prefix: str,
        embedding_method,
        num_ngram_heads: int = 1,
        max_total_tokens: int = 0,
        data_parallel_rank: int = 0,
        reduce_results: bool = True,
    ) -> None:
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        if vllm_config is None or not is_qwen4_pcp(vllm_config):
            return original(
                self,
                num_embeddings,
                embedding_dim,
                params_dtype=params_dtype,
                padding_size=padding_size,
                prefix=prefix,
                embedding_method=embedding_method,
                num_ngram_heads=num_ngram_heads,
                max_total_tokens=max_total_tokens,
                data_parallel_rank=data_parallel_rank,
                reduce_results=reduce_results,
            )
        from vllm.distributed import get_pcp_group

        del num_ngram_heads, max_total_tokens
        super(cls, self).__init__(
            num_embeddings,
            embedding_dim,
            params_dtype=params_dtype,
            padding_size=padding_size,
            prefix=prefix,
            quant_method=embedding_method,
            parallel_group=get_pcp_group(),
            reduce_results=reduce_results,
        )
        self.embedding_method = embedding_method
        self.data_parallel_rank = data_parallel_rank
        # Ordered PLE supplies the complete request to every PCP rank; shard the
        # vocabulary across PCP and reduce lookup results without DP gather slots.
        self._qwen4_pcp_vocab = True
        self.etp_data_parallel_size = 1

    setattr(initialize, _PLE_INIT_MARKER, True)
    cls.__init__ = initialize
    return True


def apply_model_construction() -> bool:
    """Patch Qwen4Exp QSA, GDN, PLE, and Mamba state shape constructors."""
    # Always import amd.model BEFORE amd.qsa to avoid Core's circular import.
    from vllm.model_executor.layers.mamba.gdn import (
        qwen_gdn_linear_attn as gdn_mod,
    )
    from vllm.models.qwen4_exp.amd import model as _qwen4_model  # noqa: F401
    from vllm.models.qwen4_exp.amd import qsa as qsa_mod
    from vllm.models.qwen4_exp.common import ngram_embedding as ple_mod

    _patch_qwen4_gdn_state_shape()
    c1 = apply_qsa_init_to_module(qsa_mod)
    c2 = apply_gdn_init_to_module(gdn_mod)
    c3 = apply_ple_vocab_to_module(ple_mod)
    return c1 or c2 or c3


def apply_runner_patches(runner_cls=None) -> bool:
    """Patch GPUModelRunner for Qwen4Exp PCP lifecycle, global attn, and sync."""
    if runner_cls is None:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as runner_cls

    if getattr(runner_cls, _RUNNER_MARKER, False):
        return False

    orig_load_model = runner_cls.load_model
    orig_execute_model = runner_cls.execute_model
    orig_prepare_inputs = runner_cls.prepare_inputs
    orig_prepare_attn = runner_cls.prepare_attn
    orig_prepare_dummy_attn = runner_cls.prepare_dummy_attn
    orig_sample = runner_cls.sample

    @wraps(orig_load_model)
    def load_model(self, *args, **kwargs):
        result = orig_load_model(self, *args, **kwargs)
        if is_qwen4_pcp(self.vllm_config):
            from .qwen4_pcp_mtp import install_qwen4_pcp_mtp

            install_qwen4_pcp(self)
            install_qwen4_pcp_mtp(self)
        return result

    @wraps(orig_execute_model)
    def execute_model(self, *args, **kwargs):
        if not is_qwen4_pcp(self.vllm_config):
            return orig_execute_model(self, *args, **kwargs)
        self._qwen4_pcp_last_batch = None
        with qwen4_pcp_step_scope():
            return orig_execute_model(self, *args, **kwargs)

    @wraps(orig_prepare_inputs)
    def prepare_inputs(self, *args, **kwargs):
        input_batch = orig_prepare_inputs(self, *args, **kwargs)
        if (
            is_qwen4_pcp(self.vllm_config)
            and getattr(self, "pcp_manager", None) is not None
            and getattr(self.pcp_manager, "_global_batch", None) is not None
        ):
            batch = bind_qwen4_pcp_batch(self.pcp_manager, input_batch)
            self._qwen4_pcp_last_batch = batch
        return input_batch

    @wraps(orig_prepare_attn)
    def prepare_attn(self, input_batch):
        batch = _BATCH.get()
        if batch is not None and is_qwen4_pcp(self.vllm_config):
            return _prepare_global_attn_for_runner(self, batch.global_batch)
        return orig_prepare_attn(self, input_batch)

    @wraps(orig_prepare_dummy_attn)
    def prepare_dummy_attn(self, input_batch, valid_state_slots: bool = False):
        if (
            is_qwen4_pcp(self.vllm_config)
            and getattr(self, "pcp_manager", None) is not None
        ):
            block_tables = self.block_tables.get_dummy_block_tables(
                input_batch.num_reqs
            )
            if valid_state_slots:
                state_slots = torch.arange(
                    1,
                    input_batch.num_reqs + 1,
                    dtype=torch.int32,
                    device=self.device,
                )
                for block_table in block_tables:
                    block_table[:, 0].copy_(state_slots)
            slot_mappings = self.block_tables.get_dummy_slot_mappings(
                input_batch.num_tokens
            )
            return block_tables, slot_mappings
        return orig_prepare_dummy_attn(self, input_batch, valid_state_slots)

    @wraps(orig_sample)
    def sample(self, hidden_states, input_batch, grammar_output):
        out = orig_sample(self, hidden_states, input_batch, grammar_output)
        if is_qwen4_pcp(self.vllm_config):
            from .qwen4_pcp_mtp import sync_qwen4_pcp_sampler_output

            out = sync_qwen4_pcp_sampler_output(self, out)
        return out

    runner_cls.load_model = load_model
    runner_cls.execute_model = execute_model
    runner_cls.prepare_inputs = prepare_inputs
    runner_cls.prepare_attn = prepare_attn
    runner_cls.prepare_dummy_attn = prepare_dummy_attn
    runner_cls.sample = sample
    setattr(runner_cls, _RUNNER_MARKER, True)
    return True


def apply_all() -> None:
    """Install every vLLM 0.33 hook required for Qwen4Exp long-context PCP."""
    if not gdn_master_enabled():
        return
    from .deepep_ht_sm import apply_ht_empty_sender_fix
    from .qwen4_pcp_pd import apply_mooncake_pcp

    apply_config_and_kv_cache()
    apply_model_construction()
    apply_runner_patches()
    apply_mooncake_pcp()
    apply_ht_empty_sender_fix()
