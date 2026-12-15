# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Plugin-owned physical checkpoint addresses, scoped to one scheduled batch.

Carries per-layer, per-request independent Mamba/GDN/PLE prefill checkpoint
physical block targets from Scheduler to GPUModelRunner and into vLLM 0.33's
``MambaPrefillCheckpointBuilder`` and ``MambaPrefillCheckpointMetadata``
without mutating Core files.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
import functools
from importlib import import_module
import logging
from types import ModuleType

logger = logging.getLogger(f"vllm.{__name__}")

TARGETS_ATTRIBUTE = "_hcu_mamba_checkpoint_targets"
# layer -> request -> (physical block, query start, query end, state position).
CheckpointTargets = dict[str, dict[str, tuple[int, int, int, int]]]

CHECKPOINT_MODULE = "vllm.model_executor.layers.mamba.checkpoint"
MODEL_RUNNER_V1_MODULE = "vllm.v1.worker.gpu_model_runner"
MODEL_RUNNER_V2_MODULE = "vllm.v1.worker.gpu.model_runner"
ATTN_BUILDER_TARGETS = (
    ("vllm.v1.attention.backends.gdn_attn", "GDNAttentionMetadataBuilder"),
    ("vllm.v1.attention.backends.short_conv_attn", "PleShortConvAttentionMetadataBuilder"),
    ("vllm.v1.attention.backends.mamba2_attn", "Mamba2AttentionMetadataBuilder"),
)

_CHECKPOINT_MARKER = "_hcu_mamba_checkpoint_step_applied"
_RUNNER_MARKER = "_hcu_mamba_checkpoint_runner_applied"
_RUNNER_V1_MARKER = "_hcu_mamba_checkpoint_runner_v1_applied"
_BUILDER_MARKER = "_hcu_mamba_checkpoint_layers_applied"
_WRAPPER = "_hcu_mamba_checkpoint_step_wrapper"


@dataclass
class CheckpointStep:
    targets: CheckpointTargets
    req_ids: list[str] | Callable[[], list[str]] | None = None


_STEP: ContextVar[CheckpointStep | None] = ContextVar(
    "hcu_mamba_checkpoint_step", default=None
)
_LAYER_NAMES: ContextVar[Sequence[str] | None] = ContextVar(
    "hcu_mamba_checkpoint_layer_names", default=None
)


@contextmanager
def checkpoint_step_scope(scheduler_output, req_ids=None):
    step = CheckpointStep(getattr(scheduler_output, TARGETS_ATTRIBUTE, {}), req_ids)
    token = _STEP.set(step)
    try:
        yield step
    finally:
        _STEP.reset(token)


@contextmanager
def checkpoint_layers_scope(layer_names: Sequence[str] | None):
    token = _LAYER_NAMES.set(layer_names)
    try:
        yield
    finally:
        _LAYER_NAMES.reset(token)


def bind_checkpoint_requests(req_ids) -> None:
    step = _STEP.get()
    if step is not None:
        step.req_ids = req_ids


def checkpoint_targets_for_layers(
    layer_names: Sequence[str] | None, rows: Sequence[int]
) -> list[tuple[int, int, int, int] | None]:
    step = _STEP.get()
    if step is None or not step.targets:
        return [None] * len(rows)
    req_ids = step.req_ids() if callable(step.req_ids) else step.req_ids
    if req_ids is None:
        raise RuntimeError("Checkpoint addresses require the worker request order")
    layers = tuple(layer_names or ())
    if not layers:
        return [None] * len(rows)
    targets = [step.targets.get(name, {}) for name in layers]
    if any(target != targets[0] for target in targets[1:]):
        raise RuntimeError("Layers sharing metadata have different checkpoint slots")
    # Padding rows have no request and must never acquire an export address.
    return [
        targets[0].get(req_ids[row]) if row < len(req_ids) else None for row in rows
    ]


def checkpoint_targets_for_builder(builder, rows):
    layers = getattr(builder, "layer_names", None) or _LAYER_NAMES.get() or ()
    return checkpoint_targets_for_layers(layers, rows)


def collect_checkpoint_targets(output, kv_cache_config, managers) -> None:
    targets: CheckpointTargets = {}
    for group, manager in zip(kv_cache_config.kv_cache_groups, managers):
        active = getattr(manager, "_hcu_checkpoint_targets", {})
        scheduled = {}
        for req_id, count in output.num_scheduled_tokens.items():
            target = active.get(req_id)
            if target is None:
                continue
            block, start, end, position = target
            if end - start != count:
                raise RuntimeError("Checkpoint slot belongs to a different query")
            scheduled[req_id] = (block.block_id, start, end, position)
        if scheduled:
            for name in group.layer_names:
                targets[name] = scheduled
    setattr(output, TARGETS_ATTRIBUTE, targets)


def checkpoint_runner_scope(function):
    """Wrap MRV1 execute_model so request order is read after batch reorder."""

    @functools.wraps(function)
    def execute(self, scheduler_output, *args, **kwargs):
        with checkpoint_step_scope(scheduler_output, lambda: self.input_batch.req_ids):
            return function(self, scheduler_output, *args, **kwargs)

    return execute


def _checkpoint_tensor(data, *, dtype, device):
    if device.type == "cpu":
        import torch

        return torch.tensor(data, dtype=dtype, device=device)

    from vllm.utils.torch_utils import async_tensor_h2d

    return async_tensor_h2d(data, dtype=dtype, device=device)


def apply_checkpoint_builder(module: ModuleType | None = None) -> bool:
    """Adapt vLLM 0.33's MambaPrefillCheckpointBuilder to honor explicit slots."""
    target = import_module(CHECKPOINT_MODULE) if module is None else module
    if getattr(target, _CHECKPOINT_MARKER, False):
        return False

    orig_compute = target.compute_mamba_prefill_checkpoints
    builder_cls = target.MambaPrefillCheckpointBuilder
    meta_cls = target.MambaPrefillCheckpointMetadata
    orig_build = builder_cls.build
    orig_regather = meta_cls.regather_state_indices

    @functools.wraps(orig_compute)
    def compute_with_legacy_col_guard(
        seq_lens,
        query_lens,
        hash_block_size,
        mamba_block_size,
        checkpoint_alignment,
        drop_eagle_block,
        cache_hit_alignment_tokens,
        num_hash_lookahead_tokens=0,
    ):
        offsets, cols = orig_compute(
            seq_lens,
            query_lens,
            hash_block_size=hash_block_size,
            mamba_block_size=mamba_block_size,
            checkpoint_alignment=checkpoint_alignment,
            drop_eagle_block=drop_eagle_block,
            cache_hit_alignment_tokens=cache_hit_alignment_tokens,
            num_hash_lookahead_tokens=num_hash_lookahead_tokens,
        )
        # Without an explicit physical target only the legacy append-only
        # table slot is available. Never infer a writable address from an
        # earlier column that may hold live/shared input state.
        guarded_offsets = []
        guarded_cols = []
        for seq_len, query_len, offset, col in zip(seq_lens, query_lens, offsets, cols):
            query_start = seq_len - query_len
            if offset > 0 and col < query_start // mamba_block_size:
                guarded_offsets.append(0)
                guarded_cols.append(-1)
            else:
                guarded_offsets.append(offset)
                guarded_cols.append(col)
        return guarded_offsets, guarded_cols

    @functools.wraps(orig_build)
    def build_with_targets(self, m, request_rows):
        if self.vllm_config.cache_config.mamba_cache_mode != "align":
            return None
        if self.kv_cache_spec.num_prefill_checkpoint_blocks == 0:
            return None
        cache_config = self.vllm_config.cache_config
        hash_block_size = cache_config.hash_block_size
        cache_hit_alignment_tokens = cache_config.cache_hit_alignment_tokens
        if hash_block_size is None or cache_hit_alignment_tokens is None:
            return None

        layer_names = _LAYER_NAMES.get() or getattr(self, "_hcu_layer_names", None)
        targets = checkpoint_targets_for_layers(layer_names, request_rows)
        has_explicit = any(t is not None for t in targets)
        if not has_explicit:
            meta = orig_build(self, m, request_rows)
            if meta is not None:
                meta._hcu_request_rows = list(request_rows)
            return meta

        import torch
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        assert m.seq_lens_cpu_upper_bound is not None
        all_query_lens = m.query_start_loc_cpu.diff().tolist()
        query_lens = [all_query_lens[row] for row in request_rows]
        seq_lens = m.seq_lens_cpu_upper_bound.tolist()
        block_size = self.kv_cache_spec.block_size
        checkpoint_offsets, checkpoint_cols = compute_with_legacy_col_guard(
            [seq_lens[row] for row in request_rows],
            query_lens,
            hash_block_size=hash_block_size,
            mamba_block_size=block_size,
            checkpoint_alignment=self.kv_cache_spec.prefill_checkpoint_alignment,
            drop_eagle_block=self.drop_eagle_block,
            cache_hit_alignment_tokens=cache_hit_alignment_tokens,
            num_hash_lookahead_tokens=self.vllm_config.num_hash_lookahead_tokens,
        )
        for i, (row, tgt) in enumerate(zip(request_rows, targets)):
            if tgt is None:
                continue
            _, start, end, position = tgt
            if int(seq_lens[row]) != end or all_query_lens[row] != end - start:
                raise RuntimeError("Checkpoint address does not match worker query")
            if not start < position < end:
                raise RuntimeError("Checkpoint position is outside the worker query")
            checkpoint_offsets[i] = position - start
            # Mark column invalid for table gather; override state_indices below.
            checkpoint_cols[i] = -1

        if not any(checkpoint_offsets):
            return None

        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Mamba checkpoint metadata: layers=%s starts=%s ends=%s "
                "offsets=%s columns=%s targets=%s",
                layer_names,
                [int(seq_lens[row]) - all_query_lens[row] for row in request_rows],
                [int(seq_lens[row]) for row in request_rows],
                checkpoint_offsets,
                checkpoint_cols,
                targets,
            )

        device = m.query_start_loc.device
        checkpoint_offsets_tensor = _checkpoint_tensor(
            checkpoint_offsets, dtype=torch.int32, device=device
        )
        request_rows_tensor = _checkpoint_tensor(
            request_rows, dtype=torch.int64, device=device
        )
        checkpoint_cols_tensor = _checkpoint_tensor(
            checkpoint_cols, dtype=torch.int64, device=device
        )
        indices = target._gather_checkpoint_state_indices(
            m.block_table_tensor, request_rows_tensor, checkpoint_cols_tensor
        )
        physical = _checkpoint_tensor(
            [tgt[0] if tgt is not None else NULL_BLOCK_ID for tgt in targets],
            device=device,
            dtype=indices.dtype,
        )
        indices = torch.where(physical != NULL_BLOCK_ID, physical, indices)
        meta = meta_cls(
            checkpoint_offsets_tensor,
            indices,
            offsets=checkpoint_offsets,
            query_lens=query_lens,
            request_rows=request_rows_tensor,
            block_cols=checkpoint_cols_tensor,
        )
        meta._hcu_request_rows = list(request_rows)
        return meta

    @functools.wraps(orig_regather)
    def regather_with_targets(self, block_table):
        regathered = orig_regather(self, block_table)
        req_rows = getattr(self, "_hcu_request_rows", None)
        layer_names = _LAYER_NAMES.get()
        if req_rows is None or not layer_names:
            return regathered
        regathered._hcu_request_rows = req_rows
        targets = checkpoint_targets_for_layers(layer_names, req_rows)
        if not any(t is not None for t in targets):
            return regathered
        import torch
        from vllm.v1.attention.backends.utils import NULL_BLOCK_ID

        physical = _checkpoint_tensor(
            [tgt[0] if tgt is not None else NULL_BLOCK_ID for tgt in targets],
            device=regathered.state_indices.device,
            dtype=regathered.state_indices.dtype,
        )
        new_indices = torch.where(
            physical != NULL_BLOCK_ID, physical, regathered.state_indices
        )
        updated = replace(regathered, state_indices=new_indices)
        updated._hcu_request_rows = req_rows
        return updated

    for fn in (compute_with_legacy_col_guard, build_with_targets, regather_with_targets):
        setattr(fn, _WRAPPER, True)
    target._hcu_original_compute_mamba_prefill_checkpoints = orig_compute
    target.compute_mamba_prefill_checkpoints = compute_with_legacy_col_guard
    builder_cls._hcu_original_build = orig_build
    builder_cls.build = build_with_targets
    meta_cls._hcu_original_regather_state_indices = orig_regather
    meta_cls.regather_state_indices = regather_with_targets
    setattr(target, _CHECKPOINT_MARKER, True)
    return True


def apply_attention_builders() -> int:
    """Scope layer_names around Mamba metadata builder build / update_block_table."""
    patched = 0
    for mod_name, cls_name in ATTN_BUILDER_TARGETS:
        try:
            mod = import_module(mod_name)
        except ModuleNotFoundError:
            continue
        cls = getattr(mod, cls_name, None)
        if not isinstance(cls, type) or getattr(cls, _BUILDER_MARKER, False):
            continue
        for method_name in ("build", "update_block_table"):
            if method_name not in cls.__dict__:
                continue
            orig = cls.__dict__[method_name]
            if not callable(orig):
                continue

            @functools.wraps(orig)
            def _wrapped(self, *args, __orig=orig, **kwargs):
                with checkpoint_layers_scope(getattr(self, "layer_names", None)):
                    return __orig(self, *args, **kwargs)

            setattr(_wrapped, _WRAPPER, True)
            setattr(cls, method_name, _wrapped)
        setattr(cls, _BUILDER_MARKER, True)
        patched += 1
    return patched


def apply_model_runner_v2(module: ModuleType | None = None) -> bool:
    """Bind checkpoint_step_scope and worker req_ids on vLLM 0.33 GPUModelRunner."""
    target = import_module(MODEL_RUNNER_V2_MODULE) if module is None else module
    runner_cls = getattr(target, "GPUModelRunner", None)
    if not isinstance(runner_cls, type):
        return False
    if getattr(runner_cls, _RUNNER_MARKER, False):
        return False

    orig_execute = getattr(runner_cls, "execute_model", None)
    orig_prepare = getattr(runner_cls, "prepare_inputs", None)
    if not callable(orig_execute) or not callable(orig_prepare):
        return False

    @functools.wraps(orig_execute)
    def execute_model(self, scheduler_output, *args, **kwargs):
        with checkpoint_step_scope(scheduler_output):
            return orig_execute(self, scheduler_output, *args, **kwargs)

    @functools.wraps(orig_prepare)
    def prepare_inputs(self, scheduler_output, *args, **kwargs):
        input_batch = orig_prepare(self, scheduler_output, *args, **kwargs)
        if getattr(scheduler_output, TARGETS_ATTRIBUTE, None):
            checkpoint_batch = input_batch
            pcp_manager = getattr(self, "pcp_manager", None)
            global_batch = getattr(pcp_manager, "_global_batch", None)
            if global_batch is not None:
                checkpoint_batch = global_batch
            bind_checkpoint_requests(checkpoint_batch.req_ids)
        return input_batch

    setattr(execute_model, _WRAPPER, True)
    setattr(prepare_inputs, _WRAPPER, True)
    runner_cls._hcu_original_checkpoint_execute_model = orig_execute
    runner_cls._hcu_original_checkpoint_prepare_inputs = orig_prepare
    runner_cls.execute_model = execute_model
    runner_cls.prepare_inputs = prepare_inputs
    setattr(runner_cls, _RUNNER_MARKER, True)
    return True


def apply_model_runner_v1(module: ModuleType | None = None) -> bool:
    """Wrap vLLM 0.33 MRV1 GPUModelRunner.execute_model for checkpoint scope."""
    target = import_module(MODEL_RUNNER_V1_MODULE) if module is None else module
    runner_cls = getattr(target, "GPUModelRunner", None)
    if runner_cls is None:
        return False
    if getattr(runner_cls, _RUNNER_V1_MARKER, False):
        return False
    orig_execute = getattr(runner_cls, "execute_model", None)
    if not callable(orig_execute):
        return False

    execute_model = checkpoint_runner_scope(orig_execute)
    setattr(execute_model, _WRAPPER, True)
    runner_cls._hcu_original_checkpoint_execute_model = orig_execute
    runner_cls.execute_model = execute_model
    setattr(runner_cls, _RUNNER_V1_MARKER, True)
    return True


def apply_worker_patches() -> tuple[bool, int, bool, bool]:
    """Install builder, attention metadata, MRV2, and MRV1 checkpoint adapters."""
    return (
        apply_checkpoint_builder(),
        apply_attention_builders(),
        apply_model_runner_v2(),
        apply_model_runner_v1(),
    )
