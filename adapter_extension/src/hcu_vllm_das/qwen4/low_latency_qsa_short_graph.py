# SPDX-License-Identifier: Apache-2.0
"""A short QSA graph beside the unrestricted V2 target verification graph.

Only capture-time QSA Python bounds differ. Native input/output buffers, KV
allocation, model limits, MTP graphs and unrestricted graph entries are shared.
"""
from contextvars import ContextVar
from dataclasses import dataclass, replace
from functools import wraps
import os

SHORT_CONTEXT = 16384
_capture_bound = ContextVar('qwen4_qsa_capture_bound', default=None)
_stats = dict(captured=0, short_replays=0, long_replays=0)


def audit():
    return dict(enabled=os.getenv('HCU_QWEN4_SHORT_CONTEXT_GRAPH', '1') == '1',
                short_context=SHORT_CONTEXT, runner='v2', **_stats)


def _qsa_bounds(metadata, qsa_type):
    if not isinstance(metadata, dict):
        return None
    values = [value.max_seq_len for value in metadata.values()
              if isinstance(value, qsa_type)]
    return max(values) if values and min(values) > 0 else None


def _supported(config):
    model = config.model_config
    parallel = config.parallel_config
    return (str(getattr(model.hf_text_config, 'model_type', '')).startswith('qwen4_exp')
            and model.max_model_len > SHORT_CONTEXT
            and config.num_speculative_tokens == 2 and config.lora_config is None
            and parallel.tensor_parallel_size == parallel.pipeline_parallel_size
            == parallel.data_parallel_size == 1)


def _eligible(descriptor, full_mode):
    return (descriptor.cg_mode == full_mode and descriptor.num_tokens == 3
            and descriptor.num_reqs == 1 and descriptor.uniform_token_count == 3
            and descriptor.num_active_loras == 0 and descriptor.num_ubatches == 1)


def enable():
    if os.getenv('HCU_QWEN4_SHORT_CONTEXT_GRAPH', '1') != '1':
        return
    from vllm.config.compilation import CUDAGraphMode
    from vllm.models.qwen4_exp.common.qsa_cache import QSAForwardMetadata
    from vllm.v1.worker.gpu.cudagraph_utils import (
        BatchExecutionDescriptor, CudaGraphManager, ModelCudaGraphManager,
    )
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    original_capture = CudaGraphManager.capture
    if getattr(original_capture, '_hcu_qwen4_short_context', False):
        return

    @dataclass(frozen=True)
    class ShortContextDescriptor(BatchExecutionDescriptor):
        qsa_max_seq_len: int = SHORT_CONTEXT

    def short_descriptor(descriptor):
        return ShortContextDescriptor(**vars(descriptor))

    original_prepare = MambaHybridModelState.prepare_attn

    @wraps(original_prepare)
    def prepare(self, *args, **kwargs):
        metadata = original_prepare(self, *args, **kwargs)
        if not _supported(self.vllm_config):
            return metadata
        # Native CPU metadata includes the scheduled speculative positions.
        # Capture/dummy calls also update this bound, avoiding a stale short
        # bound if a subsequent profiling run stages a longer dummy context.
        self._hcu_qwen4_qsa_bound = _qsa_bounds(metadata, QSAForwardMetadata)
        bound = _capture_bound.get()
        if bound is not None:
            metadata = {
                key: replace(value, max_seq_len=min(value.max_seq_len, bound))
                if isinstance(value, QSAForwardMetadata) else value
                for key, value in metadata.items()
            }
        return metadata

    model_capture = ModelCudaGraphManager.capture

    @wraps(model_capture)
    def capture_model(self, model, model_state, *args, **kwargs):
        self._hcu_qwen4_qsa_state = model_state
        return model_capture(self, model, model_state, *args, **kwargs)

    @wraps(original_capture)
    def capture(self, create_forward_fn, *args, **kwargs):
        if not isinstance(self, ModelCudaGraphManager) or not _supported(self.vllm_config):
            return original_capture(self, create_forward_fn, *args, **kwargs)
        original_descs = self._capture_descs
        extra = [short_descriptor(desc)
                 for desc in original_descs.get(CUDAGraphMode.FULL, [])
                 if _eligible(desc, CUDAGraphMode.FULL)]
        if not extra:
            return original_capture(self, create_forward_fn, *args, **kwargs)
        self._capture_descs = dict(original_descs)
        self._capture_descs[CUDAGraphMode.FULL] = original_descs[CUDAGraphMode.FULL] + extra

        def create(descriptor, warmup):
            bound = SHORT_CONTEXT if isinstance(descriptor, ShortContextDescriptor) else None
            token = _capture_bound.set(bound)
            try:
                return create_forward_fn(descriptor, warmup)
            finally:
                _capture_bound.reset(token)

        try:
            result = original_capture(self, create, *args, **kwargs)
            _stats['captured'] += sum(desc in self.graphs for desc in extra)
            return result
        finally:
            # Native dispatch candidates and capture descriptors stay intact.
            # release_graphs() clears both kinds of keys from the same map.
            self._capture_descs = original_descs

    original_run = ModelCudaGraphManager.run_fullgraph

    @wraps(original_run)
    def run(self, descriptor):
        if _supported(self.vllm_config) and _eligible(descriptor, CUDAGraphMode.FULL):
            state = getattr(self, '_hcu_qwen4_qsa_state', None)
            bound = getattr(state, '_hcu_qwen4_qsa_bound', None)
            short = short_descriptor(descriptor)
            if bound is not None and 0 < bound <= SHORT_CONTEXT and short in self.graphs:
                _stats['short_replays'] += 1
                return original_run(self, short)
            _stats['long_replays'] += 1
        return original_run(self, descriptor)

    capture._hcu_qwen4_short_context = True
    MambaHybridModelState.prepare_attn = prepare
    ModelCudaGraphManager.capture = capture_model
    CudaGraphManager.capture = capture
    ModelCudaGraphManager.run_fullgraph = run
