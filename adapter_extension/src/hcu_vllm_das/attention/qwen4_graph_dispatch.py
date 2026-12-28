# SPDX-License-Identifier: Apache-2.0
"""Diagnostic Qwen4 FP8 reader scope for target decode FULL graphs."""

import logging
from contextvars import ContextVar
from functools import wraps

logger = logging.getLogger("vllm.hcu_qwen4_phase_diagnostic")
_TARGET_FULL = ContextVar("hcu_qwen4_target_full_capture", default=False)
_TARGET_FULL_WARMUP = ContextVar("hcu_qwen4_target_full_warmup", default=False)
_FP8_CACHE_DTYPES = frozenset({"fp8_e4m3", "fp8_e5m2"})
TARGET_FULL_G12_MAX_TOKENS = 256


def in_target_full_capture():
    return _TARGET_FULL.get()


def in_target_full_warmup():
    return _TARGET_FULL_WARMUP.get()


def install_decode_phase():
    """Preserve the pre-mask MRV2 request phase on QSA side metadata."""
    import numpy as np
    from vllm.models.qwen4_exp.common.qsa_cache import QSAForwardMetadata
    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    prepare = MambaHybridModelState.prepare_attn
    if getattr(prepare, "_hcu_qsa_decode_phase", False):
        return

    @wraps(prepare)
    def with_phase(self, input_batch, *args, **kwargs):
        # A prompt extension may be masked out of Core's is_prefilling tensor.
        # Use only the CPU array and attach the decision to this batch.
        flags = getattr(input_batch, "is_prefilling_np", None)
        count = getattr(input_batch, "num_reqs", 0)
        decode = (
            isinstance(flags, np.ndarray)
            and flags.dtype == np.bool_
            and flags.ndim == 1
            and 0 < count <= len(flags)
            and not flags[:count].any()
        )
        result = prepare(self, input_batch, *args, **kwargs)
        if isinstance(result, dict):
            for meta in result.values():
                if isinstance(meta, QSAForwardMetadata):
                    meta._hcu_qsa_decode_only = decode
        return result

    with_phase._hcu_qsa_decode_phase = True
    MambaHybridModelState.prepare_attn = with_phase


def install(target_models, qsa_layer):
    from vllm.config import CUDAGraphMode
    from vllm.v1.worker.gpu.cudagraph_utils import (
        CudaGraphManager,
        ModelCudaGraphManager,
    )
    from vllm.v1.worker.gpu.model_runner import BatchReqState, GPUModelRunner

    capture = CudaGraphManager.capture
    gather = GPUModelRunner.gather_batch_req_state
    if getattr(capture, "_hcu_qwen4_phase_isolation", False):
        return

    architectures = {model.__name__ for model in target_models}
    admitted_modes = frozenset({
        CUDAGraphMode.FULL_AND_PIECEWISE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    })

    @wraps(capture)
    def capture_target(self, create_forward_fn, progress_bar_desc="Capturing CUDA graphs"):
        config = getattr(self, "vllm_config", None)
        model_architectures = getattr(getattr(config, "model_config", None), "architectures", None)
        cache_dtype = getattr(getattr(config, "cache_config", None), "cache_dtype", None)
        resolved_mode = getattr(self, "cudagraph_mode", None)
        admitted = bool(
            isinstance(self, ModelCudaGraphManager)
            and resolved_mode in admitted_modes
            and cache_dtype in _FP8_CACHE_DTYPES
            and type(getattr(self, "decode_query_len", None)) is int
            and 1 <= self.decode_query_len <= 4
            and model_architectures
            and architectures.intersection(model_architectures)
        )
        logger.info(
            "Qwen4 G12 manager receipt manager=%s resolved_mode=%s "
            "architectures=%s cache_dtype=%s admitted=%s",
            type(self).__name__, resolved_mode, model_architectures,
            cache_dtype, admitted,
        )
        if not admitted:
            return capture(self, create_forward_fn, progress_bar_desc)

        def create_target_forward(desc, warmup):
            forward = create_forward_fn(desc, warmup=warmup)
            if (
                desc.cg_mode != CUDAGraphMode.FULL
                or desc.num_ubatches != 1
                or (desc.uniform_token_count is None and desc.max_query_len is None)
            ):
                return forward
            if warmup:
                logger.info(
                    "Qwen4 G12 FULL descriptor receipt n=%s uniform=%s max_q=%s ubatches=%s",
                    desc.num_tokens, desc.uniform_token_count, desc.max_query_len,
                    desc.num_ubatches,
                )

            @wraps(forward)
            def run(mode):
                # Core calls FULL warmup and capture forwards with mode=NONE.
                # Run the same reader in warmup to initialize before capture.
                token = _TARGET_FULL.set(True)
                warmup_token = _TARGET_FULL_WARMUP.set(warmup)
                try:
                    return forward(mode)
                finally:
                    _TARGET_FULL_WARMUP.reset(warmup_token)
                    _TARGET_FULL.reset(token)

            return run

        return capture(self, create_target_forward, progress_bar_desc)

    @wraps(gather)
    def gather_target(self, scheduler_output, dummy_run):
        result = gather(self, scheduler_output, dummy_run)
        state, _ = result
        if dummy_run or not isinstance(state, BatchReqState) or not state.has_prefill:
            return result
        compilation = getattr(self, "compilation_config", None)
        if getattr(compilation, "cudagraph_mode", None) not in admitted_modes:
            return result
        if (
            type(getattr(self, "decode_query_len", None)) is not int
            or not 1 <= self.decode_query_len <= 4
            or type(state.num_tokens) is not int
            or not 1 <= state.num_tokens <= TARGET_FULL_G12_MAX_TOKENS
        ):
            return result
        model = getattr(self, "model", None)
        if not isinstance(model, target_models):
            return result
        for module in model.modules():
            if not isinstance(module, qsa_layer):
                continue
            impl = getattr(module, "impl", None)
            if getattr(impl, "kv_cache_dtype", None) in _FP8_CACHE_DTYPES and callable(
                getattr(impl, "_hcu_qsa_reader", None)
            ) and (
                getattr(impl, "num_heads", None),
                getattr(impl, "num_kv_heads", None),
                getattr(impl, "head_size", None),
            ) in (
                ((8, 1, 256), (16, 2, 256))
                if getattr(impl, "_hcu_unchunk_decode", False)
                else ((8, 1, 256),)
            ):
                # Keep GDN's prefill_runs_as_decode_np and other per-row state.
                return state._replace(decode_graph_eligible=False), None
        return result

    capture_target._hcu_qwen4_phase_isolation = True
    CudaGraphManager.capture = capture_target
    GPUModelRunner.gather_batch_req_state = gather_target
