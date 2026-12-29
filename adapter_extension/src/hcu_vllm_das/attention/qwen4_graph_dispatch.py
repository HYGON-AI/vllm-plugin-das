# SPDX-License-Identifier: Apache-2.0
"""Diagnostic Qwen4 FP8 reader scope for target decode FULL graphs."""

import logging
from contextvars import ContextVar
from functools import wraps

from hcu_vllm_das.environment import optional_custom_ops_allowed

logger = logging.getLogger("vllm.hcu_qwen4_phase_diagnostic")
_TARGET_FULL = ContextVar("hcu_qwen4_target_full_capture", default=False)
_TARGET_FULL_WARMUP = ContextVar("hcu_qwen4_target_full_warmup", default=False)
_FP8_CACHE_DTYPES = frozenset({"fp8_e4m3", "fp8_e5m2"})
TARGET_FULL_G12_MAX_TOKENS = 256


def in_target_full_capture():
    return _TARGET_FULL.get()


def in_target_full_warmup():
    return _TARGET_FULL_WARMUP.get()


def install(target_models, qsa_layer):
    from ..qwen4_moe_config import CORE_ARCH, RELEASED_ARCH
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
    # 0.36 resolves the released alias to the same Core class but keeps
    # the original HF architecture in the graph manager's ModelConfig.
    if CORE_ARCH in architectures:
        architectures.add(RELEASED_ARCH)
    admitted_modes = frozenset({
        CUDAGraphMode.FULL_AND_PIECEWISE,
        CUDAGraphMode.FULL_DECODE_ONLY,
    })

    @wraps(capture)
    def capture_target(self, create_forward_fn, *args, **kwargs):
        if not isinstance(self, ModelCudaGraphManager):
            return capture(self, create_forward_fn, *args, **kwargs)
        config = getattr(self, "vllm_config", None)
        model_architectures = getattr(getattr(config, "model_config", None), "architectures", None)
        if not model_architectures or architectures.isdisjoint(model_architectures):
            return capture(self, create_forward_fn, *args, **kwargs)
        cache_dtype = getattr(getattr(config, "cache_config", None), "cache_dtype", None)
        resolved_mode = getattr(self, "cudagraph_mode", None)
        admitted = bool(
            resolved_mode in admitted_modes
            and cache_dtype in _FP8_CACHE_DTYPES
            and type(getattr(self, "decode_query_len", None)) is int
            and 1 <= self.decode_query_len <= 4
            and optional_custom_ops_allowed()
        )
        logger.info(
            "Qwen4 G12 manager receipt manager=%s resolved_mode=%s "
            "architectures=%s cache_dtype=%s admitted=%s",
            type(self).__name__, resolved_mode, model_architectures,
            cache_dtype, admitted,
        )
        if not admitted:
            return capture(self, create_forward_fn, *args, **kwargs)

        def create_target_forward(desc, warmup=None):
            # Core 0.36 prepares a fresh forward from the descriptor alone.
            # Older factories receive a flag and run both phases with NONE.
            forward = (create_forward_fn(desc) if warmup is None
                       else create_forward_fn(desc, warmup=warmup))
            if (
                desc.cg_mode != CUDAGraphMode.FULL
                or desc.num_ubatches != 1
                or (desc.uniform_token_count is None and desc.max_query_len is None)
            ):
                return forward

            @wraps(forward)
            def run(mode):
                # Core may skip warmup for descriptors in a warmed regime.
                warming = mode == CUDAGraphMode.NONE if warmup is None else warmup
                if warming:
                    logger.info(
                        "Qwen4 G12 FULL descriptor receipt n=%s uniform=%s max_q=%s ubatches=%s",
                        desc.num_tokens, desc.uniform_token_count, desc.max_query_len,
                        desc.num_ubatches,
                    )
                token = _TARGET_FULL.set(True)
                warmup_token = _TARGET_FULL_WARMUP.set(warming)
                try:
                    return forward(mode)
                finally:
                    _TARGET_FULL_WARMUP.reset(warmup_token)
                    _TARGET_FULL.reset(token)

            return run

        return capture(self, create_target_forward, *args, **kwargs)

    @wraps(gather)
    def gather_target(self, scheduler_output, dummy_run):
        result = gather(self, scheduler_output, dummy_run)
        state, _ = result
        # Profiling and FULL capture also execute the resolver. Start the
        # counters at the first scheduled batch, including draft QSA layers.
        # MRV2 kernel warmup also submits non-dummy batches before capture.
        if (not dummy_run and not getattr(self, "_hcu_qsa_checked", False)
                and getattr(getattr(self, "cudagraph_manager", None), "graphs", None)):
            config = getattr(self, "vllm_config", None)
            options = getattr(config, "additional_config", None) or {}
            if "hcu_qwen4_hisparse" in options and optional_custom_ops_allowed():
                for layer in self.compilation_config.static_forward_context.values():
                    if isinstance(layer, qsa_layer):
                        host = getattr(layer.impl, "_hcu_hisparse", None)
                        if host is not None:
                            host.begin_serving(layer.layer_name)
            self._hcu_qsa_checked = True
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
        if not isinstance(model, target_models) or not optional_custom_ops_allowed():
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
            ) in ((8, 1, 256), (16, 2, 256)):
                # Keep GDN's prefill_runs_as_decode_np and other per-row state.
                return state._replace(decode_graph_eligible=False), None
        return result

    capture_target._hcu_qwen4_phase_isolation = True
    CudaGraphManager.capture = capture_target
    GPUModelRunner.gather_batch_req_state = gather_target
