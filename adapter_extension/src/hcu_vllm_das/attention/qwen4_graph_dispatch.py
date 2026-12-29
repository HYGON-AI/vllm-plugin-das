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


def hisparse_options(config):
    # Core also accepts a non-mapping SupportsHash for additional_config.
    extra = getattr(config, "additional_config", None)
    return extra.get("hcu_qwen4_hisparse") if isinstance(extra, dict) else None


def in_target_full_capture():
    return _TARGET_FULL.get()


def in_target_full_warmup():
    return _TARGET_FULL_WARMUP.get()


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
        if isinstance(self, ModelCudaGraphManager) and hisparse_options(config) is not None:
            # A fused writer can be the very first cache access. Bind outside
            # capture even with zero warmup passes, including PIECEWISE.
            compilation = getattr(config, "compilation_config", None)
            for layer in getattr(compilation, "static_forward_context", {}).values():
                if isinstance(layer, qsa_layer):
                    host = getattr(layer.impl, "_hcu_hisparse", None)
                    cache = getattr(layer, "kv_cache", None)
                    if host is not None and getattr(cache, "ndim", 0) == 4:
                        host.bind(cache)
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
        # Profiling and FULL capture also execute the resolver. Start the
        # counters at the first scheduled batch, including draft QSA layers.
        # Core wraps the entire V2 compile_or_warm_up_model in eplb.suppress(),
        # including non-dummy JIT batches when graph capture is disabled.
        if not dummy_run and not getattr(self, "_hcu_qsa_checked", False):
            config = getattr(self, "vllm_config", None)
            manager = getattr(self, "cudagraph_manager", None)
            if hisparse_options(config) is None:
                self._hcu_qsa_checked = True
            elif not getattr(getattr(self, "eplb", None), "suppressed", False) and (
                manager is None or manager.graphs
                or getattr(manager, "_graphs_captured", False)
                or not manager.needs_capture()
            ):
                # PIECEWISE keeps its descriptors after capture but never
                # populates the FULL graph dictionary. Skip early warmup.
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
        if not isinstance(model, target_models):
            return result
        for module in model.modules():
            if not isinstance(module, qsa_layer):
                continue
            impl = getattr(module, "impl", None)
            if getattr(impl, "kv_cache_dtype", None) not in _FP8_CACHE_DTYPES or not callable(
                getattr(impl, "_hcu_qsa_reader", None)
            ):
                continue
            shape = (
                getattr(impl, "num_heads", None),
                getattr(impl, "num_kv_heads", None),
                getattr(impl, "head_size", None),
            )
            if shape == (8, 1, 256) or (
                shape == (16, 2, 256) and getattr(impl, "_hcu_hisparse", None) is not None
            ):
                # Keep GDN's prefill_runs_as_decode_np and other per-row state.
                return state._replace(decode_graph_eligible=False), None
        return result

    capture_target._hcu_qwen4_phase_isolation = True
    CudaGraphManager.capture = capture_target
    GPUModelRunner.gather_batch_req_state = gather_target
