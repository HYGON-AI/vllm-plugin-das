# SPDX-License-Identifier: Apache-2.0
"""Bound mixed-prefill reader admission to the actual Qwen4 MTP first pass."""

from contextvars import ContextVar
from functools import wraps

from vllm.config import CUDAGraphMode
from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP
from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator

_FIRST_PREFILL = ContextVar("hcu_qwen4_mtp_first_prefill", default=False)


def in_first_prefill():
    return _FIRST_PREFILL.get()


def _admitted(speculator, mode):
    if not isinstance(speculator.model, Qwen4ExpMTP):
        return False
    config = speculator.vllm_config
    parallel = config.parallel_config
    speculative = config.speculative_config
    return (
        config.use_v2_model_runner
        and config.cache_config.cache_dtype in ("fp8_e4m3", "fp8_e5m2")
        and config.compilation_config.cudagraph_mode in (
            CUDAGraphMode.FULL_AND_PIECEWISE, CUDAGraphMode.FULL_DECODE_ONLY
        )
        and mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
        and speculative is not None
        and speculative.method == "mtp"
        and not speculative.enable_adaptive_verification
        and parallel.prefill_context_parallel_size == 1
        and parallel.decode_context_parallel_size == 1
    )


def install():
    original = MTPSpeculator._prefill
    if getattr(original, "_hcu_qwen4_mixed_prefill", False):
        return

    @wraps(original)
    def prefill(self, num_reqs, num_tokens, attn_metadata, slot_mappings,
                num_tokens_across_dp, cudagraph_runtime_mode=CUDAGraphMode.NONE,
                mm_inputs=None, skip_sample=False):
        token = _FIRST_PREFILL.set(_admitted(self, cudagraph_runtime_mode))
        try:
            return original(
                self, num_reqs, num_tokens, attn_metadata, slot_mappings,
                num_tokens_across_dp, cudagraph_runtime_mode, mm_inputs, skip_sample,
            )
        finally:
            _FIRST_PREFILL.reset(token)

    prefill._hcu_qwen4_mixed_prefill = True
    MTPSpeculator._prefill = prefill
