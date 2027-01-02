# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Bound mixed-prefill reader admission to the actual Qwen4 MTP first pass."""

from __future__ import annotations

from contextvars import ContextVar
from functools import wraps
import logging

from hcu_adapter.bridges.vllm_capabilities import uses_gpu_model_runner

from ..environment import optional_custom_ops_allowed

try:
    from vllm.logger import init_logger

    logger = init_logger(f"vllm.{__name__}")
except Exception:  # pragma: no cover
    logger = logging.getLogger(__name__)

_FIRST_PREFILL: ContextVar[bool] = ContextVar("hcu_qwen4_mtp_first_prefill", default=False)
_HIT_LOGGED = False


def in_first_prefill() -> bool:
    return _FIRST_PREFILL.get()


def _admitted(speculator, mode, *, qwen4_mtp_cls, cudagraph_mode_cls) -> bool:
    if not optional_custom_ops_allowed():
        return False
    if not isinstance(getattr(speculator, "model", None), qwen4_mtp_cls):
        return False
    config = getattr(speculator, "vllm_config", None)
    if config is None:
        return False
    parallel = config.parallel_config
    speculative = config.speculative_config
    return (
        uses_gpu_model_runner(config)
        and config.cache_config.cache_dtype in ("fp8_e4m3", "fp8_e5m2")
        and config.compilation_config.cudagraph_mode
        in (cudagraph_mode_cls.FULL_AND_PIECEWISE, cudagraph_mode_cls.FULL_DECODE_ONLY)
        and mode in (cudagraph_mode_cls.NONE, cudagraph_mode_cls.PIECEWISE)
        and speculative is not None
        and speculative.method == "mtp"
        and not getattr(speculative, "enable_adaptive_verification", False)
        and getattr(parallel, "prefill_context_parallel_size", 1) == 1
        and getattr(parallel, "decode_context_parallel_size", 1) == 1
    )


def install() -> bool:
    """Wrap ``MTPSpeculator._prefill`` once to scope Qwen4 MTP mixed-prefill reader reuse."""
    try:
        from vllm.config import CUDAGraphMode
        from vllm.models.qwen4_exp.amd.mtp import Qwen4ExpMTP
        from vllm.v1.worker.gpu.spec_decode.mtp.speculator import MTPSpeculator
    except Exception:
        return False

    original = getattr(MTPSpeculator, "_prefill", None)
    if not callable(original):
        return False
    if getattr(original, "_hcu_qwen4_mixed_prefill", False):
        return True

    @wraps(original)
    def prefill(
        self,
        num_reqs,
        num_tokens,
        attn_metadata,
        slot_mappings,
        num_tokens_across_dp,
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
        mm_inputs=None,
        skip_sample=False,
    ):
        global _HIT_LOGGED
        admitted = _admitted(
            self,
            cudagraph_runtime_mode,
            qwen4_mtp_cls=Qwen4ExpMTP,
            cudagraph_mode_cls=CUDAGraphMode,
        )
        if admitted and not _HIT_LOGGED:
            _HIT_LOGGED = True
            logger.info("HCU Qwen4 MTP first mixed-prefill G12/MMAC reader active")
        token = _FIRST_PREFILL.set(admitted)
        try:
            return original(
                self,
                num_reqs,
                num_tokens,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
                mm_inputs,
                skip_sample,
            )
        finally:
            _FIRST_PREFILL.reset(token)

    prefill._hcu_qwen4_mixed_prefill = True
    MTPSpeculator._prefill = prefill
    return True


__all__ = ["in_first_prefill", "install", "_admitted"]
