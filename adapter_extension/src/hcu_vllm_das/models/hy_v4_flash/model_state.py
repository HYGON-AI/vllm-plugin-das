# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Preserve Core state handling while preparing positions for PCP segments."""

import os
from array import array

import numpy as np
import torch
from vllm.logger import init_logger
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

from .pcp_positions import prepare_pcp_positions


class _PositionBuffer(array):
    """Contiguous signed int32 staging accepted by Core's UVA buffer pool."""

    def clear(self):
        del self[:]


def _enable_text_mrope(rope, model):
    """Fast-path the exact text-only contract of HYV4 Flash VL on this worker."""
    from .vl_model import HYV4FlashVLForConditionalGeneration

    if type(model) is not HYV4FlashVLForConditionalGeneration or rope is None:
        return False
    target = rope.prefill_positions
    previous = getattr(target, "_staged_write_contents", None)
    if (rope.num_dims != 3 or not 0 < rope.max_model_len < 2**31
            or getattr(target, "write_contents", None) is None
            or target.dtype != torch.int32 or array("i").itemsize != 4
            or type(previous) is not list or previous):
        return False

    positions = array("i")
    positions.frombytes(np.arange(rope.max_model_len, dtype=np.int32).tobytes())
    original = rope.init_prefill_positions

    def init_prefill_positions(req_idx, model, prefill_token_ids, mm_features):
        n = len(prefill_token_ids)
        if (mm_features or type(model) is not HYV4FlashVLForConditionalGeneration
                or not 0 < n <= len(positions)):
            return original(req_idx, model, prefill_token_ids, mm_features)
        # vl_model.get_mrope_input_positions produces three identical axes and
        # zero decode delta for text. Stage the entire range, including KV hits.
        # Core owns slot reuse, copy order, and asynchronous device writes.
        row = positions[:n]
        rope.prefill_delta.np[req_idx] = 0
        for dim in range(3):
            target.stage_write(3 * req_idx + dim, 0, row)

    target._staged_write_contents = _PositionBuffer("i")
    rope.init_prefill_positions = init_prefill_positions
    return True


class HYV4FlashModelState(DeepseekV41ModelState):
    def __init__(self, vllm_config, model, encoder_cache, device):
        super().__init__(vllm_config, model, encoder_cache, device)
        compact_text = False
        text_requested = os.getenv("HCU_FLASH_P_TEXT_ROPE") == "1"
        if ((os.getenv("HCU_FLASH_P_SINGLE_ROPE_PREP") == "1" or text_requested)
                and vllm_config.parallel_config.prefill_context_parallel_size > 1):
            from .pcp_input_positions import install_single_prepare
            install_single_prepare(self, prepare_pcp_positions)
            if text_requested:
                from .pcp_input_positions import install_text_axes
                compact_text = install_text_axes(self.rope_state, model)
                init_logger(__name__).info_once("Flash text PCP axes without prompt staging enabled=%s", compact_text)
        if os.getenv("HCU_FLASH_P_GPU_INDEXER_PLAN") == "1":
            from .indexer_gpu_plan import install
            enabled = install(vllm_config)
            init_logger(__name__).info_once("Flash GPU PCP indexer plan enabled=%s", enabled)
        if not compact_text and os.getenv("HCU_HY4_FLASH_FAST_TEXT_MROPE") == "1":
            enabled = _enable_text_mrope(self.rope_state, model)
            init_logger(__name__).info_once(
                "HYV4 Flash packed text MRoPE enabled=%s", enabled
            )

    def prepare_inputs(self, input_batch, req_states):
        if (getattr(self, "_single_pcp_rope", False)
                and input_batch.pcp is not None):
            # DefaultModelState will call rope.prepare_positions. Route that
            # call to the local PCP coordinates, preserving Deepseek's
            # lookback and any other parent preparation exactly once.
            self._pcp_rope_batch = (input_batch, req_states)
            try:
                return super().prepare_inputs(input_batch, req_states)
            finally:
                self._pcp_rope_batch = None
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if input_batch.pcp is not None and self.rope_state is not None:
            # Core uses one request cursor for every segment of that request.
            # PCP's disjoint segments already carry their actual token positions.
            prepare_pcp_positions(self.rope_state, input_batch, req_states)
            model_inputs["positions"] = self.rope_state.get_positions(
                input_batch.num_tokens_after_padding
            )
        return model_inputs
