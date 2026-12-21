# SPDX-License-Identifier: Apache-2.0
"""Run the native M-RoPE kernel directly on HY4's NeoX tail views."""

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.rotary_embedding.mrope import (
    MRotaryEmbedding,
    _triton_mrope_forward,
)
from vllm.platforms import current_platform
from vllm.triton_utils import triton

from ..hy_v4_flash.dfly_rotary import HYV4StandardRotaryEmbedding

logger = init_logger("vllm.hy4.strided_mrope")


class StridedMRotaryEmbedding(HYV4StandardRotaryEmbedding):
    def forward(self, positions, query, key):
        rotary = self.rotary
        rows = query.shape[0]
        if (positions.ndim != 2 or positions.shape != (3, rows) or rows == 0
                or query.ndim != 3 or query.shape[-1] != 64
                or key.shape != (rows, 1, 64)
                or query.dtype != torch.bfloat16 or key.dtype != query.dtype
                or not query.is_cuda or positions.device != query.device or key.device != query.device
                or query.stride(2) != 1 or key.stride(2) != 1
                or query.stride(1) < 64
                or query.stride(0) < (query.shape[1] - 1) * query.stride(1) + 64
                or key.stride(0) < 64
                or type(rotary) is not MRotaryEmbedding
                or rotary.head_size != 64 or rotary.rotary_dim != 64
                or not rotary.mrope_section):
            return super().forward(positions, query, key)

        cos, sin = rotary._match_cos_sin_cache_dtype(query)[positions].chunk(2, dim=-1)
        heads = query.shape[1]
        single_wave = current_platform.is_rocm() and not rotary.is_neox_style
        # The native head stride is shared between Q and K. K has one head, so
        # its addressing only depends on its token stride.
        _triton_mrope_forward[(rows,)](
            query, key, cos.contiguous(), sin.contiguous(), rows,
            query.stride(0), key.stride(0), heads, 1, query.stride(1), 64,
            triton.next_power_of_2(heads), 1, 64, *rotary.mrope_section,
            rotary.mrope_interleaved, rotary.is_neox_style,
            num_warps=1 if single_wave else 4,
        )
        logger.info_once("HY4 strided M-RoPE active")
        return query, key
