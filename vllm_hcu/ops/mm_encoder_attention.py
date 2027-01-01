# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.

import torch
from vllm.model_executor.layers.attention.mm_encoder_attention import MMEncoderAttention
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from vllm_hcu.platforms.hcu import on_gfx946


@MMEncoderAttention.register_oot
class HcuMMEncoderAttention(MMEncoderAttention):
    def _forward_fa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens: torch.Tensor | None = None,
        max_seqlen: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Splitting a packed QKV projection leaves strided views. Flattening
        # batch and sequence in vLLM preserves those strides, but gfx946
        # varlen FlashAttention requires all three inputs to be contiguous.
        if self.attn_backend == AttentionBackendEnum.FLASH_ATTN and on_gfx946():
            query = query.contiguous()
            key = key.contiguous()
            value = value.contiguous()
        return super()._forward_fa(query, key, value, cu_seqlens, max_seqlen)
