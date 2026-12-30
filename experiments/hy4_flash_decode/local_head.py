# SPDX-License-Identifier: Apache-2.0
"""Optional shared DFly5 head for a private 96 GiB gfx938 worker."""

import torch
from vllm.model_executor.custom_op import op_registry_oot
from vllm.model_executor.layers.logits_processor import LogitsProcessor as BaseProcessor
from vllm.model_executor.layers.logits_processor import (
    UnquantizedEmbeddingMethod,
    UnquantizedLinearMethod,
)

from .lm76.runtime76 import K, N, mm76


class LocalHead(BaseProcessor):
    def _apply_head(self, lm_head, hidden_states, embedding_bias):
        if (
            self.head_dtype == torch.float32
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.is_cuda
            and hidden_states.is_contiguous()
            and hidden_states.shape[1] == K
            and not torch.is_grad_enabled()
            and not torch.is_autocast_enabled("cuda")
            and embedding_bias is None
            and isinstance(
                lm_head.quant_method,
                (UnquantizedLinearMethod, UnquantizedEmbeddingMethod),
            )
            and lm_head.weight.shape == (N, K)
            and lm_head.tp_size * N == 120832
            and lm_head.weight.dtype == torch.bfloat16
            and lm_head.weight.is_contiguous()
            and lm_head.weight.device == hidden_states.device
            and not lm_head.weight.is_neg()
            and not hidden_states.is_neg()
            and not torch.compiler.is_compiling()
        ):
            return mm76(hidden_states, lm_head)
        return super()._apply_head(lm_head, hidden_states, embedding_bias)


def build_processor(vocab_size):
    if vocab_size != 120832 or "LogitsProcessor" in op_registry_oot:
        return BaseProcessor(vocab_size)
    return LocalHead(vocab_size)
