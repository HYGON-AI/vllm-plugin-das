# SPDX-License-Identifier: Apache-2.0
"""Bound the gfx936 vocabulary projection to the measured TP1 layout."""

import torch
from vllm import envs
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)


def _project(x, weight):
    # Each batch multiplies the full K dimension by a disjoint vocabulary
    # slice. Write through a strided view to avoid a second logits allocation.
    rows = x.shape[0]
    out = x.new_empty((rows, weight.shape[0]))
    torch.bmm(
        x.expand(8, -1, -1),
        weight.view(8, -1, x.shape[1]).transpose(1, 2),
        out=out.view(rows, 8, -1).transpose(0, 1),
    )
    return out


class _GroupedHead(UnquantizedEmbeddingMethod):
    def apply(self, layer, x, bias=None):
        w = layer.weight
        if (
            bias is None
            and not envs.VLLM_BATCH_INVARIANT
            and x.ndim == 2 and 64 <= x.shape[0] <= 512 and x.shape[1] == 2048
            and w.shape == (248320, 2048)
            and x.dtype == w.dtype == torch.bfloat16
            and x.is_contiguous() and w.is_contiguous()
            and not torch.is_grad_enabled()
            and x.is_cuda and w.device == x.device
            and torch.cuda.get_device_properties(x.device).gcnArchName.split(":")[0] == "gfx936"
        ):
            return _project(x, w)
        return super().apply(layer, x, bias)


def configure_head(model, config):
    from .w4a8_moe import Qwen4PackedConfig, Qwen4PackedMethod

    if not isinstance(config.quant_config, Qwen4PackedConfig):
        return
    # A W4A8 rule can apply only to MTP or be ignored. Inspect Core's
    # constructed target runners once, outside the logits hot path.
    runners = getattr(model, "moe_layers", None)
    if not runners:
        return
    for runner in runners:
        experts = getattr(runner, "routed_experts", None)
        if not isinstance(getattr(experts, "quant_method", None), Qwen4PackedMethod):
            return
    head = getattr(model, "lm_head", None)
    if (
        config.parallel_config.tensor_parallel_size == 1
        and type(head) is ParallelLMHead
        and type(head.quant_method) is UnquantizedEmbeddingMethod
    ):
        head.quant_method = _GroupedHead()
