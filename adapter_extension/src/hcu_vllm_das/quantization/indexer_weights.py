# SPDX-License-Identifier: Apache-2.0
"""Adapt channel INT8 checkpoint rows to Core's replicated BF16 indexer."""
from collections.abc import Iterable, Iterator

import torch


def bf16_indexer_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
) -> Iterator[tuple[str, torch.Tensor]]:
    """Join only wk weight/scale pairs. Preserve all other projection formats."""
    pending: dict[str, torch.Tensor] = {}
    for name, tensor in weights:
        scale = name.endswith(".indexer.wk.weight_scale")
        quantized = name.endswith(".indexer.wk.weight") and tensor.dtype == torch.int8
        if not (scale or quantized):
            yield name, tensor
            continue
        key = name.removesuffix("_scale")
        other = key if scale else key + "_scale"
        if other not in pending:
            if name in pending:
                raise ValueError(f"duplicate indexer tensor {name}")
            pending[name] = tensor
            continue
        partner = pending.pop(other)
        matrix, factors = (partner, tensor) if scale else (tensor, partner)
        if (matrix.ndim != 2 or not factors.is_floating_point()
                or factors.shape != (matrix.shape[0], 1)):
            raise ValueError(f"expected a per-output-channel scale for {key}")
        # The upstream post-load hook fuses wk with its BF16 weights_proj.
        yield key, (matrix.float() * factors.to(matrix.device, torch.float32)).bfloat16()
    if pending:
        raise ValueError(f"unpaired INT8 indexer tensors: {sorted(pending)}")


def _bind_core_loader(owner):
    """Keep the Core loader and post-load fusion for packed DSA checkpoints."""
    from functools import wraps

    from ..environment import optional_custom_ops_allowed

    original = owner.load_weights
    if getattr(original, "_hcu_indexer_int8", False):
        return

    @wraps(original)
    def load_weights(self, weights):
        cfg = getattr(getattr(self, "config", None), "quantization_config", None)
        if (isinstance(cfg, dict) and cfg.get("quant_method") == "compressed-tensors"
                and cfg.get("format") == "pack-quantized" and optional_custom_ops_allowed()
                and _uses_bf16_indexer(self)):
            weights = bf16_indexer_weights(weights)
        return original(self, weights)

    load_weights._hcu_indexer_int8 = True
    owner.load_weights = load_weights


def _uses_bf16_indexer(model):
    """Defer to Core if any local indexer already owns a scale or non-BF16 weight."""
    found = False
    for name, layer in model.named_modules():
        if name.endswith(".indexer.wk"):
            if (getattr(layer, "weight_scale", None) is not None
                    or getattr(getattr(layer, "weight", None), "dtype", None) != torch.bfloat16):
                return False
            found = True
    return found


def install():
    """Join pairs on each Core reader before it splits the stream by child."""
    from hcu_adapter.infra import post_import

    from ..environment import optional_custom_ops_allowed

    if optional_custom_ops_allowed():
        # Explicit packed GLM FlashMLA can select Core's generic DSA reader.
        # It shares a base with V32. Leave the base and unrelated models alone.
        post_import.on_module_loaded(
            "vllm.model_executor.models.deepseek_v2",
            lambda module: _bind_core_loader(module.GlmMoeDsaForCausalLM),
        )
        post_import.on_module_loaded(
            "vllm.models.deepseek_v32.amd.model",
            # Join before AutoWeightsLoader groups by child module. An intervening
            # lm_head can split one channel pair across two backbone calls.
            lambda module: _bind_core_loader(module.DeepseekV32ForCausalLM),
        )
        post_import.on_module_loaded(
            "vllm.models.deepseek_v32.amd.mtp",
            lambda module: _bind_core_loader(module.DeepseekV32MTP),
        )
