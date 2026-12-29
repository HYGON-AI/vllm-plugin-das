# SPDX-License-Identifier: Apache-2.0
"""Adapt channel INT8 checkpoint rows to Core's replicated BF16 indexer."""
from collections.abc import Callable, Iterable, Iterator

import torch

from .ct_w4a8_schema import has_channel_w4a8_group, schema_matches


def bf16_indexer_weights(
    weights: Iterable[tuple[str, torch.Tensor]],
    *,
    selected: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Join only INT8 wk pairs. Core filters other stages later in the stream."""
    pending: dict[str, torch.Tensor] = {}
    native_scales: set[str] = set()
    for name, tensor in weights:
        scale = name.endswith(".indexer.wk.weight_scale")
        if not (scale or name.endswith(".indexer.wk.weight")):
            yield name, tensor
            continue
        key = name.removesuffix("_scale")
        if selected is not None and not selected(key.removesuffix(".weight")):
            yield name, tensor
            continue
        other = key if scale else key + "_scale"
        if name in pending or (not scale and other in native_scales):
            raise ValueError(f"duplicate indexer tensor {name}")
        if name in native_scales:
            native_scales.remove(name)
            yield name, tensor
            continue
        if not scale and tensor.dtype != torch.int8:
            # A native FP8 scale can arrive first. Otherwise remember only
            # its name, since BF16 weights can also arrive without scales.
            if other in pending:
                yield other, pending.pop(other)
            else:
                native_scales.add(other)
            yield name, tensor
            continue
        if other not in pending:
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


def _channel_w8a8(scheme, default_format):
    return (isinstance(scheme, dict)
            and (scheme.get("format") or default_format) == "int-quantized"
            and not scheme.get("output_activations")
            and schema_matches(scheme.get("weights"), scheme.get("input_activations"), weight_bits=8))


def _wk_path(name):
    # Core accepts all three checkpoint roots. MTP inserts mtp_block only
    # when looking up the runtime module, not in the CT checkpoint rule.
    return (name.removeprefix("model.").removeprefix("language_model.")
            .replace(".mtp_block.self_attn.", ".self_attn.", 1))


def _indexer_selector(model, cfg):
    packed = cfg.get("format") == "pack-quantized" or has_channel_w4a8_group(cfg)
    quant = getattr(model, "quant_config", None)
    resolve = getattr(quant, "get_scheme_dict", None)
    if not packed and not callable(resolve):
        return None
    local = {
        _wk_path(name): layer for name, layer in model.named_modules()
        if name.endswith(".indexer.wk")
        and getattr(layer, "weight_scale", None) is None
        and getattr(layer, "weight_scale_inv", None) is None
        and getattr(getattr(layer, "weight", None), "dtype", None) == torch.bfloat16
    }
    if not local:
        return None
    unused = getattr(model, "is_unused_checkpoint_weight", None)

    def selected(name):
        # Core may have filtered the other half of a target-only pair out
        # with its safetensors shard. Leave such keys for the native loader.
        if callable(unused) and unused(name + ".weight"):
            return False
        wk = local.get(_wk_path(name))
        if wk is None:
            return False
        scheme = resolve(wk, name) if callable(resolve) else None
        if scheme is not None or not packed:
            return _channel_w8a8(scheme, cfg.get("format"))
        # Legacy packed readers can lack a WK rule or a CT resolver. Keep
        # their per-row pairs, but never interpret an explicit ignore as INT8.
        from vllm.model_executor.layers.quantization.compressed_tensors.utils import should_ignore_layer

        return not should_ignore_layer(name, getattr(quant, "ignore", cfg.get("ignore", ())),
                                       getattr(quant, "packed_modules_mapping", {}))

    return selected


def _bind_core_loader(owner):
    """Keep the Core loader and post-load fusion for CT DSA checkpoints."""
    from functools import wraps

    from ..environment import optional_custom_ops_allowed

    original = owner.load_weights
    if getattr(original, "_hcu_indexer_int8", False):
        return

    @wraps(original)
    def load_weights(self, weights):
        cfg = getattr(getattr(self, "config", None), "quantization_config", None)
        if (isinstance(cfg, dict) and cfg.get("quant_method") == "compressed-tensors"
                and optional_custom_ops_allowed()):
            selected = _indexer_selector(self, cfg)
            if selected is not None:
                weights = bf16_indexer_weights(weights, selected=selected)
        return original(self, weights)

    load_weights._hcu_indexer_int8 = True
    owner.load_weights = load_weights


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
