# SPDX-License-Identifier: Apache-2.0
"""Mixed storage for full-rank KDA projections, using Core's two linear methods."""
from __future__ import annotations

from types import MethodType

import torch
from vllm.config import get_current_vllm_config_or_none
from vllm.model_executor.layers.linear import (
    LinearMethodBase,
    MergedColumnParallelLinear,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization.compressed_tensors.utils import (
    should_ignore_layer,
)
from vllm.model_executor.utils import is_weights_pre_processed

from .checkpoint_audit import _excluded_module


_BRANCHES = ("q_proj", "k_proj", "v_proj", "g_proj", "f_a_proj", "b_proj")


def projection_transform(projections, prefixes):
    """Index only constructed projections. Core applies prefix renames next."""
    targets = {}
    for src, (dst, shard) in projections.items():
        # Keep the original namespace until Core renames it. Substring maps
        # would also rename the same path under an unrelated outer module.
        targets[src] = (dst, shard)
        for old, new in prefixes.items():
            if new and src.startswith(new) and dst.startswith(new):
                targets[old + src[len(new):]] = (old + dst[len(new):], shard)

    def route(weights):
        for name, tensor in weights:
            hit = targets.get(name)
            if hit is not None:
                name, shard = hit
                # Core's direct reload plan credits an entire merged parameter
                # for any one shard. Use the official loader fallback for this
                # group only. No actual weight data is cloned.
                tensor = tensor.clone() if tensor.is_meta else tensor.detach()
                tensor.shard_id = shard
            yield name, tensor

    return route


def select_projection(config, layer, prefix):
    """Core's full-rank layout has one replicated Fa and TP-local output padding."""
    if (not isinstance(layer, MergedColumnParallelLinear)
            or getattr(layer, "replicated_shard_id", None) != 4
            or layer.shard_ids != tuple(range(len(_BRANCHES)))):
        return None
    # An explicit exclusion of the entire layer precedes per-shard rules.
    # Asking the default CT fused matcher here would reject any mixed group.
    if (_excluded_module(prefix, config.modules_to_not_convert)
            or should_ignore_layer(prefix, config.ignore, use_fnmatch=True)):
        return UnquantizedLinearMethod()
    parent = prefix.rpartition(".")[0]
    names = [f"{parent}.{name}" for name in _BRANCHES]
    fused = not config.legacy_format and should_ignore_layer(
        prefix, config.dense_modules, use_fnmatch=True
    )
    if fused:
        ignored = [config._ignored(name) for name in names]
        if all(ignored):
            return UnquantizedLinearMethod()
        if not any(ignored):
            return config._ct_method(layer, prefix)
        # A broad include also matches the synthetic packed name. Only an
        # explicit fused target takes precedence over shard selection.
        if prefix in config.dense_modules:
            raise ValueError(f"Fused INT8 declaration conflicts with ignored shards at {prefix}")
    enabled = tuple(config.is_quantized_linear(name) for name in names)
    if all(enabled):
        # Uniform declarations may name just the constituent projections.
        return config._ct_method(layer, names[0])
    if not any(enabled):
        if fused:
            raise ValueError(f"Fused INT8 declaration conflicts with ignored shards at {prefix}")
        if all(config._ignored(name) for name in names):
            return UnquantizedLinearMethod()
        return None
    if enabled != (True, True, True, False, False, False):
        raise ValueError(f"Unsupported SlimQuant KDA branch precisions at {prefix}: {enabled}")
    if layer.has_bias or layer.params_dtype != torch.bfloat16:
        raise ValueError("Mixed SlimQuant KDA requires a bias-free BF16 projection")
    return SplitProjection()


class SplitProjection(LinearMethodBase):
    """Let Core own the QKV quantization, replicated shard and output padding."""

    requires_device_loading = False
    supports_pre_processed_weights = True

    def create_weights(self, layer, input_size, output_partition_sizes, **kwargs):
        prefix = layer.prefix
        parent = prefix.rpartition(".")[0]
        sizes = layer.output_sizes[:len(_BRANCHES)]
        # Fa is already expanded by TP in the parent. Pass the original width
        # to the replicated child and let it perform that expansion once.
        gate_sizes = [sizes[3], output_partition_sizes[4], sizes[5]]
        layer.requires_unquantized_input = True
        layer.register_parameter("weight", None)
        common = dict(params_dtype=layer.params_dtype, bias=False, return_bias=False)
        layer.qkv = MergedColumnParallelLinear(
            input_size, sizes[:3], quant_config=layer.quant_config,
            prefix=f"{parent}.q_proj", **common,
        )
        layer.fp_gate = type(layer)(
            input_size, gate_sizes, replicated_shard_id=1, tp_size=layer.tp_size,
            padding_size=layer.padding_size, quant_config=None, prefix=f"{prefix}.fp_gate",
            **common,
        )
        config = get_current_vllm_config_or_none()
        self._dummy = getattr(getattr(config, "load_config", None), "load_format", None) == "dummy"
        # Layerwise reload skips quant methods on parameterless parents.
        # Core's module hook runs after both children in every reload mode.
        self._prefix = prefix
        if hasattr(layer, "process_weights_after_loading"):
            raise ValueError(f"Unexpected existing projection post-load hook at {prefix}")
        layer.process_weights_after_loading = self._finish_load
        self.loaded = set()
        for child, rows in (("qkv", sizes[:3]), ("fp_gate", gate_sizes)):
            owner = getattr(layer, child)
            for name, param in owner.named_parameters(recurse=False):
                self._bind(owner, param, f"{child}.{name}", rows)
        # Publish only names actually constructed on this pipeline stage.
        for i, name in enumerate(_BRANCHES):
            child = "qkv" if i < 3 else "fp_gate"
            for suffix in (("weight", "weight_scale") if i < 3 else ("weight",)):
                layer.quant_config._split_projections[f"{parent}.{name}.{suffix}"] = (
                    f"{prefix}.{child}.{suffix}", i % 3,
                )

    def _bind(self, owner, param, name, rows):
        # Keep bound loaders on the child, outside Core's saved meta tensors.
        # A closure over a bound loader would retain the layer after teardown.
        original = "_kda_load_" + name.rsplit(".", 1)[1]
        setattr(owner, original, param.weight_loader)

        def load(child, param, loaded_weight, loaded_shard_id=None):
            # WeightsMapper attaches shard_id to the tensor. Some loaders
            # forward it explicitly, others call weight_loader with two args.
            value = loaded_weight
            shard = getattr(value, "shard_id", loaded_shard_id)
            if (type(shard) is not int or shard not in range(3)
                    or (loaded_shard_id is not None and loaded_shard_id != shard)
                    or value.dtype != param.dtype
                    or value.shape != (rows[shard], *param.shape[1:])):
                raise ValueError(f"Invalid mixed projection shard for {name}: {shard}, {value.dtype}")
            record = not (value.is_meta or param.is_meta)
            if record and (name, shard) in self.loaded:
                raise ValueError(f"Duplicate mixed projection shard for {name}: {shard}")
            result = getattr(child, original)(param, value, shard)
            if record:
                self.loaded.add((name, shard))
            return result

        param.weight_loader = MethodType(load, owner)

    def validate_weight_update(self, layer, *, operation):
        # A failed transfer may have stopped before post-processing.
        self._dummy = False
        self.loaded.clear()

    def _finish_load(self):
        # Core's strict shard tracking is opt-in on quantized checkpoints.
        loaded, self.loaded = self.loaded, set()
        dummy, self._dummy = self._dummy, False
        if not loaded and (dummy or is_weights_pre_processed()):
            return
        required = {(key, i) for key in ("qkv.weight", "qkv.weight_scale", "fp_gate.weight")
                    for i in range(3)}
        if loaded != required:
            raise ValueError(f"Incomplete mixed projection {self._prefix}: {sorted(required - loaded)}")

    def apply(self, layer, x, bias=None):
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], layer.output_size_per_partition))
        return torch.cat((layer.qkv(x), layer.fp_gate(x)), dim=-1)
