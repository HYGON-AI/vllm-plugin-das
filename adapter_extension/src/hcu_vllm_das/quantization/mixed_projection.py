# SPDX-License-Identifier: Apache-2.0
"""Keep adjacent projections fused when a CT checkpoint mixes INT8 and BF16."""
from functools import wraps

import torch
from torch import nn

from .ct_w4a8_schema import channel_int8_group


def projection_groups(linear, quant, prefix, sizes):
    """Resolve the original names using Core's rules, before creating weights."""
    if quant is None:
        return None
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )
    from vllm.model_executor.layers.quantization.utils.config_utils import find_matching_patterns

    if not isinstance(quant, CompressedTensorsConfig):
        return None
    parent, _, key = prefix.rpartition(".")
    if not parent:
        return None
    shards = quant.packed_modules_mapping.get(key)
    if not shards or len(shards) != len(sizes):
        return None
    # A direct rule for the packed module takes precedence over aliases.
    if (any(find_matching_patterns(prefix, quant.ignore))
            or any(find_matching_patterns(prefix, quant.target_scheme_map))):
        return None
    from ..slimquant import SlimQuantConfig

    if isinstance(quant, SlimQuantConfig):
        # The CT Linear fallback alone misses SlimQuant's per-shard scopes.
        rules = [quant.target_scheme_map["Linear"] if quant.is_quantized_linear(
            f"{parent}.{name}") else None for name in shards]
    else:
        # CT uses the module class name to resolve the Linear fallback.
        probe = object.__new__(linear)
        rules = [quant.get_scheme_dict(probe, f"{parent}.{name}") for name in shards]
    if all(rule == rules[0] for rule in rules):
        return None
    if not all(rule is None or channel_int8_group(rule) for rule in rules):
        raise ValueError(f"Unsupported mixed compressed-tensors projections in {prefix}")
    boundaries = [0] + [i for i in range(1, len(rules)) if rules[i] != rules[i - 1]]
    return [(start, shards[start:end]) for start, end in
            zip(boundaries, boundaries[1:] + [len(shards)])]


class MixedMergedProjection(nn.Module):
    """A logical bias-free projection backed by homogeneous Core TP modules."""

    def __init__(self, linear, groups, input_size, output_sizes,
                 replicated_shard_ids, tp_size, *, prefix, **kwargs):
        super().__init__()
        self.parts = nn.ModuleList()
        self.locations = {}
        parent = prefix.rpartition(".")[0]
        for part, (start, names) in enumerate(groups):
            for local, name in enumerate(names):
                self.locations[name] = (part, local)
            end = start + len(names)
            replicated = tuple(i - start for i in replicated_shard_ids if start <= i < end)
            self.parts.append(linear(
                input_size, output_sizes[start:end], replicated_shard_ids=replicated,
                tp_size=tp_size, prefix=f"{parent}.{names[0]}", **kwargs,
            ))
        self.output_size_per_partition = sum(m.output_size_per_partition for m in self.parts)

    def forward(self, x):
        return torch.cat([part(x)[0] for part in self.parts], dim=-1), None


def _bind_linear(module):
    linear = getattr(module, "_Glm5NextMergedColumnParallelLinear", None)
    if linear is None or getattr(linear, "_hcu_mixed_ct", False):
        return

    @wraps(linear, updated=())
    def build(input_size, output_sizes, replicated_shard_ids, tp_size, **kwargs):
        kwargs.update(replicated_shard_ids=replicated_shard_ids, tp_size=tp_size)
        groups = None
        if kwargs.get("bias") is False and kwargs.get("return_bias", True):
            groups = projection_groups(
                linear, kwargs.get("quant_config"), kwargs.get("prefix", ""), output_sizes)
        if groups is None:
            return linear(input_size, output_sizes, **kwargs)
        return MixedMergedProjection(linear, groups, input_size, output_sizes, **kwargs)

    build._hcu_mixed_ct = True
    module._Glm5NextMergedColumnParallelLinear = build


def _remap(weights, locations):
    for item in weights:
        path, _, field = item[0].rpartition(".")
        target = locations.get(path)
        if target is None:
            yield item
            continue
        module, local = target
        options = dict(item[2]) if len(item) > 2 else {}
        if "loaded_shard_id" in options or len(item) > 3:
            raise ValueError(f"Unexpected pre-sharded entry for {path}")
        # The native model loader forwards kwargs on non-stacked keys and
        # tracks the actual parameter names, including channel scales.
        yield f"{module}.{field}", item[1], dict(options, loaded_shard_id=local)


def _bind_loader(module):
    owner = module.Glm5NextModel
    original = owner.load_weights
    if getattr(original, "_hcu_mixed_ct", False):
        return

    @wraps(original)
    def load_weights(self, weights):
        locations = {}
        for name, layer in self.named_modules():
            if isinstance(layer, MixedMergedProjection):
                parent = name.rpartition(".")[0]
                for shard, (part, local) in layer.locations.items():
                    locations[f"{parent}.{shard}"] = (f"{name}.parts.{part}", local)
        return original(self, _remap(weights, locations) if locations else weights)

    load_weights._hcu_mixed_ct = True
    owner.load_weights = load_weights


def install():
    # Mixed dtypes require separate Core parameters even with stock kernels.
    from hcu_adapter.infra import post_import

    post_import.on_module_loaded("vllm.models.glm5next.common.kda", _bind_linear)
    post_import.on_module_loaded("vllm.models.glm5next.common.model", _bind_loader)
