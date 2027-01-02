# SPDX-License-Identifier: Apache-2.0
"""Shared Core loaders for packed high-nibble-first SlimQuant experts."""

from weakref import ref

import torch
from torch.nn import Parameter
from vllm.model_executor.utils import set_weight_attrs

from ..moe.w4a8_auto import WeightBundle


class PackedExpertWeights:
    def __init__(self, layer, experts, hidden, intermediate, loader, extra_attrs, *,
                 tp_size, logical=None):
        logical = intermediate if logical is None else logical
        dims = (experts, hidden, intermediate, tp_size, logical)
        if any(type(value) is not int or value <= 0 for value in dims):
            raise ValueError("Packed expert dimensions must be positive integers")
        if hidden % 2 or intermediate % 2 or logical % 2 or logical > intermediate or not callable(loader):
            raise ValueError("Packed experts require even widths and the Core expert loader")
        self.tp_size = tp_size
        self.layer = layer
        self.loader = loader
        owner_ref = ref(self)
        self.state = "loading"
        self.shape = experts, hidden, intermediate
        self.loaded = set()
        self.bundle = None
        self.views = None
        shapes = {
            "w13_weight": ((experts, 2 * intermediate, hidden // 2), torch.int8),
            "w2_weight": ((experts, hidden, intermediate // 2), torch.int8),
            "w13_weight_scale": ((experts, 2 * intermediate, 1), torch.float32),
            "w2_weight_scale": ((experts, hidden, 1), torch.float32),
        }
        for name, (shape, dtype) in shapes.items():
            parameter = Parameter(torch.empty(shape, dtype=dtype), requires_grad=False)
            if logical < intermediate:
                # Core narrows each destination to the logical checkpoint slice.
                # Initialize only the unused gate/up rows and packed down columns.
                if name.startswith("w13_"):
                    for half in parameter.chunk(2, dim=1):
                        half[:, logical:].zero_()
                elif name == "w2_weight":
                    parameter[:, :, logical // 2:].zero_()
            layer.register_parameter(name, parameter)

            def load(param, loaded_weight, weight_name, shard_id, expert_id,
                     return_success=False, *, parameter_name=name, expected_parameter=ref(parameter)):
                owner = owner_ref()
                if owner is None or owner.state != "loading":
                    raise RuntimeError("SlimQuant expert reload after packing requires a new worker")
                layer = owner.layer
                if param is not expected_parameter() or getattr(layer, parameter_name) is not param:
                    raise ValueError("SlimQuant loader received a foreign parameter")
                if shard_id not in ("w1", "w2", "w3"):
                    raise ValueError("SlimQuant loader received an unknown expert projection")
                stem = "w2" if shard_id == "w2" else "w13"
                scale = parameter_name.endswith("_scale")
                if parameter_name != stem + ("_weight_scale" if scale else "_weight"):
                    raise ValueError("SlimQuant expert projection does not match its destination")
                if type(expert_id) is not int or not 0 <= expert_id < layer.global_num_experts:
                    raise ValueError("SlimQuant loader received an invalid global expert ID")
                # Core slices full checkpoint rows (w1/w3) or packed columns
                # (w2) for TP. The w2 output scale is replicated.
                full_intermediate = logical * tp_size
                channels = hidden if shard_id == "w2" else full_intermediate
                width = full_intermediate // 2 if shard_id == "w2" else hidden // 2
                expected_shape = (channels, 1 if scale else width)
                if loaded_weight.dtype != param.dtype or tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(f"SlimQuant {parameter_name} requires {expected_shape} {param.dtype}")
                local = layer._map_global_expert_id_to_local_expert_id(expert_id)
                if local != -1 and not 0 <= local < experts:
                    raise ValueError("SlimQuant global-to-local expert mapping exceeds loaded storage")
                if (parameter_name, local, shard_id) in owner.loaded:
                    raise ValueError(f"Duplicate SlimQuant expert shard {parameter_name}/{expert_id}/{shard_id}")
                success = owner.loader(param, loaded_weight, weight_name, shard_id, expert_id, True)
                if success is not (local != -1):
                    raise RuntimeError("SlimQuant Core loader disagrees with expert ownership")
                if success:
                    owner.loaded.add((parameter_name, local, shard_id))
                return success if return_success else None

            attrs = {key: value for key, value in extra_attrs.items()
                     if key not in ("weight_loader", "is_transposed", "quant_method")}
            attrs.update(weight_loader=load, is_transposed=False, quant_method="channel")
            set_weight_attrs(parameter, attrs)

    def begin_packing(self, *, multiplier=1):
        if self.state != "loading":
            raise RuntimeError("Packed SlimQuant preparation is a single checked transition")
        experts, _, _ = self.shape
        expected = {
            (name, expert, shard)
            for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
            for expert in range(experts)
            for shard in (("w2",) if name.startswith("w2_") else ("w1", "w3"))
        }
        if self.loaded != expected:
            raise ValueError(f"SlimQuant checkpoint is missing {len(expected - self.loaded)} local expert shards")
        scales = (self.layer.w13_weight_scale, self.layer.w2_weight_scale)
        limit = torch.finfo(torch.float32).max / multiplier
        if any(not bool(((value >= 0) & (value <= limit)).all()) for value in scales):
            raise ValueError("SlimQuant channel scales must remain finite and nonnegative")
        self.state = "packing"
        return scales

    def prepare_boltops(self):
        # BoltOps interprets signed nibbles in [-8, 7]. The normalized
        # checkpoint scales describe high bits, so compensate exactly once.
        scales = self.begin_packing(multiplier=16)
        try:
            for scale in scales:
                scale.mul_(16.0)
            self.bundle = WeightBundle(self.layer.w13_weight, self.layer.w2_weight, *scales)
            self.state = "ready"
        except BaseException:
            self.state = "failed"
            raise
