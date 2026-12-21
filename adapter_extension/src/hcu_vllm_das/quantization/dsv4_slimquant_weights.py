"""Load signed packed V4 experts and prepare scales for the selected kernel."""

from dataclasses import dataclass
from weakref import ref

import torch
from torch.nn import Parameter
from vllm.model_executor.utils import replace_parameter, set_weight_attrs


@dataclass(frozen=True)
class WeightBundle:
    w1: torch.Tensor
    w2: torch.Tensor
    s1: torch.Tensor
    s2: torch.Tensor

    def validate(self, w1, w2, s1, s2):
        for expected, actual in zip((self.w1, self.w2, self.s1, self.s2), (w1, w2, s1, s2)):
            if actual is not expected:
                raise RuntimeError("V4 packed parameters changed after kernel construction")


class SlimQuantWeights:
    def __init__(self, layer, experts, hidden, intermediate, loader, extra_attrs, *, tp_size=1):
        if any(type(value) is not int or value <= 0 for value in (experts, hidden, intermediate)):
            raise ValueError("V4 packed expert dimensions must be positive integers")
        self.tp_size = tp_size
        if tp_size not in (1, 16):
            raise ValueError("V4 SlimQuant requires whole experts or TP16")
        if hidden % 512 or intermediate % (64 if tp_size == 16 else 256) or not callable(loader):
            raise ValueError("V4 HIPC requires aligned dimensions and the Core expert loader")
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
            layer.register_parameter(name, parameter)

            def load(param, loaded_weight, weight_name, shard_id, expert_id,
                     return_success=False, *, parameter_name=name, expected_parameter=ref(parameter)):
                owner = owner_ref()
                if owner is None or owner.state != "loading":
                    raise RuntimeError("V4 expert reload after packing requires a new worker")
                layer = owner.layer
                if param is not expected_parameter() or getattr(layer, parameter_name) is not param:
                    raise ValueError("V4 loader received a foreign parameter")
                if shard_id not in ("w1", "w2", "w3"):
                    raise ValueError("V4 loader received an unknown expert projection")
                stem = "w2" if shard_id == "w2" else "w13"
                scale = parameter_name.endswith("_scale")
                if parameter_name != stem + ("_weight_scale" if scale else "_weight"):
                    raise ValueError("V4 expert projection does not match its destination")
                if type(expert_id) is not int or not 0 <= expert_id < layer.global_num_experts:
                    raise ValueError("V4 loader received an invalid global expert ID")
                # Core slices full checkpoint rows (w1/w3) or packed columns
                # (w2) for TP. The w2 output scale is replicated.
                full_intermediate = intermediate * tp_size
                channels = hidden if shard_id == "w2" else full_intermediate
                width = full_intermediate // 2 if shard_id == "w2" else hidden // 2
                expected_shape = (channels, 1 if scale else width)
                if loaded_weight.dtype != param.dtype or tuple(loaded_weight.shape) != expected_shape:
                    raise ValueError(f"V4 {parameter_name} requires {expected_shape} {param.dtype}")
                local = layer._map_global_expert_id_to_local_expert_id(expert_id)
                if local != -1 and not 0 <= local < experts:
                    raise ValueError("V4 global-to-local expert mapping exceeds loaded storage")
                success = owner.loader(param, loaded_weight, weight_name, shard_id, expert_id, True)
                if success is not (local != -1):
                    raise RuntimeError("V4 Core loader disagrees with expert ownership")
                if success:
                    owner.loaded.add((parameter_name, local, shard_id))
                return success if return_success else None

            attrs = {key: value for key, value in extra_attrs.items()
                     if key not in ("weight_loader", "is_transposed", "quant_method")}
            attrs.update(weight_loader=load, is_transposed=False, quant_method="channel")
            set_weight_attrs(parameter, attrs)

    def begin_packing(self):
        if self.state != "loading":
            raise RuntimeError("V4 HIPC packing is a single checked transition")
        experts, _, _ = self.shape
        expected = {
            (name, expert, shard)
            for name in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
            for expert in range(experts)
            for shard in (("w2",) if name.startswith("w2_") else ("w1", "w3"))
        }
        if self.loaded != expected:
            raise ValueError(f"V4 checkpoint is missing {len(expected - self.loaded)} local expert shards")
        scales = (self.layer.w13_weight_scale, self.layer.w2_weight_scale)
        if any(not bool(torch.isfinite(value).all() & (value >= 0).all()) for value in scales):
            raise ValueError("V4 channel scales must be finite and nonnegative")
        self.state = "packing"
        return scales

    def pack(self, ops):
        scales = self.begin_packing()
        experts, _, _ = self.shape
        try:
            if self.tp_size == 16:
                # BoltOps uses the original packed bytes but needs full scales.
                # Convert once in place so parameter identity and storage are stable.
                for scale in scales:
                    scale.mul_(16.0)
                self.bundle = WeightBundle(self.layer.w13_weight, self.layer.w2_weight, *scales)
                self.state = "ready"
                return
            packed_values, views = [], []
            for name in ("w13_weight", "w2_weight"):
                raw = getattr(self.layer, name)
                packed = ops.pack(raw)
                if packed.dtype != torch.int8 or packed.shape != raw.shape or packed.data_ptr() != raw.data_ptr():
                    raise RuntimeError("V4 HIPC packer must preserve packed INT8 storage")
                replace_parameter(self.layer, name, packed)
                packed = getattr(self.layer, name)
                view = ops.view_n32(packed)
                expected_shape = (experts, packed.shape[2] // 32, packed.shape[1] // 32, 4, 32, 8)
                if (view.dtype != torch.int8 or tuple(view.shape) != expected_shape
                        or view.data_ptr() != packed.data_ptr()
                        or view.untyped_storage().data_ptr() != packed.untyped_storage().data_ptr()):
                    raise RuntimeError("V4 HIPC N32 view must alias its packed matrix")
                packed_values.append(packed)
                views.append(view)
            self.bundle = WeightBundle(*packed_values, *scales)
            self.views = tuple(views)
            self.state = "ready"
        except BaseException:
            self.state = "failed"
            raise
