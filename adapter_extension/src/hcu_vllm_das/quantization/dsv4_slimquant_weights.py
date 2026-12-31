"""Load signed packed V4 experts and prepare scales for the selected kernel."""

import torch
from vllm.model_executor.utils import replace_parameter

from ..moe.w4a8_auto import WeightBundle
from .slimquant_packed import PackedExpertWeights


class SlimQuantWeights(PackedExpertWeights):
    def __init__(self, layer, experts, hidden, intermediate, loader, extra_attrs, *, tp_size=1):
        if any(type(value) is not int or value <= 0 for value in (experts, hidden, intermediate)):
            raise ValueError("V4 packed expert dimensions must be positive integers")
        if tp_size not in (1, 16):
            raise ValueError("V4 SlimQuant requires whole experts or TP16")
        if hidden % 512 or intermediate % (64 if tp_size == 16 else 256) or not callable(loader):
            raise ValueError("V4 HIPC requires aligned dimensions and the Core expert loader")
        super().__init__(layer, experts, hidden, intermediate, loader, extra_attrs, tp_size=tp_size)

    def pack(self, ops):
        if self.tp_size == 16:
            self.prepare_boltops()
            return
        scales = self.begin_packing()
        experts, _, _ = self.shape
        try:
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
