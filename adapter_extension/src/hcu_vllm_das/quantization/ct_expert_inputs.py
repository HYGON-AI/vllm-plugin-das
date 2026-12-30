# SPDX-License-Identifier: Apache-2.0
"""Check complete expert checkpoint inputs before converting a TP shard."""
from functools import partial, wraps
from types import MethodType

import torch

_GROUP_SIZE = 128


class CheckpointInputs:
    _shape_dtypes = (torch.int32,)
    _scale_dtypes = (torch.bfloat16,)
    _group_scales = False

    def create_weights(self, layer, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        for name, param in self._inputs(layer):
            param.weight_loader = self._track(param.weight_loader, name)

    @staticmethod
    def _inputs(layer):
        for stem in ("w13", "w2"):
            for kind in ("packed", "shape", "scale"):
                name = f"{stem}_weight_{kind}"
                yield name, getattr(layer, name)

    def _track(self, loader, name):
        # Core receives full checkpoint tensors, then slices each TP rank.
        # Gate and up share the destination shape buffer. Track both inputs.
        down = name.startswith("w2_")
        shards = ("w2",) if down else ("w1", "w3")
        full_i = self.moe.intermediate_size_per_partition * self.moe.tp_size
        hidden = self.moe.hidden_dim
        n, k = (hidden, full_i) if down else (full_i, hidden)
        kind = name.rsplit("_", 1)[1]
        shape, dtypes = {
            "packed": ((n, k // 8), (torch.int32,)),
            "shape": ((2,), (torch.int64,) if self._group_scales else self._shape_dtypes),
            "scale": ((n, 1), self._scale_dtypes),
        }[kind]

        # Core sanitizes bound methods in reload metadata. Do not retain the
        # original layer or its quantization method via a closure or __wrapped__.
        num_experts = self.moe.num_logical_experts
        group_scales = self._group_scales

        def checked(load, param, loaded_weight, weight_name, shard_id, expert_id, return_success=False):
            if (shard_id not in shards or not 0 <= expert_id < num_experts
                    or loaded_weight.shape != shape or loaded_weight.dtype not in dtypes):
                raise ValueError(f"Invalid CT packed expert {expert_id} {shard_id} for {name}")
            if getattr(param, "_ct_processed", False):
                raise ValueError(f"CT INT4 already processed; refusing late shard for {name}")
            if kind == "shape":
                expected = loaded_weight.new_tensor((n, k))
                torch._assert_async(torch.all(loaded_weight == expected), "Invalid CT expert dimensions")
            if kind == "scale" and group_scales:
                loaded_weight = loaded_weight.expand(n, k // _GROUP_SIZE)
            ok = load(param, loaded_weight, weight_name, shard_id, expert_id, return_success=True)
            # Core reuses the loader across reloads, including a counting pass
            # on meta. Only credit writes to this round's materialized tensor.
            if ok and not param.is_meta:
                param.__dict__.setdefault("_ct_loaded_shards", set()).add((expert_id, shard_id))
            return ok if return_success else None

        if not isinstance(loader, MethodType):
            return wraps(loader)(partial(checked, loader))
        unbound = loader.__func__

        @wraps(unbound)
        def load(layer, *args, **kwargs):
            return checked(unbound.__get__(layer), *args, **kwargs)

        return MethodType(load, loader.__self__)

    def process_weights_after_loading(self, layer):
        # Each of the three input kinds needs w1 and w3 in w13, and w2
        # separately. Consume all receipts before packing, even on failure.
        inputs = tuple(self._inputs(layer))
        missing = 0
        for name, param in inputs:
            # Core returns success only for experts owned by this EP rank.
            expected = param.shape[0] * (2 if name.startswith("w13_") else 1)
            missing += expected - len(param.__dict__.pop("_ct_loaded_shards", ()))
        if missing:
            raise ValueError(f"CT INT4 incomplete expert checkpoint ({missing} missing)")
        result = super().process_weights_after_loading(layer)
        # AITER reuses the parameters with repacked weights and /16 scales;
        # Triton may replace them with views. Seal both sets after success,
        # not the loader: a fresh W4A16 meta restore must remain writable.
        for name, param in inputs:
            param._ct_processed = True
            getattr(layer, name)._ct_processed = True
        return result
