# SPDX-License-Identifier: Apache-2.0
"""Route chunked channel-FP8 QKV through Core's separate Q/K/V loaders."""

from functools import wraps

from ..environment import optional_custom_ops_allowed


def _projections(owner, weights, chunks):
    import torch

    for name, tensor in weights:
        if not name.endswith((".qkv_proj.weight", ".qkv_proj.weight_scale")):
            yield name, tensor
            continue
        parent, _, field = name.rsplit(".", 2)
        try:
            attn = owner.get_submodule(parent)
        except AttributeError:  # Non-local PP stage or unused draft layer.
            yield name, tensor
            continue
        proj = attn.qkv_proj
        scale = getattr(proj, "weight_scale", None)
        if (scale is None or proj.weight.dtype != torch.float8_e4m3fn
                or scale.numel() != proj.weight.shape[0]):
            yield name, tensor
            continue

        # The checkpoint stores [Q0 K0 V0 Q1 K1 V1 ...]. Its chunk count
        # is independent of runtime TP and may differ from the SWA KV heads.
        q, kv = attn.total_num_heads, attn.total_num_kv_heads
        if chunks <= 0 or q % chunks or kv % chunks:
            raise ValueError(f"Invalid QKV chunk count {chunks} for {name}")
        widths = (q // chunks * attn.head_dim, kv // chunks * attn.head_dim,
                  kv // chunks * attn.v_head_dim)
        rows = sum(widths) * chunks
        if field == "weight_scale" and tensor.shape == (rows,):
            tensor = tensor.unsqueeze(-1)
        cols = 1 if field == "weight_scale" else proj.weight.shape[1]
        if tensor.shape != (rows, cols) or (
            field == "weight" and tensor.dtype != proj.weight.dtype
        ):
            raise ValueError(f"Invalid channel FP8 {name}: {tensor.shape}, {tensor.dtype}")
        for key, part in zip("qkv", tensor.view(chunks, -1, cols).split(widths, dim=1)):
            yield f"{parent}.{key}_proj.{field}", part.flatten(0, 1)


def _bind(owner):
    original = owner.load_weights
    if getattr(original, "_hcu_channel_qkv", False):
        return

    @wraps(original)
    def load_weights(self, weights):
        cfg = self.config
        if (getattr(cfg, "attention_projection_layout", None) == "fused_qkv"
                and optional_custom_ops_allowed()):
            weights = _projections(self, weights, cfg.num_key_value_heads)
        return original(self, weights)

    load_weights._hcu_channel_qkv = True
    owner.load_weights = load_weights


def install():
    if optional_custom_ops_allowed():
        from hcu_adapter.infra import post_import

        post_import.on_module_loaded(
            "vllm.model_executor.models.mimo_v2", lambda mod: _bind(mod.MiMoV2Model)
        )
        post_import.on_module_loaded(
            "vllm.model_executor.models.mimo_v2_mtp", lambda mod: _bind(mod.MiMoV2MTP)
        )
