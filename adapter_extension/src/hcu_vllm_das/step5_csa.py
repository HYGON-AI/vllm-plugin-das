# SPDX-License-Identifier: Apache-2.0
"""HCU extensions for the upstream Step-5 CSA model and mixed CT checkpoints.

Only the upstream Step-5 modules are watched. No global device identity,
model registry, draft-quantization helper or per-kernel code is changed.
"""
from __future__ import annotations

from functools import wraps
import re

from hcu_adapter.infra import hcu_env, post_import

# Upstream modules have vendor-specific import paths. Resolve lazily to
# avoid importing model implementations on unrelated services.
_MODEL = "vllm.models.step5.amd.model"
_DRAFT = "vllm.models.step5.amd.mtp"
_SPLIT = re.compile(
    r"(.+\.moe\.experts)\.(\d+)\.(gate|up|down)_proj\."
    r"(weight(?:_packed|_scale|_shape)?)"
)
_SHARDS = {"gate": ("w13", "w1"), "up": ("w13", "w3"), "down": ("w2", "w2")}
_DRAFT_BLOCK = re.compile(r"^(model\.layers\.\d+\.)(?:transformer\.)?(mlp|self_attn)\.")


def _load_split(module, upstream, model, weights):
    """Stream split tensors into the same RoutedExperts loader as Core."""
    seen = set()

    def ordinary():
        for name, tensor in weights:
            match = _SPLIT.fullmatch(name)
            if not match:
                yield name, tensor
                continue
            base, expert, projection, suffix = match.groups()
            target, shard = _SHARDS[projection]
            dest = f"{base}.routed_experts.{target}_{suffix}"
            if module.is_pp_missing_parameter(dest, model):
                continue
            param = model.get_parameter(dest)
            param.weight_loader(
                param, tensor, dest, shard_id=shard, expert_id=int(expert),
            )
            seen.add(dest)

    return upstream(model, ordinary()) | seen


def _validate(module, layer, config, arch):
    """Retain 0.36 CSA constraints on HCU devices with tested Triton kernels."""
    cache = config.cache_config.cache_dtype
    dtype = module.kv_cache_dtype_str_to_dtype(cache, config.model_config)
    if dtype != module.torch.bfloat16 and not (
        arch == "gfx938" and cache in ("fp8", "fp8_e4m3")
    ):
        raise NotImplementedError(f"Step-5 CSA cache {cache} unsupported on {arch}")
    if not layer.use_rope or layer.head_dim != 192:
        raise ValueError("Step-5 CSA requires RoPE and head_dim 192")
    if config.parallel_config.use_ubatching:
        raise ValueError("Step-5 CSA does not support microbatching")
    module.verify_kv_transfer_compatibility(config)
    if module.rocm_aiter_ops.is_shuffle_kv_cache_enabled() and module.on_gfx1250():
        raise NotImplementedError("Step-5 CSA requires unshuffled KV")
    sparse = module.get_step5_sparse_config(config.model_config.hf_config)
    if sparse is None:
        raise ValueError("Step-5 CSA requires sparse_config")
    module.validate_parallel_geometry(
        total_num_heads=layer.total_num_heads,
        total_num_kv_heads=layer.total_num_kv_heads,
        indexer_num_heads=sparse.sparse_indexer_num_heads,
        index_tp_size=sparse.index_tp_size,
        tp_size=module.get_tensor_model_parallel_world_size(),
    )


def _bind_model(module):
    original = module.Step5Attention._validate_sparse
    upstream = module.load_step5_weights
    if getattr(upstream, "_hcu_split_experts", False) is True:
        return

    @wraps(original)
    def validate(self, vllm_config):
        arch = hcu_env.arch_name()
        if arch not in ("gfx936", "gfx938") or module.get_cdna_version() >= 3:
            return original(self, vllm_config)
        return _validate(module, self, vllm_config, arch)

    @wraps(upstream)
    def load_split(model, weights):
        return _load_split(module, upstream, model, weights)

    load_split._hcu_split_experts = True
    module.Step5Attention._validate_sparse = validate
    module.load_step5_weights = load_split


def _map_draft(config):
    """Add the Core MTP decoder prefix to explicit layer names only."""
    def mapped(name):
        return _DRAFT_BLOCK.sub(r"\1mtp_block.\2.", name)

    for name, scheme in tuple(config.target_scheme_map.items()):
        config.target_scheme_map.setdefault(mapped(name), scheme)
    for name in tuple(config.ignore):
        alias = mapped(name)
        if alias not in config.ignore:
            config.ignore.append(alias)


def _bind_draft(module):
    draft = module.get_draft_quant_config
    if getattr(draft, "_hcu_mtp_targets", False) is True:
        return

    @wraps(draft)
    def mapped_draft(vllm_config):
        from .quantization.channel_w4a8 import ChannelW4A8Config

        config = draft(vllm_config)
        if isinstance(config, ChannelW4A8Config):
            _map_draft(config)
        return config

    mapped_draft._hcu_mtp_targets = True
    module.get_draft_quant_config = mapped_draft


def install():
    if hcu_env.vllm_custom_ops_allowed():
        post_import.on_module_loaded(_MODEL, _bind_model)
        post_import.on_module_loaded(_DRAFT, _bind_draft)
