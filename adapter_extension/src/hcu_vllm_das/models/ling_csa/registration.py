# SPDX-License-Identifier: Apache-2.0
"""Supply missing Ling CSA hooks to Core 0.36's Bailing V3 model.

Keep Core's multimodal tower, KDA, MoE, checkpoint mapper and MLA wrapper.
Remove this module once Core includes vllm-project/vllm#77379 for HCU.
"""
from __future__ import annotations

import importlib.util
from contextvars import ContextVar
from copy import copy
from functools import wraps

from hcu_adapter.infra import hcu_env, post_import
from hcu_adapter.infra.native_namespace import bind_native

# vLLM #75175 defaults. Let Core resolve the mode and explicit opt-outs.
BAILING_ARCHES = frozenset({
    "BailingMoeV3ForCausalLM",
    "BailingMoeV3MTPModel",
    "BailingMoeV3VLForConditionalGeneration",
})

# One scratch buffer per model construction, never shared across engines.
_pool = ContextVar("ling_csa_pool", default=None)


def layer_types(num_hidden_layers, schedule):
    if len(schedule) != num_hidden_layers or any(
        type(kind) is not int or kind not in (0, 1) for kind in schedule
    ):
        raise ValueError("Bailing V3 requires one 0/1 entry per layer")
    return ["linear_attention" if kind else "full_attention" for kind in schedule]


def is_csa(text):
    return (
        getattr(text, "index_topk", None) is not None
        and getattr(text, "index_compress_ratio", 1) > 1
    )


def _bind_config(module):
    if not hcu_env.vllm_custom_ops_allowed():
        return
    cls = module.BailingMoeV3TextConfig
    original = cls.__init__
    build = module._build_layer_types

    def schedule(num_hidden_layers, layer_group_size):
        if isinstance(layer_group_size, list):
            return layer_types(num_hidden_layers, layer_group_size)
        return build(num_hidden_layers, layer_group_size)

    init = bind_native(original, {"_build_layer_types": schedule})

    @wraps(original)
    def configure(self, *args, **kwargs):
        if not hcu_env.vllm_custom_ops_allowed():
            return original(self, *args, **kwargs)
        init(self, *args, **kwargs)
        if is_csa(self):
            self.index_kpool = self.index_compress_ratio

    cls.__init__ = configure


def _allocate(vllm_config, text):
    import torch
    from vllm.platforms import current_platform
    from vllm.v1.attention.backends.mla.index_group import (
        SparseMLAIndexGroupBuilder, get_sparse_mla_index_group_max_rows,
    )

    # Top-k plus the unfinished group, aligned for the sparse MLA reader.
    width = (text.index_topk + text.index_compress_ratio - 1 + 127) // 128 * 128
    topk = torch.empty(
        vllm_config.scheduler_config.max_num_batched_tokens, width,
        dtype=torch.int32, device=current_platform.device_type,
    )
    builder = SparseMLAIndexGroupBuilder(
        topk, max_decode_rows=get_sparse_mla_index_group_max_rows(vllm_config)
    )
    return vllm_config, topk, builder


def _bind_model(module):
    if not hcu_env.vllm_custom_ops_allowed():
        return
    from vllm.compilation.breakable_cudagraph import eager_break_during_capture

    # Match upstream Bailing V3. KDA prefill reads dynamic chunk lengths on
    # the host. Break at the in-place op so replay updates core_attn_out
    # at the same address. Core keeps FULL decode inside the graph.
    kda = module.BailingMoeV3KimiDeltaAttention
    kda._forward = eager_break_during_capture(kda._forward)

    model = module.BailingMoeV3ForCausalLM
    init = model.__init__
    load = model.load_weights
    is_kda = module._is_kda_layer
    attention = module.BailingMoeV3MLAAttention
    dense_init = attention.__init__

    @wraps(init)
    def construct(self, *, vllm_config, prefix=""):
        text = vllm_config.model_config.hf_config
        active = hcu_env.vllm_custom_ops_allowed() and is_csa(text)
        state = _allocate(vllm_config, text) if active else None
        token = _pool.set(state)
        try:
            init(self, vllm_config=vllm_config, prefix=prefix)
        finally:
            _pool.reset(token)

    @wraps(is_kda)
    def kda_layer(layer_idx, layer_group_size, num_hidden_layers):
        if isinstance(layer_group_size, list) and hcu_env.vllm_custom_ops_allowed():
            return layer_types(num_hidden_layers, layer_group_size)[layer_idx] == "linear_attention"
        return is_kda(layer_idx, layer_group_size, num_hidden_layers)

    @wraps(dense_init)
    def build_attention(self, config, quant_config=None, layer_id=0,
                        prefix="attention", cache_config=None):
        state = _pool.get()
        if state is None or not is_csa(config):
            return dense_init(self, config, quant_config, layer_id, prefix, cache_config)
        from .csa import LingCSAIndexer

        vllm_config, topk, builder = state

        def modules(**kwargs):
            self.indexer = LingCSAIndexer(
                vllm_config, config, topk, f"{prefix}.indexer", quant_config
            )
            kwargs.update(indexer=self.indexer, is_sparse=True,
                          topk_indices_buffer=topk, index_group_builder=builder)
            return module.MLAModules(**kwargs)

        def rotary(text, head_size):
            params = module._build_rope_parameters(text)
            if params and "mrope_section" in params and params.get("rope_type", "default") == "default":
                text = copy(text)
                text.max_position_embeddings = 4 * text.max_position_embeddings + 1
            return module._build_mla_rotary_embedding(text, head_size)

        sparse_init = bind_native(dense_init, {
            "MLAModules": modules, "_build_mla_rotary_embedding": rotary,
        })
        sparse_init(self, config, quant_config, layer_id, prefix, cache_config)
        self.layer_name = self.mla_attn.mla_attn.layer_name

    @wraps(load)
    def load_weights(self, weights):
        if is_csa(self.config) and hcu_env.vllm_custom_ops_allowed():
            from .weights import merge_ling_mla_weights

            weights = merge_ling_mla_weights(weights)
        return load(self, weights)

    model.__init__ = construct
    model.load_weights = load_weights
    module._is_kda_layer = kda_layer
    attention.__init__ = build_attention


def _bind_bailing_rope(module):
    """Use Core's signed, alternating H/W rotation on strided MLA head views."""
    cls = module.BailingMRotaryEmbedding
    if "forward_hip" in vars(cls) or not hcu_env.vllm_custom_ops_allowed():
        return
    inherited = cls.forward_hip

    @wraps(inherited)
    def forward_hip(self, positions, query, key=None, offsets=None):
        if not hcu_env.vllm_custom_ops_allowed():
            return inherited(self, positions, query, key, offsets)
        # Core's Bailing path uses portable Triton for adjacent pairs and
        # forward_native for NeoX. The inherited Qwen kernel assumes 2-D Q/K
        # and a different spatial frequency layout.
        return self.forward_cuda(positions, query, key, offsets)

    cls.forward_hip = forward_hip


def install():
    if not hcu_env.vllm_custom_ops_allowed():
        return
    if importlib.util.find_spec("vllm.models.bailing_v3") is not None:
        return
    from ...graph_defaults import register_breakable_architectures

    post_import.on_module_loaded(
        "vllm.config.vllm", lambda core: register_breakable_architectures(core, BAILING_ARCHES)
    )
    post_import.on_module_loaded(
        "vllm.model_executor.layers.rotary_embedding.bailing_mrope", _bind_bailing_rope
    )
    post_import.on_module_loaded("vllm.transformers_utils.configs.bailing_moe_v3_vl", _bind_config)
    post_import.on_module_loaded("vllm.model_executor.models.bailing_moe_v3", _bind_model)
