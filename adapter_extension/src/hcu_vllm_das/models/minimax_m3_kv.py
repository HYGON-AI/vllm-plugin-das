# SPDX-License-Identifier: Apache-2.0
"""Calibrated KV for the cache-owning M3 layer in Core 0.36."""
from functools import wraps

from ..environment import optional_custom_ops_allowed


def _store(layer, qkv, slots):
    """Scatter normalized K and index-K into independently mapped caches."""
    from vllm.models.minimax_m3.amd.ops.sparse_pa import minimax_m3_insert_index_cache
    from vllm.v1.attention.ops.triton_reshape_and_cache_flash import triton_reshape_and_cache_flash

    end = layer.q_size + 2 * layer.kv_size
    k, v = qkv[:, layer.q_size:end].split(layer.kv_size, dim=-1)
    shape = (qkv.shape[0], layer.num_kv_heads, layer.head_dim)
    keys, values = layer.kv_cache.transpose(1, 2).split(layer.head_dim, dim=-1)
    triton_reshape_and_cache_flash(
        k.view(shape), v.view(shape), keys, values, slots[layer.layer_name],
        layer.kv_cache_dtype, layer._k_scale, layer._v_scale,
    )
    if not layer.skip_index_topk:
        side = layer.indexer.index_cache
        minimax_m3_insert_index_cache(
            qkv[:, end + layer.index_q_size:], side.kv_cache, slots[side.prefix],
        )


def _bind(stock):
    if not optional_custom_ops_allowed():
        return
    from vllm.platforms import current_platform

    owner = stock.MiniMaxM3DecoderLayer
    native = owner.__init__
    if current_platform.device_name != "hcu" or getattr(native, "_hcu_calibrated_kv", False):
        return

    import torch
    from hcu_adapter.infra.native_namespace import bind_native

    from ..quantization.calibrated_sparse_kv import attach_scales
    from ..quantization.module_ignore import for_ignored_module

    # Core infers the entire tower's compute dtype from its first projection.
    # The checkpoint can exclude the tower by module name instead of leaf.
    tower = stock.MiniMaxVLVisionModel
    build_tower = tower.__init__

    @wraps(build_tower)
    def init_tower(self, *args, **kwargs):
        if optional_custom_ops_allowed() and "quant_config" in kwargs:
            kwargs["quant_config"] = for_ignored_module(
                kwargs["quant_config"], kwargs.get("prefix"),
            )
        build_tower(self, *args, **kwargs)

    sparse = stock.MiniMaxM3SparseAttention

    class CalibratedSparseAttention(sparse):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            attach_scales(self, kwargs["quant_config"].kv_cache_scheme)
            if self.impl.use_fp8_kv and self.impl.kv_cache_fp8_dtype != torch.float8_e4m3fn:
                raise ValueError("calibrated sparse KV requires E4M3FN storage")

        def forward(self, positions, hidden_states):
            if not self.impl.use_fp8_kv or self.use_aiter_sparse_pa:
                return super().forward(positions, hidden_states)
            # Core's fused non-AITER FP8 insert assumes unit scales. Retain
            # its projection and normalization but defer writes to the same
            # two Core operators used by the context-parallel path.
            qkv, _ = self.qkv_proj(hidden_states)
            n = qkv.shape[0]
            slots = stock.get_forward_context().slot_mapping
            if not isinstance(slots, dict) or self.layer_name not in slots:
                return qkv.new_zeros((n, self.hidden_size))
            q = qkv.new_empty((n, self.q_size))
            index_q = None
            extra = {}
            if not self.skip_index_topk:
                side = self.indexer.index_cache
                index_q = qkv.new_empty((n, self.index_q_size), dtype=side.dtype)
                extra = dict(index_q_norm_weight=self.index_q_norm.weight,
                             index_k_norm_weight=self.index_k_norm.weight, index_q_out=index_q)
            stock.ops.fused_minimax_m3_qknorm_rope_kv_insert(
                qkv, self.q_norm.weight, self.k_norm.weight, self.rotary_emb.cos_sin_cache,
                positions, self.num_heads, self.num_kv_heads, self.rotary_emb.rotary_dim,
                self.q_norm.variance_epsilon, num_index_heads=self.num_idx_heads, q_out=q,
                skip_index_branch=self.skip_index_topk, **extra)
            _store(self, qkv, slots)
            output = self._run_attention(q, index_q, torch.empty_like(q))
            return self.o_proj(output)[0]

    @wraps(native)
    def init(self, config, prefix, cache_config=None, quant_config=None, force_sparse_attn=False,
             *args, **kwargs):
        # The MTP decoder has a separate loader and no main-model calibration.
        scheme = getattr(quant_config, "kv_cache_scheme", None)
        use = (not force_sparse_attn and isinstance(scheme, dict)
               and scheme.get("require_checkpoint_scales") is True and optional_custom_ops_allowed())
        build = native
        if use:
            if stock.MiniMaxM3SparseAttention is not sparse or sparse.__module__ != stock.__name__:
                raise RuntimeError("another sparse cache owner controls MiniMax KV insertion")
            # Resolve sibling factories at construction, after Plugin discovery.
            build = bind_native(native, {"MiniMaxM3SparseAttention": CalibratedSparseAttention})
        build(self, config, prefix, cache_config, quant_config, force_sparse_attn, *args, **kwargs)

    init._hcu_calibrated_kv = True
    tower.__init__ = init_tower
    owner.__init__ = init


def install():
    if optional_custom_ops_allowed():
        from hcu_adapter.infra import post_import

        post_import.on_module_loaded("vllm.models.minimax_m3.amd.model", _bind)
