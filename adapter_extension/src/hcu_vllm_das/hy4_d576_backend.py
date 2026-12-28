# SPDX-License-Identifier: Apache-2.0
"""Compose D576 with the paired Adapter backend in owned HY4 constructors."""
from functools import cache

from . import hy4_d576 as policy
from . import hy4_cp_gather as gather


@cache
def wrap_backend(base):
    from hcu_adapter.infra.native_namespace import bind_native

    implementation = base.get_impl_cls()
    builder = base.get_builder_cls()
    # Only the prefill method calls sparse_fwd in Core 0.36. Keep the
    # native decode dispatcher and the paired Adapter's fallback intact.
    native = implementation._bf16_prefill_kernel

    class HY4D576Impl(implementation):
        _bf16_prefill_kernel = bind_native(native, {
            'flash_mla_sparse_fwd': policy.sparse_entry(native.__globals__['flash_mla_sparse_fwd'])})

        def _forward_fp8_kv_separate_prefill_decode(self, q, cache, indices, metadata):
            forward = super()._forward_fp8_kv_separate_prefill_decode
            extra = metadata.fp8_extra_metadata
            if (not gather.enabled() or self.kv_cache_dtype != 'fp8_ds_mla'
                    or q.shape[0] == extra.num_decode_tokens
                    or getattr(extra, 'hcu_workspace_dedup', False)):
                return forward(q, cache, indices, metadata)
            return gather.bind_prefill(forward.__func__)(self, q, cache, indices, metadata)

        def forward_mqa(self, q, kv_c_and_k_pe_cache, attn_metadata, layer):
            token = policy.selected.set(
                policy.enabled() and self.dcp_world_size == 1
                and getattr(attn_metadata, 'hyv4_long_d576_prefill', False))
            try:
                return super().forward_mqa(q, kv_c_and_k_pe_cache, attn_metadata, layer)
            finally:
                policy.selected.reset(token)

    class HY4D576Builder(builder):
        supports_pcp_actual_tokens = True
        supports_pcp_num_computed_tokens = True

        def build(self, common_prefix_len, common_attn_metadata, fast_build=False,
                  pcp_actual_tokens_cpu=None, pcp_num_computed_tokens_cpu=None, **kwargs):
            metadata = super().build(common_prefix_len, common_attn_metadata, fast_build, **kwargs)
            cfg = self.vllm_config
            metadata.hyv4_long_d576_prefill = (
                policy.enabled() and cfg.model_config.enforce_eager
                and cfg.parallel_config.decode_context_parallel_size == 1
                and policy.long_context_prefill(
                    metadata, common_attn_metadata, pcp_actual_tokens_cpu,
                    prefix=pcp_num_computed_tokens_cpu))
            return metadata

    class HY4D576Backend(base):
        @staticmethod
        def get_impl_cls():
            return HY4D576Impl

        @staticmethod
        def get_builder_cls():
            return HY4D576Builder

    return HY4D576Backend


def make_attention(*args, **kwargs):
    import torch
    from vllm.models.hy_v4.nvidia.attention import MLAAttention
    from .environment import custom_ops_enabled

    if ((not policy.enabled() and not gather.enabled())
            or not custom_ops_enabled() or not kwargs.get('use_sparse')):
        return MLAAttention(*args, **kwargs)
    from vllm.platforms import current_platform
    if not current_platform.is_rocm() or current_platform.device_name != 'hcu':
        return MLAAttention(*args, **kwargs)
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if getattr(props, 'gcnArchName', '').split(':')[0] != 'gfx938':
        return MLAAttention(*args, **kwargs)
    base = kwargs.get('attn_backend')
    if base is None:
        from vllm.v1.attention.selector import get_attn_backend
        cfg = kwargs.get('cache_config')
        base = get_attn_backend(
            kwargs['kv_lora_rank'] + kwargs['qk_rope_head_dim'], torch.get_default_dtype(),
            cfg.cache_dtype if cfg is not None else 'auto', use_mla=True, use_sparse=True,
            num_heads=kwargs['num_heads'])
    from hcu_adapter.kernels.vllm_sparse_flashmla_dtk import HcuSparseFlashMLABackend
    if issubclass(base, HcuSparseFlashMLABackend):
        kwargs['attn_backend'] = wrap_backend(base)
        import os
        if (os.getenv("HCU_VLLM_HY4_PACK_KV") == "1"
                and _is_pure_prefill_producer()):
            from .hy4_pack_kv import packed_attention
            MLAAttention = packed_attention(MLAAttention)
        if os.getenv("HCU_VLLM_HY4_DIRECT_QUERY") == "1":
            from .hy4_direct_query import direct_attention
            MLAAttention = direct_attention(MLAAttention)
    return MLAAttention(*args, **kwargs)


def _is_pure_prefill_producer():
    from vllm.config import get_current_vllm_config
    from .models.hy4_standard.pd_policy import classify_standard_hy4_role

    try:
        return classify_standard_hy4_role(get_current_vllm_config()) == 'producer'
    except (AttributeError, RuntimeError, ValueError):
        return False
