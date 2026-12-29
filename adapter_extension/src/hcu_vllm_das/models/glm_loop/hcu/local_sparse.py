# SPDX-License-Identifier: Apache-2.0
"""Nonpersistent HCU D576 attention for missing AITER metadata or E5M2 KV."""
import torch

from vllm.model_executor.layers.attention.sparse_mla_attention import (
    SparseMLACommonMetadataBuilder,
)
from vllm.platforms import current_platform
from vllm.v1.attention.backend import AttentionCGSupport
from vllm.v1.attention.backends.mla.rocm_aiter_mla_sparse import (
    ROCMAiterMLASparseBackend, ROCMAiterMLASparseMetadata,
)
from vllm.v1.attention.backends.mla.sparse_utils import (
    SparseMLAPrefillRoute, flat_kv_row_view, triton_convert_req_index_to_global_index,
)
from hcu_vllm_das.environment import optional_custom_ops_allowed


class LocalMetadata(SparseMLACommonMetadataBuilder):
    _cudagraph_support = AttentionCGSupport.UNIFORM_BATCH
    metadata_cls = ROCMAiterMLASparseMetadata

    def _prefill_route(self, *args, **kwargs):
        # The local reader consumes logical top-k, including short warmup prompts.
        # A dense route would re-enter AITER without its private sequence offsets.
        return SparseMLAPrefillRoute.SPARSE_MQA

    def __init__(self, kv_cache_spec, layer_names, vllm_config, device):
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)
        self._init_reorder_batch_threshold(
            1, supports_spec_as_decode=True, supports_dcp_with_varlen=True,
        )


class LocalSparseBackend(ROCMAiterMLASparseBackend):
    supported_kv_cache_dtypes = ["auto", "bfloat16", "fp8", "fp8_e4m3", "fp8_e5m2"]

    @staticmethod
    def get_builder_cls():
        return LocalMetadata


def local_sparse_provider(config, *, core_pcp=False):
    e5m2 = config.cache_config.cache_dtype == "fp8_e5m2"
    if not optional_custom_ops_allowed():
        if e5m2:
            raise ValueError("GLM Loop fp8_e5m2 requires local sparse attention")
        return None
    import aiter
    if not e5m2 and callable(getattr(aiter, "get_mla_metadata_info_v1", None)):
        return None
    parallel = config.parallel_config
    if parallel.decode_context_parallel_size != 1:
        raise ValueError("Local GLM sparse attention requires DCP1")
    if parallel.prefill_context_parallel_size != 1 and not core_pcp:
        raise ValueError("Local GLM Loop sparse attention requires PCP1")
    if config.cache_config.cache_dtype not in LocalSparseBackend.supported_kv_cache_dtypes:
        raise ValueError("Local GLM Loop sparse attention requires BF16 or per-tensor FP8 KV")
    from flash_mla.flash_mla_interface import flash_mla_sparse_fwd
    return flash_mla_sparse_fwd


def local_attention(provider, query, cache, logical, metadata, layer, kv_layer):
    """Use upstream page mapping and bound FP8 conversion to selected rows."""
    q = torch.cat(query, dim=-1) if isinstance(query, tuple) else query
    if q.dtype != torch.bfloat16:
        if q.dtype != current_platform.fp8_dtype():
            raise ValueError("Expected BF16 or FP8 queries")
        q = (q.float() * layer._q_scale).bfloat16()
    # Each bank owns its storage format and scale, independently of fused_q.
    if kv_layer.kv_cache_dtype.startswith("fp8"):
        dtype = (torch.float8_e5m2 if kv_layer.kv_cache_dtype == "fp8_e5m2"
                 else current_platform.fp8_dtype())
        if cache.dtype == torch.uint8:
            cache = cache.view(dtype)
        if cache.dtype != dtype:
            raise ValueError(f"Expected {dtype} cache, got {cache.dtype}")
    elif cache.dtype != torch.bfloat16:
        raise ValueError("Expected BF16 cache")
    rows, stride = flat_kv_row_view(cache, metadata.block_size)
    count, width = logical.shape
    if rows.shape[-1] != 576 or q.shape[-1] != 576:
        raise ValueError("Local GLM sparse MLA requires D576")
    indices = triton_convert_req_index_to_global_index(
        metadata.req_id_per_token[:count], metadata.block_table, logical,
        BLOCK_SIZE=metadata.block_size, BLOCK_STRIDE_ROWS=stride, NUM_TOPK_TOKENS=width,
    )
    output = q.new_empty((count, q.shape[1], 512))
    lse = torch.empty((count, q.shape[1]), dtype=torch.float32, device=q.device)
    # A sparse launch reads at most 16K positions per chunk. Avoid
    # dequantizing a full cache or allocating a full-batch token x top-k bank.
    chunk = max(1, 16384 // width) if rows.dtype != torch.bfloat16 else max(count, 1)
    for start in range(0, count, chunk):
        part = slice(start, start + chunk)
        ids = indices[part]
        valid = ids >= 0
        if rows.dtype == torch.bfloat16:
            values = rows
        else:
            raw = rows.view(torch.uint8).index_select(0, ids.clamp_min(0).flatten())
            values = (raw.view(rows.dtype).float() * kv_layer._k_scale).bfloat16()
            local = torch.arange(ids.numel(), device=q.device, dtype=ids.dtype)
            ids = torch.where(valid, local.view_as(ids), -1)
        out, _, logsum = provider(
            q[part].contiguous(), values.unsqueeze(1), ids.unsqueeze(1).contiguous(),
            layer.impl.scale, 512,
        )
        empty = ~valid.any(dim=1)
        output[part] = out.masked_fill(empty[:, None, None], 0)
        lse[part] = logsum.masked_fill(empty[:, None], -torch.inf)
    return output, lse


def _local_mqa(layer, query, cache, metadata):
    count = metadata.num_actual_tokens
    if layer.kv_cache_dtype == "fp8_e5m2":
        # Core can hand us a view in the platform default FP8 dtype.
        cache = cache.view(torch.float8_e5m2)
    out, _ = local_attention(
        layer._hcu_local_sparse, query, cache, layer.topk_indices_buffer[:count],
        metadata, layer, layer,
    )
    return out


def bind_sparse_reader(model, config):
    """Keep Core's projections, indexer and cache writes on each local layer."""
    from types import MethodType
    from vllm.models.deepseek_v32.amd.rocm import DeepseekV32MLAAttention

    if getattr(config.attention_config, "hisparse_config", None) is not None:
        return
    # Core gathers and writes both caches before calling _forward_sparse_mqa.
    # DCP1 leaves no partial outputs to merge. GLM Loop has its own writer.
    provider = None
    for layer in model.modules():
        if not isinstance(layer, DeepseekV32MLAAttention):
            continue
        if layer.attn_backend is not ROCMAiterMLASparseBackend:
            continue
        # A CLI-selected FlashMLA layer already owns both writer and reader.
        # Do not probe D576 fallback packages or reject its packed KV dtype.
        if provider is None:
            provider = local_sparse_provider(config, core_pcp=True)
            if provider is None:
                return
        layer.attn_backend = LocalSparseBackend
        layer._dense_mha_metadata_layer_name = ""
        layer._hcu_local_sparse = provider
        layer._forward_sparse_mqa = MethodType(_local_mqa, layer)
