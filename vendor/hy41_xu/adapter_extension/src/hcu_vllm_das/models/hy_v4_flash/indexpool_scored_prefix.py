# SPDX-License-Identifier: Apache-2.0
"""Optional P16 IndexPool scorer with validated live pages and prefix-only selection."""
import os

import torch


def resolve_scored_prefix(config, indexer):
    mode = os.getenv("HCU_HY4_FLASH_P_MQA", "off")
    if mode not in ("direct", "compact"):
        return None
    from .runtime import is_hcu_platform
    from ...environment import fp8_fusions_enabled

    p = config.parallel_config
    extra = getattr(config, "additional_config", None) or {}
    if not (is_hcu_platform() and fp8_fusions_enabled()
            and extra.get("hy4_flash_supernode16") is True
            and extra.get("hyv4_flash_dynamic_indexpool") is True
            and getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer"
            and p.enable_expert_parallel and p.prefill_context_parallel_size == 16
            and p.tensor_parallel_size == p.pipeline_parallel_size == 1
            and p.data_parallel_size == p.decode_context_parallel_size == 1
            and config.speculative_config is None
            and config.attention_config.hisparse_config is None
            and config.cache_config.cache_dtype == "fp8_ds_mla"
            and not indexer.use_mx_scales and not indexer.varlen
            and indexer.num_heads == 16 and indexer.ratio == 4
            and indexer.group_budget == 511 and torch.cuda.is_available()):
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        return None
    try:
        import aiter
        from hcu_adapter._base import Missing
        from hcu_adapter.bridges.vllm_paged_mqa import aiter_paged_mqa_logits
        from hcu_adapter.kernels.indexer_topk_lightop import select_indexpool_groups
    except ImportError:
        return None
    scorer = getattr(aiter, "paged_mqa_logits", None)
    if (indexer._paged_logits is not aiter_paged_mqa_logits
            or isinstance(scorer, Missing) or not callable(scorer)
            or (mode == "direct" and getattr(scorer, "supports_page_stride", False) is not True)):
        return None
    return mode, scorer, select_indexpool_groups


def _validated_layout(cache, table, owner, upper, width):
    # owner comes from _query_metadata, which bounds it to [0, nreq).
    # Use the actual maximum causal prefix amongst this rank's query rows.
    # Do not touch a cache page merely because it fits table capacity.
    request_max = upper.new_zeros((table.shape[0],))
    safe_owner = owner.clamp(0, table.shape[0] - 1)
    request_max.scatter_reduce_(0, safe_owner, upper, reduce="amax", include_self=True)
    ids = table[:, :width // 64]
    needed = (torch.arange(ids.shape[1], dtype=torch.int32, device=ids.device)
              * 64 < request_max[:, None])
    # Core BlockPool reserves ID 0 as the null page.
    invalid = (((ids <= 0) | (ids >= cache.shape[0])) & needed).any()
    invalid = invalid | (owner != safe_owner).any()
    invalid = invalid | (upper < 0).any() | (upper > width).any()
    # One explicit validation sync per layer is included in the measured path.
    # No invalid active map can reach a native kernel or a fallback gather.
    status = int((invalid.int() * 2 + needed.any().int()).item())
    if status >= 2:
        raise ValueError("IndexPool request owner, active page or causal prefix is out of bounds")
    if status == 0:
        return None
    # Zero-prefix rows are passed to AITER with one dummy position. Use a
    # mapped page, never page zero by convention. Selection sees upper=0.
    fallback = ids[:, 0].masked_fill(request_max == 0, cache.shape[0]).amin()
    return torch.where(needed, ids, fallback).contiguous()


def score_prefix(provider, quant_q, cache, weights, table, owner, upper, width, chunk):
    # Called only from the P16 non-MX branch with query metadata from this layer.
    if provider is None:
        return None
    mode, scorer, select = provider
    tokens = upper.numel()
    device = cache.device
    if not (device.type == "cuda" and torch.version.hip
            # PCP partitions change both the compressed width and local query rows.
            and 2304 <= tokens <= 2592 and 75456 <= width <= 77376 and width % 64 == 0
            and 0 < chunk and chunk * width <= 2**26
            and cache.ndim == 3 and 0 < cache.shape[0] and cache.shape[1:] == (64, 132)
            and cache.dtype == torch.uint8 and cache.stride(0) >= 8448
            and cache.stride(0) % 4 == 0 and cache.stride()[1:] == (132, 1)
            and cache.data_ptr() % 4 == 0 and cache.numel() < 2**31
            and table.ndim == 2 and 1 <= table.shape[0] <= 8
            and table.shape[1] >= width // 64 and table.dtype == torch.int32
            and owner.shape == (tokens,) and owner.dtype == torch.int64
            and upper.shape == (tokens,) and upper.dtype == torch.int32
            and quant_q.shape == (tokens, 1, 32, 128)
            and quant_q.dtype == torch.float8_e4m3fn and quant_q.data_ptr() % 4 == 0
            and weights.shape == (tokens, 32) and weights.dtype == torch.float32
            and not quant_q.requires_grad and not weights.requires_grad
            and all(x.device == device and not x.is_neg() for x in
                    (table, quant_q, weights, upper, owner))
            and all(x.is_contiguous() for x in (quant_q, weights, owner, upper))
            and torch.cuda.current_device() == device.index
            and not torch.cuda.is_current_stream_capturing()):
        return None
    ids = _validated_layout(cache, table, owner, upper, width)
    if ids is None:
        return upper.new_full((tokens, 511), -1)
    if mode == "compact":
        # Each page has 8192 FP8 key bytes and a 256-byte FP32 scale tail.
        # as_strided preserves both page gaps and nonzero storage offsets.
        raw = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
        data = raw.index_select(0, ids.reshape(-1).long()).view(-1, 64, 1, 132)
        ids = torch.arange(ids.numel(), device=device, dtype=torch.int32).view_as(ids)
    else:
        data = cache.unsqueeze(2)
    chunks = []
    for first in range(0, tokens, chunk):
        sl = slice(first, first + chunk)
        valid = upper[sl]
        scores = scorer(quant_q[sl], data, weights[sl], valid.clamp_min(1),
                        ids[owner[sl]].contiguous(), width, clean_logits=False)
        # Only the length-aware native selector may see undefined scorer
        # padding. Never publish scores to the generic adapter contract.
        selected = select(scores, valid, 511)
        if selected is None:
            return None
        chunks.append(selected)
        del scores
    return torch.cat(chunks, dim=0)
