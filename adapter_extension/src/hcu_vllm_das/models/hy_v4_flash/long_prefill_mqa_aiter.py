# SPDX-License-Identifier: Apache-2.0
"""Compact request-visible pool pages for native scoring of long prefills."""

import torch

from vllm.config import CUDAGraphMode


def resolve_aiter_prefill_scorer(config, num_heads, ratio):
    parallel = config.parallel_config
    if (num_heads != 16 or ratio != 4
            or config.cache_config.cache_dtype != 'fp8_ds_mla'
            or parallel.tensor_parallel_size != 4
            or any(getattr(parallel, name) != 1 for name in (
                'data_parallel_size', 'pipeline_parallel_size',
                'prefill_context_parallel_size', 'decode_context_parallel_size'))
            or parallel.enable_expert_parallel
            or config.attention_config.hisparse_config is not None
            or not torch.cuda.is_available()):
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.gcnArchName.split(':')[0], props.multi_processor_count) != ('gfx936', 80):
        return None
    try:
        import aiter
        from hcu_adapter._base import Missing
    except ImportError:
        return None
    scorer = getattr(aiter, 'paged_mqa_logits', None)
    return scorer if callable(scorer) and not isinstance(scorer, Missing) else None


def use_aiter_prefill_scorer(scorer, mode, cache, table, tokens, width):
    eligible = (
        scorer is not None and mode in (CUDAGraphMode.NONE, CUDAGraphMode.PIECEWISE)
        and 2048 <= tokens <= 8192 and 4096 <= width <= 16960 and width % 64 == 0
        and cache.device.type == 'cuda' and cache.dtype == torch.uint8
        and cache.ndim == 3 and cache.shape[0] > 0 and cache.shape[1:] == (64, 132)
        and cache.stride() in ((8448, 132, 1), (1385472, 132, 1), (2015232, 132, 1))
        and cache.storage_offset() % 16 == 0
        and table.device == cache.device and table.dtype == torch.int32
        and table.ndim == 2 and 1 <= table.shape[0] <= 8
        and table.shape[1] >= width // 64
    )
    # PIECEWISE excludes the metadata-dependent attention leaf. Actual graph
    # capture and FULL replay retain the original fixed-capacity scorer.
    return eligible and not torch.cuda.is_current_stream_capturing()


def compact_prefill_pages(cache, request_table, width):
    columns = width // 64
    if cache.is_contiguous():
        return cache.unsqueeze(2), request_table[:, :columns].contiguous()
    # Copy only these requests' visible page-table capacity, once per layer
    # and prefill forward. Future/padded columns are not valid scorer inputs.
    pages = request_table[:, :columns].reshape(-1).long().clamp(0, cache.shape[0] - 1)
    raw = cache.as_strided((cache.shape[0], 8448), (cache.stride(0), 1))
    compact = raw.index_select(0, pages).view(-1, 64, 1, 132)
    table = torch.arange(pages.numel(), device=cache.device, dtype=torch.int32)
    return compact, table.view(request_table.shape[0], columns)
