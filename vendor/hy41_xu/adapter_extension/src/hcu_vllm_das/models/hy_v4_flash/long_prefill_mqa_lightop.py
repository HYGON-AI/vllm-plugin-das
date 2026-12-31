# SPDX-License-Identifier: Apache-2.0
"""Use the packaged LightOp scorer for qualified long IndexPool prefills."""

import torch

from vllm.config import CUDAGraphMode


LIGHTOP_QUERY_CHUNK = 1024


def resolve_lightop_scorer(config, num_heads, ratio):
    if (num_heads != 16 or ratio != 4 or config.cache_config.cache_dtype != 'fp8_ds_mla'
            or config.parallel_config.tensor_parallel_size != 4
            or config.attention_config.hisparse_config is None or not torch.cuda.is_available()):
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.gcnArchName.split(':')[0], props.multi_processor_count) != ('gfx936', 80):
        return None
    try:
        from lightop.gemmopt import get_paged_mqa_logits_metadata, paged_mqa_logits
    except ImportError:
        return None

    def score(query, cache, weights, lengths, table, width, schedules, key):
        rows = lengths.reshape(-1).contiguous()
        pages = table[:, :width // 64].contiguous()
        schedule = schedules.get(key)
        if schedule is None:
            schedule = get_paged_mqa_logits_metadata(rows, 64, 80)
            schedules[key] = schedule
        return paged_mqa_logits(query, cache, weights, rows, pages, schedule, width,
                                clean_logits=True, is_prefill=False)

    return score


def use_lightop_scorer(scorer, mode, cache, block_table, tokens, width):
    return (
        scorer is not None and mode is CUDAGraphMode.NONE
        and tokens >= 2048 and 4096 <= width <= 16448 and width % 64 == 0
        and block_table.ndim == 2 and block_table.shape[1] >= width // 64
        and block_table.dtype == torch.int32 and block_table.device == cache.device
        and cache.device.type == 'cuda' and cache.dtype == torch.uint8
        and cache.ndim == 3 and cache.shape[1:] == (64, 132)
        and cache.stride() == (1385472, 132, 1) and cache.storage_offset() % 16 == 0
    )
