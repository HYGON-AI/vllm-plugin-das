# SPDX-License-Identifier: Apache-2.0
"""Optional H16 scorer for the HY4 HiSparse page64 cache on gfx936."""

import torch

from vllm.config import CUDAGraphMode


def resolve_deepgemm_scorer(config, heads, ratio, budget):
    if (heads != 16 or ratio != 4 or budget != 511
            or config.cache_config.cache_dtype != "fp8_ds_mla"
            or config.parallel_config.tensor_parallel_size != 4
            or config.attention_config.hisparse_config is None
            or not torch.cuda.is_available()):
        return None
    # Use the same default-on master switch as IndexPool Top511 and its
    # compile-cache factor. An explicit OFF must bypass the optional library.
    from hcu_vllm_das.environment import fp8_fusions_enabled

    if not fp8_fusions_enabled():
        return None
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (props.gcnArchName.split(":")[0], props.multi_processor_count) != ("gfx936", 80):
        return None

    from hcu_vllm_das.adapter_api import adapter_module

    # Respect explicit Adapter backend selection, including an explicit AITER.
    if "vllm_paged_mqa_logits" in adapter_module("hcu_config").load()["ops"]:
        return None
    try:
        from deepgemm import paged_mqa_logits
        from deepgemm.version import version
        from hcu_adapter._base import Missing
    except ImportError:
        return None
    if (version != "2.1.0" or isinstance(paged_mqa_logits, Missing)
            or not callable(paged_mqa_logits)):
        return None
    return paged_mqa_logits


def use_deepgemm_scorer(scorer, mode, cache, table, rows, width, chunk):
    # V2 captures FULL via forward_fn(NONE). Use the static score geometry,
    # never device lengths, which change on replay. The crossover includes
    # padding the reference path from 16 to 32 heads and selecting Top511.
    full_width = width == 16896 and 12 <= rows <= 768
    short_width = 2048 <= width <= 2304 and width % 64 == 0
    mixed = short_width and 18 <= rows <= 768
    prefill = short_width and rows == 8192 and mode is not CUDAGraphMode.FULL
    return (
        scorer is not None and (full_width or mixed or prefill) and chunk >= rows
        and table.ndim == 2 and table.shape[1] >= width // 64
        and table.dtype == torch.int32 and table.device == cache.device
        and cache.device.type == "cuda" and cache.dtype == torch.uint8
        and cache.ndim == 3 and cache.shape[1:] == (64, 132)
        and cache.stride() in ((1385472, 132, 1), (503808, 132, 1)) and cache.storage_offset() % 16 == 0
    )


def select_deepgemm_groups(scorer, q, cache, weights, lengths, table, width, upper):
    from .indexpool_ops import select_groups

    # Empty/padded rows use a positive launch length. Never dereference their
    # page IDs, and always use the original (possibly zero) bound for Top511.
    pages = torch.where(upper[:, None] > 0, table[:, :width // 64], 0)
    logits = scorer(q.contiguous(), cache.unsqueeze(2), weights.contiguous(),
                    lengths.reshape(-1), pages, width, clean_logits=False)
    # Invalid columns are unspecified. Only the prefix-aware selector may
    # consume them, never expose this tensor via the generic Adapter ABI.
    return select_groups(logits, upper, 511)
