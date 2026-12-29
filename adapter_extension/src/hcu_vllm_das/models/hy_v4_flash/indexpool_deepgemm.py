# SPDX-License-Identifier: Apache-2.0
"""Opt-in HY4 Flash P16 IndexPool scorer for the HCU DeepGEMM FP8 prefix ABI."""
import os

import torch

from .indexpool_logits_budget import bounded_logits_chunk, logits_limit_mib
from .indexpool_dynamic_gate import native_ep2_producer

_reported_pid = None


def report_deepgemm(stride, rows, width):
    """Log once per live worker independently of the plugin logger's filters."""
    global _reported_pid
    pid = os.getpid()
    if _reported_pid == pid:
        return
    from vllm.distributed import get_ep_group, get_pcp_group

    pcp = get_pcp_group().rank_in_group
    ep = get_ep_group().rank_in_group
    print(f"HY4 P DeepGEMM MQA pid={pid} pcp={pcp} ep={ep} heads=16 "
          f"stride={stride} rows={rows} width={width} "
          f"logits_limit_mib={logits_limit_mib()}", flush=True)
    _reported_pid = pid


def resolve_deepgemm(config, indexer):
    mode = os.getenv("HY4_P_DG_MQA", "off")
    if mode == "off":
        return None
    logits_limit_mib()  # Reject an invalid experimental allocation before work.
    if (mode != "prefix" or os.getenv("HY4_COMPACT_TRIAL") == "1"
            or os.getenv("HCU_HY4_FLASH_P_MQA", "off") in ("direct", "compact")):
        raise ValueError("HY4_P_DG_MQA requires a standalone prefix trial")
    from .runtime import is_hcu_platform
    from .indexpool_dynamic_gate import small_producer

    p = config.parallel_config
    extra = getattr(config, "additional_config", None) or {}
    if not (is_hcu_platform() and torch.cuda.is_available()
            and ((extra.get("hy4_flash_supernode16") is True
                  and p.prefill_context_parallel_size == 16)
                 or small_producer(config) or native_ep2_producer(config))
            and extra.get("hyv4_flash_dynamic_indexpool") is True
            and getattr(config.kv_transfer_config, "kv_role", None) == "kv_producer"
            and p.enable_expert_parallel
            and p.tensor_parallel_size == p.pipeline_parallel_size == 1
            and p.data_parallel_size == p.decode_context_parallel_size == 1
            and config.speculative_config is None
            and config.attention_config.hisparse_config is None
            and config.cache_config.cache_dtype == "fp8_ds_mla"
            and not indexer.use_mx_scales and not indexer.varlen
            and indexer.num_heads == 16 and indexer.ratio == 4
            and indexer.group_budget == 511):
        raise ValueError("DeepGEMM MQA requires an admitted HY4-Flash PCP/EP "
                         "producer, including explicit native-HT PCP2")
    props = torch.cuda.get_device_properties(torch.cuda.current_device())
    if props.gcnArchName.split(":")[0] != "gfx938":
        raise ValueError("DeepGEMM FP8 prefix prefill requires gfx938")
    from deepgemm import fp8_fp4_paged_mqa_logits, get_paged_mqa_logits_metadata

    return get_paged_mqa_logits_metadata, fp8_fp4_paged_mqa_logits


from .indexpool_prefix_plan import plan_pages as _segments, score_plan


def score_deepgemm(api, q, cache, weights, table, owner, upper, width, chunk, select, *, step=None,
                  select_into=None):
    """Return (sorted Top511, native call count). Only valid prefixes are defined."""
    rows = upper.numel()
    if not (0 < width <= 81920 and width % 64 == 0 and chunk > 0
            and 0 < rows <= 65535 and upper.shape == owner.shape == (rows,)
            and upper.dtype == torch.int32 and owner.dtype == torch.int64
            and cache.ndim == 3 and cache.shape[1:] == (64, 132)
            and cache.dtype == torch.uint8 and cache.stride(0) >= 8448
            and cache.stride()[1:] == (132, 1)
            and table.ndim == 2 and table.shape[0] > 0
            and table.shape[1] >= width // 64 and table.dtype == torch.int32
            and q.shape == (rows, 1, 16, 128) and q.dtype == torch.float8_e4m3fn
            and weights.shape == (rows, 16) and weights.dtype == torch.float32
            and all(x.device == q.device for x in (weights, table, owner, upper, cache))
            and all(x.is_contiguous() and x.data_ptr() % 16 == 0 for x in (q, weights))):
        raise ValueError("DeepGEMM MQA incompatible input layout")
    # Keep the historical 128 MiB default. Larger validated opt-in limits still
    # respect the caller's independent VLLM_SPARSE_INDEXER_MAX_LOGITS_MB budget.
    chunk = bounded_logits_chunk(width, chunk)
    if step is None:
        columns = torch.arange(width // 64, dtype=torch.int32, device=q.device)
        segments = _segments(table, owner, upper, cache.shape[0], columns)
    else:
        columns, segments = step.pages(_segments, table, owner, upper, cache.shape[0], width)
    return score_plan(api, q, cache, weights, upper, width, chunk, select, segments,
                      select_into=select_into)
