# SPDX-License-Identifier: Apache-2.0
"""Allow Q32 only on the HY4 Flash DFly5 verification layout."""

import os
import re

ROWS = tuple(range(6, 49, 6))
LAYER_IDS = tuple(range(5))


def attach(layer, cfg, model):
    if os.environ.get("HY4_EP8_DRAFT_HEADS") != "32":
        raise RuntimeError("DFly head-count experiment is not enabled")
    import torch

    impl = layer.mla_attn.impl
    p = cfg.parallel_config
    gpu = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not (
        gpu.gcnArchName.split(":")[0] == "gfx938"
        and gpu.multi_processor_count == 64
        and p.tensor_parallel_size == p.pipeline_parallel_size == 1
        and p.data_parallel_size == 8
        and p.decode_context_parallel_size == p.prefill_context_parallel_size == 1
        and cfg.attention_config.hisparse_config is None
        and layer.num_local_heads == 32
        and layer.scaling == 0.0625
        and layer.is_sparse
        and layer.external_topk
        and not layer.is_window_layer
        and layer.layer_idx in LAYER_IDS
        and model.num_hidden_layers == 5
        and model.index_topk == 2176
        and model.target_index_topk == 2048
        and not model.context_local_window
        and not getattr(model, "sample_from_anchor", False)
        and impl.kv_cache_dtype == "fp8_ds_mla"
        and getattr(getattr(impl, "_hcu_ops", None), "source", None)
        == "flash_mla.flash_mla_interface"
        and not os.getenv("FLASH_MLA_FP8_FIXED_SPLITS")
    ):
        raise RuntimeError("Unsupported DFly profile for the EP8 H32 trial")
    impl._ep8_draft_id = layer.layer_idx
    impl._ep8_draft_seen = set()


def accepts(op, q, kv, idx, t):
    sink = getattr(op, "sinks", None)
    return (
        getattr(op, "_ep8_draft_id", None) in LAYER_IDS
        and getattr(op, "_hcu_small_head_device", None) is not None
        and q.device == op._hcu_small_head_device
        and op.fp8_decode_padded_heads == 64
        and op.softmax_scale == 0.0625
        and q.ndim == 4
        and q.shape[1] in ROWS
        and q.shape == (1, q.shape[1], 32, 576)
        and q.dtype == t.bfloat16
        and q.stride(-1) == 1
        and q.storage_offset() % 8 == 0
        and sink is not None
        and sink.device == q.device
        and sink.shape == (32,)
        and sink.dtype == t.float32
        and idx.shape == (1, q.shape[1], 2176)
        and idx.dtype == t.int32
        and idx.device == q.device
        and idx.is_contiguous()
        and kv.device == q.device
        and kv.ndim == 3
        and kv.shape[0] > 0
        and kv.shape[1:] == (64, 656)
        and kv.dtype == t.uint8
        and kv.storage_offset() % 16 == 0
        and kv.stride(0) in (64 * 656, 128 * 656)
        and kv.stride(1) == 656
        and kv.stride(2) == 1
    )


def record(op, q, kv, idx, heads):
    if q.shape[1] not in ROWS:
        return
    key = (q.shape[1], idx.shape[-1], heads, kv.stride(0))
    if key not in op._ep8_draft_seen:
        print("EP8_DRAFT_HEADS", os.getpid(), op._ep8_draft_id, *key, flush=True)
        op._ep8_draft_seen.add(key)


def audit_draft(log, active):
    entries = [
        tuple(map(int, m))
        for m in re.findall(
            r"\bEP8_DRAFT_HEADS +(\d+) +(\d+) +(\d+) +(\d+) +(\d+) +(\d+)\b", log
        )
    ]
    if not active:
        if entries:
            raise ValueError("Unexpected DFly attention variant")
        return
    pids = {e[0] for e in entries}
    expected = {(p, i, r, 2176, 32) for p in pids for i in LAYER_IDS for r in ROWS}
    if (
        len(pids) != 8
        or len(entries) != len(expected)
        or any(e[-1] not in (64 * 656, 128 * 656) for e in entries)
        or {e[:-1] for e in entries} != expected
    ):
        raise ValueError(
            f"DFly H32 did not cover all ranks/layers/rows ({len(entries)} markers)"
        )
