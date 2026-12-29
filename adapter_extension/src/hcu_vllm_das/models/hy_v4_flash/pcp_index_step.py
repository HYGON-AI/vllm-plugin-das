# SPDX-License-Identifier: Apache-2.0
"""Forward-local reuse for HY4 Flash P16. No KV values or scores are shared."""
import os
import re

import torch
from .indexpool_dynamic_gate import small_producer
from .indexpool_dynamic_gate import native_ep2_producer


_KEY = "hcu_hy4_pcp_index_step"


def resolve_order(cfg, layer_types, prefix):
    """All workers use model order, never local cache hits, to choose collectives."""
    if os.environ.get("HY4_P_INDEX_STEP", "0") == "0":
        return None
    p = cfg.parallel_config
    opts = cfg.additional_config or {}
    layers = [i for i, typ in enumerate(layer_types) if typ != "sliding_attention"]
    layer = re.search(r"(?:^|\.)layers\.(\d+)\.self_attn\.indexer$", prefix)
    if not (os.environ["HY4_P_INDEX_STEP"] == "1"
            and opts.get("hyv4_flash_dynamic_indexpool") is True
            and ((opts.get("hy4_flash_supernode16") is True
                  and p.prefill_context_parallel_size == 16)
                 or small_producer(cfg) or native_ep2_producer(cfg))
            and p.enable_expert_parallel
            and p.tensor_parallel_size == p.data_parallel_size == 1
            and p.pipeline_parallel_size == p.decode_context_parallel_size == 1
            and not getattr(p, "use_ubatching", False) and cfg.use_v2_model_runner
            and getattr(cfg.kv_transfer_config, "kv_role", None) == "kv_producer"
            and cfg.speculative_config is None and cfg.attention_config.hisparse_config is None
            and cfg.cache_config.cache_dtype == "fp8_ds_mla"
            and len(layer_types) == 42 and len(layers) == 12
            and layer and int(layer[1]) in layers):
        raise ValueError("IndexPool reuse requires the reviewed HY4-Flash "
                         "P16 or opted-in P8 layer order")
    return layers.index(int(layer[1])), len(layers)


def _view(x):
    return x.data_ptr(), x.shape, x.stride(), x.dtype, x.device


class IndexStep:
    """Only holds data belonging to this forward, this mapping and this stream."""

    def __init__(self, positions, mapping, stream, gather):
        self.source = positions
        self.mapping = mapping
        self.stream = stream
        self.positions = gather(positions.movedim(-1, 0), mapping).movedim(0, -1)
        self.next_layer = 1
        self._query_key = self._page_key = None

    def query(self, prepare, km, ratio):
        # Input metadata is read-only in the attention leaf. Different builders
        # can use different slices. Keep those independent even within one step.
        key = (_view(km.query_start_loc), _view(km.seq_lens), km.num_actual_tokens, ratio)
        if key != self._query_key:
            self._query = prepare(km.query_start_loc, km.seq_lens, km.num_actual_tokens, ratio)
            self._query_key = key
            self._page_key = None
        return self._query

    def pages(self, validate, table, owner, upper, capacity, width):
        # A new layer can have another block table. Never bind on shape alone.
        key = (_view(table), _view(owner), _view(upper), capacity, width)
        if key != self._page_key:
            columns = torch.arange(width // 64, dtype=torch.int32, device=table.device)
            segments = tuple(validate(table, owner, upper, capacity, columns))
            self._pages = columns, segments
            self._page_key = key
        return self._pages


def begin(context, order, positions, mapping, stream, gather):
    """The first layer always refreshes, even when an input buffer is reused."""
    ordinal, count = order
    extras = context.additional_kwargs
    if ordinal == 0:
        step = IndexStep(positions, mapping, stream, gather)
        extras[_KEY] = step
        return step
    step = extras.get(_KEY)
    # Never take a rank-local fallback that would introduce an extra collective.
    if (step is None or step.next_layer != ordinal or step.mapping is not mapping
            or step.stream != stream or _view(step.source) != _view(positions)):
        raise RuntimeError("PCP IndexPool step changed mapping, stream, positions or layer order")
    step.next_layer += 1
    if ordinal + 1 == count:
        del extras[_KEY]
    return step
