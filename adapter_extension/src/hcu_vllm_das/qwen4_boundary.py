# SPDX-License-Identifier: Apache-2.0
"""Opt-in, producer-only repair of a one-step Qwen4 DMTP prefix.

The target and DFlash context are causal. Only Native MTP consumes the
successor. Its last QSA compression group must be regenerated on private
pages. No change to the token hashes exchanged with Mooncake.
"""

import logging
import os
from copy import copy
from functools import wraps
from types import SimpleNamespace

import torch

log = logging.getLogger(__name__)


def producer(config):
    from .qwen4_dmtp import _has_native_mtp_prefix

    kv = config.kv_transfer_config
    sp = config.speculative_config
    pc = config.parallel_config
    return (
        os.getenv("DAS_DMTP_BOUNDARY") == "1"
        and kv is not None
        and kv.kv_role == "kv_producer"
        and kv.kv_connector == "MooncakeConnector"
        and sp is not None
        and _has_native_mtp_prefix(sp)
        and config.cache_config.enable_prefix_caching
        and pc.pipeline_parallel_size == pc.tensor_parallel_size == 1
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
        and config.model_config.hf_text_config.mtp_num_hidden_layers == 1
    )


def boundary_groups(config):
    def find(suffix):
        return [
            i
            for i, group in enumerate(config.kv_cache_groups)
            if any(
                "mtp.layers." in name and name.endswith(suffix)
                for name in group.layer_names
            )
        ]

    main = find(".self_attn.attn")
    index = find(".indexer.compressed_key_cache")
    if len(main) != 1 or len(index) != 1:
        raise ValueError(
            f"Unrecognized DMTP cache layout: {[g.layer_names for g in config.kv_cache_groups]}"
        )
    return main[0], index[0]


def private_tail(manager):
    """Use Core's reserved CoW slots, retention and retirement protocol.

    Keep num_cached_block unchanged: never publish the repaired private copy
    under the shared hash. The immutable source stays in the prefix pool.
    """
    count = manager.get_num_blocks_to_allocate
    admit = manager.add_local_computed_blocks

    @wraps(count)
    def reserve(request_id, num_tokens, new_computed_blocks, *args, **kwargs):
        n = count(request_id, num_tokens, new_computed_blocks, *args, **kwargs)
        return n + int(bool(new_computed_blocks))

    @wraps(admit)
    def redirect(
        request_id,
        new_computed_blocks,
        num_local_computed_tokens,
        num_external_computed_tokens,
    ):
        if new_computed_blocks and (
            num_external_computed_tokens
            or new_computed_blocks[-1].is_null
            or len(new_computed_blocks) * manager.block_size
            != num_local_computed_tokens
        ):
            raise RuntimeError("DMTP repair requires a complete local prefix")
        admit(
            request_id,
            new_computed_blocks,
            num_local_computed_tokens,
            num_external_computed_tokens,
        )
        if new_computed_blocks:
            manager._partial_hit_reqs[request_id] = (
                len(new_computed_blocks) - 1,
                new_computed_blocks[-1],
            )

    manager.get_num_blocks_to_allocate = reserve
    manager.add_local_computed_blocks = redirect


def configure_cache(cache):
    coord = cache.coordinator
    groups = boundary_groups(coord.kv_cache_config)
    managers = [coord.single_type_managers[i] for i in sorted(set(groups))]
    if coord.scheduler_block_size % 4 or any(
        m.block_size != coord.scheduler_block_size for m in managers
    ):
        raise ValueError("Unsupported partial or heterogeneous DMTP page layout")
    # Keep the original manager for retention and block accounting. A
    # read-only lookup view can now match the extra page for text requests.
    lookup = copy(coord)
    lookup.attention_groups = [
        g._replace(use_eagle=False) for g in coord.attention_groups
    ]
    original = cache.get_computed_blocks
    for m in managers:
        private_tail(m)

    @wraps(original)
    def get(request, max_cache_hit_length=None):
        if (
            request.mm_features
            or request.prompt_embeds is not None
            or request.lora_request is not None
            or not cache.prefix_cache_lookup_enabled(request)
        ):
            return cache.empty_kv_cache_blocks, 0, 0
        limit = request.num_tokens - 1
        if max_cache_hit_length is not None:
            limit = min(limit, max_cache_hit_length)
        blocks, hit, missing = lookup.find_longest_cache_hit(
            request.block_hashes, limit
        )
        if hit % coord.scheduler_block_size:
            return (
                cache.empty_kv_cache_blocks,
                0,
                hit - hit % coord.scheduler_block_size,
            )
        if (
            hit
            and cache.enable_kv_cache_events
            and getattr(request, "kv_cache_report_mode", "incremental") == "full"
        ):
            coord.emit_cached_block_events(request, blocks)
        return (
            cache.create_kv_cache_blocks(blocks),
            hit,
            hit + missing if missing else 0,
        )

    cache.get_computed_blocks = get
    log.warning(
        "DMTP private boundary enabled groups=%s block=%d",
        groups,
        coord.scheduler_block_size,
    )


def install():
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    init = Scheduler.__init__
    if getattr(init, "_das_boundary", False):
        return

    @wraps(init)
    def setup(self, *args, **kwargs):
        init(self, *args, **kwargs)
        if producer(self.vllm_config):
            if self.connector.supports_divergent_local_hybrid_hits:
                raise ValueError("DMTP repair requires a common hit boundary")
            configure_cache(self.kv_cache_manager)

    update = GPUModelRunner.update_requests

    @wraps(update)
    def track(self, scheduler_output):
        result = update(self, scheduler_output)
        repair = getattr(self.speculator, "_boundary", None)
        if repair is not None:
            repair.update(scheduler_output)
        return result

    setup._das_boundary = True
    Scheduler.__init__ = setup
    GPUModelRunner.update_requests = track


def project(model, hidden, ids):
    """Exactly the TP1 pre-attention part of Qwen4ExpMultiTokenPredictor."""
    (layer,) = model.layers
    x = model.fc_embedding(model.pre_fc_norm_embedding(model.embed_input_ids(ids)))
    h = model.pre_fc_norm_hidden(hidden).view(len(ids), -1, x.size(-1))
    h = (x[:, None] + model.fc_hidden(h)).flatten(1)
    return layer.attn_hyper_connection.mix(h)[1]


def write_group(model, hidden, ids, end, main_page, index_page, page_size):
    """Rebuild the final four keys together, including the compressed index."""
    attn = model.layers[0].self_attn
    index = attn.indexer
    x = project(model, hidden, ids)
    device = x.device
    pos = torch.arange(end - 4, end, device=device)
    axes = pos.expand(3, -1).contiguous()
    rows = torch.arange(4, device=device)
    main_slots = (main_page + 1) * page_size - 4 + rows
    compressed_slots = torch.full_like(rows, -1)
    compressed_slots[-1] = (index_page + 1) * (page_size // 4) - 1
    # A complete group reads no previous ring keys. The next chunk starts
    # aligned and has no dependency on this group's scratch slots.
    raw = SimpleNamespace(
        num_actual_tokens=4,
        logical_positions=pos,
        slot_mapping=torch.full_like(rows, -1),
        block_table=torch.zeros((1, 1), dtype=torch.int32, device=device),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32, device=device),
        token_to_req=torch.zeros(4, dtype=torch.int32, device=device),
    )
    compressed = SimpleNamespace(
        slot_mapping=compressed_slots,
        k_work_metadata=torch.zeros((1, 2), dtype=torch.int32, device=device),
    )
    qkv, _ = attn.qkv_proj(x)
    if attn.use_fused_qsa_prepare:
        q, keys = index.project(x)
        gate = x.new_empty((4, attn.num_heads, attn.head_dim))
        index._fused_prepare(
            q, keys, axes, raw, compressed, attn, qkv, main_slots, gate
        )
    else:
        _, raw_keys = index.project_qk(x, axes)
        index._update_and_compress(raw_keys, axes, raw, compressed)
        _, k, v, _ = attn._project_qkv_gate(qkv, axes)
        attn.impl.do_kv_cache_update(
            attn,
            k.view(4, attn.num_kv_heads, -1),
            v.view(4, attn.num_kv_heads, -1),
            attn.kv_cache,
            main_slots,
        )


class Boundary:
    """One retained compression group per physical MTP page, TP1 text only."""

    def __init__(self, config, helper):
        self.main, self.index = boundary_groups(config)
        self.size = config.kv_cache_groups[self.main].kv_cache_spec.block_size
        self.model = helper.model.model
        (layer,) = self.model.layers
        if layer.ple is not None or layer.self_attn.indexer.compress_ratio != 4:
            raise ValueError("Unsupported MTP boundary layer")
        self.pages = {}
        self.copies = {}
        self.pending = {}
        self.count = 0

    def update(self, output):
        self.copies = {dst: src for src, dst in output.kv_cache_block_copies or ()}
        self.pending.clear()
        for req in output.scheduled_new_reqs:
            end = req.num_computed_tokens
            if not end:
                continue
            if (
                end % self.size
                or not req.prompt_token_ids
                or end >= len(req.prompt_token_ids)
            ):
                raise RuntimeError("Unexpected DMTP prefix boundary")
            i = end // self.size - 1
            main, index = (req.block_ids[g][i] for g in (self.main, self.index))
            if main not in self.copies or index not in self.copies:
                raise RuntimeError("Refusing to repair a shared MTP cache page")
            self.pending[req.req_id] = (
                end,
                main,
                index,
                req.prompt_token_ids[end - 3 : end + 1],
            )

    def step(self, batch, metadata, hidden):
        if not batch.has_prefill:
            return
        attn = self.model.layers[0].self_attn
        table = metadata[attn.layer_name].block_table
        saves = []
        for i, rid in enumerate(batch.req_ids[: batch.num_reqs]):
            if not batch.is_prefilling_np[i]:
                continue
            start = int(batch.num_computed_tokens_np[i])
            stop = min(
                start + int(batch.num_scheduled_tokens[i]), int(batch.prefill_len_np[i])
            )
            offset = int(batch.query_start_loc_np[i])
            if rid in self.pending:
                end, main, index, ids = self.pending.pop(rid)
                src = self.copies[main]
                snapshot = self.pages.get(src)
                if snapshot is None or snapshot[0] != start or start != end:
                    raise RuntimeError("Missing MTP boundary checkpoint")
                write_group(
                    self.model,
                    snapshot[1],
                    torch.tensor(ids, device=hidden.device, dtype=torch.long),
                    end,
                    main,
                    index,
                    self.size,
                )
                self.count += 1
                if self.count & (self.count - 1) == 0:
                    log.warning(
                        "DMTP repaired private boundary=%d count=%d", end, self.count
                    )
            for col in range(start // self.size, (stop - 1) // self.size + 1):
                end = (col + 1) * self.size
                lo, hi = max(start, end - 4), min(stop, end)
                if hi > lo:
                    saves.append((i, col, end, lo, hi, offset + lo - start))
        if not saves:
            return
        # One batched D2H for page ownership, never one sync per token.
        reqs, cols = zip(*[(s[0], s[1]) for s in saves])
        page_ids = table[list(reqs), list(cols)].tolist()
        for page, (_, _, end, lo, hi, row) in zip(page_ids, saves):
            if page <= 0:
                raise RuntimeError("Cannot publish null DMTP page")
            if lo == end - 4:
                self.pages[page] = (end, hidden.new_empty((4, hidden.size(-1))))
            boundary, state = self.pages[page]
            if boundary != end:
                raise RuntimeError("MTP checkpoint owner changed inside a chunk")
            state[lo - end + 4 : hi - end + 4].copy_(hidden[row : row + hi - lo])
