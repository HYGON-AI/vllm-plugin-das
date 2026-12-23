# SPDX-License-Identifier: Apache-2.0
"""Greedy DMTP bootstrap for a V2 Mooncake first-token resume.

P already fills Native MTP KV with the sampled successor. Transfer its
pre-final-mixer HC output, avoiding a second distributed MoE call on D.
Use only the first existing, padded verification slot. The target verifier
retains full authority over emission.
"""

import logging
import os
from functools import wraps

import torch

from .qwen4_boundary import boundary_groups

log = logging.getLogger(__name__)
MAGIC = 0x514D5401
WIDTH = 8192


def enabled(config):
    from .qwen4_dmtp import _has_native_mtp_prefix

    kv = config.kv_transfer_config
    sp = config.speculative_config
    pc = config.parallel_config
    return (
        os.getenv("DAS_DMTP_SEED") == "1"
        and kv is not None
        and kv.kv_connector == "MooncakeConnector"
        and kv.kv_role in ("kv_producer", "kv_consumer")
        and sp is not None
        and _has_native_mtp_prefix(sp)
        and config.model_config.hf_text_config.mtp_num_hidden_layers == 1
        and config.model_config.hf_text_config.hc_count
        * config.model_config.hf_text_config.hidden_size
        == WIDTH
        and config.model_config.dtype == torch.bfloat16
        and pc.tensor_parallel_size == pc.pipeline_parallel_size == 1
        and pc.prefill_context_parallel_size == pc.decode_context_parallel_size == 1
    )


def install():
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.mooncake_connector import (
        MooncakeConnectorWorker,
    )
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    register = MooncakeConnectorWorker.register_kv_caches
    if getattr(register, "_das_hc", False):
        return

    @wraps(register)
    def with_hc(self, kv_caches):
        if not enabled(self.vllm_config):
            return register(self, kv_caches)
        cfg = self.kv_cache_config
        group, _ = boundary_groups(cfg)
        anchor = next(
            n
            for n in cfg.kv_cache_groups[group].layer_names
            if "mtp.layers." in n and n.endswith(".self_attn.attn")
        )
        name = anchor + ".das_hc_v1"
        if self._physical_blocks_per_logical_kv_block != 1:
            raise ValueError("DMTP seed needs 1:1 physical pages")
        self.das_hc_group = group
        self.das_hc_size = cfg.kv_cache_groups[group].kv_cache_spec.block_size
        # Independent dense region, indexed by the same transfer group as MTP.
        # Keep the tensor alive for the lifetime of the registration.
        self.das_hc = torch.zeros(
            (cfg.num_blocks, WIDTH + 8),
            dtype=torch.bfloat16,
            device=kv_caches[anchor].device,
        )
        cfg.transfer_group_index_by_layer[name] = cfg.transfer_group_index_by_layer[
            anchor
        ]
        from vllm.v1.kv_cache_interface import FullAttentionSpec

        self._layer_specs[name] = FullAttentionSpec(
            block_size=1,
            num_kv_heads=1,
            head_size=(WIDTH + 8) // 2,
            dtype=torch.bfloat16,
        )
        log.warning(
            "Registering DMTP HC transfer group=%d pages=%d", group, cfg.num_blocks
        )
        return register(self, {**kv_caches, name: self.das_hc})

    update = GPUModelRunner.update_requests

    @wraps(update)
    def resume(self, scheduler_output):
        result = update(self, scheduler_output)
        if enabled(self.vllm_config) and hasattr(self.kv_connector, "kv_connector"):
            worker = self.kv_connector.kv_connector.connector_worker
            if worker.is_kv_consumer and scheduler_output.scheduled_new_reqs:
                seed(self, worker, scheduler_output)
            elif not worker.is_kv_consumer:
                self.speculator._seed_worker = worker
        return result

    with_hc._das_hc = True
    MooncakeConnectorWorker.register_kv_caches = with_hc
    GPUModelRunner.update_requests = resume


def capture(helper):
    # A fixed address also catches the skip_sample path and graph replays.
    forward = helper._run_model
    buf = torch.empty(
        (helper.max_num_reqs, WIDTH), device=helper.device, dtype=torch.bfloat16
    )

    @wraps(forward)
    def collect(*args, **kwargs):
        sample, hc = forward(*args, **kwargs)
        idx = helper.last_token_indices[: buf.shape[0]].clamp(0, hc.shape[0] - 1)
        buf[: len(idx)].copy_(hc.index_select(0, idx.long()))
        return sample, hc

    helper._run_model = collect
    return buf


def publish(worker, buf, batch, metadata, attn, last_sampled):
    if not hasattr(worker, "das_hc"):
        return
    for i in range(batch.num_reqs):
        n = int(batch.prefill_len_np[i])
        if not batch.is_prefilling_np[i] or n <= 0:
            continue
        start = int(batch.num_computed_tokens_np[i])
        stop = start + int(batch.num_scheduled_tokens[i])
        size = worker.das_hc_size
        table = metadata[attn.layer_name].block_table
        # Pages can be recycled across owners. Never send an old HC row
        # in the transfer for a new prompt. The final row is overwritten
        # directly, except on padded steps whose last position is ambiguous.
        first_new = (start + size - 1) // size
        clear_end = (min(stop, n) + size - 1) // size - int(stop == n)
        if first_new < clear_end:
            worker.das_hc.index_fill_(0, table[i, first_new:clear_end].long(), 0)
        if stop != n:
            continue
        page = table[i, (n - 1) // size].long()
        # Indexing by a device scalar with [] forces a host synchronization.
        row = buf.new_empty((1, WIDTH + 8))
        row[0, :WIDTH].copy_(buf[i])
        header = row[0, WIDTH:].view(torch.int32)
        header[0], header[1] = MAGIC, n
        header[2].copy_(last_sampled[batch.idx_mapping_np[i]].reshape(()))
        header[3].copy_(batch.input_ids[int(batch.query_start_loc_np[i + 1]) - 1])
        worker.das_hc.index_copy_(0, page.view(1), row)


def seed(runner, worker, output):
    pending = []
    for req in output.scheduled_new_reqs:
        n = req.prompt_len
        ids = req.prefill_token_ids
        if (
            not n
            or req.num_computed_tokens != n
            or ids is None
            or len(ids) != n + 1
            or req.sampling_params is None
            or req.sampling_params.temperature != 0
            or req.mm_features
            or req.lora_request is not None
            or not output.scheduled_spec_decode_tokens.get(req.req_id)
            or output.scheduled_spec_decode_tokens[req.req_id][0] != -1
        ):
            continue
        page = req.block_ids[worker.das_hc_group][(n - 1) // worker.das_hc_size]
        if page <= 0:
            continue
        pending.append((page, req.req_id, [MAGIC, n, ids[-1], ids[-2]]))
    if not pending:
        return
    # Check a batch of headers together. A missing, stale or incompatible
    # payload must leave the runner's padded verification slots unchanged.
    pages, _, _ = zip(*pending)
    rows = worker.das_hc[list(pages)]
    headers = rows[:, WIDTH:].view(torch.int32).tolist()
    valid = [i for i, (_, _, expected) in enumerate(pending) if headers[i] == expected]
    if not valid:
        if not getattr(worker, "das_hc_missed", False):
            log.warning(
                "DMTP resume had no matching HC header, using normal verification"
            )
            worker.das_hc_missed = True
        return
    mtp = runner.speculator.mtp_helper.model
    _, sample, _ = mtp.model.hyper_connection_mixer.mix(rows[valid, :WIDTH])
    drafts = mtp.compute_logits(sample).argmax(-1)
    states = runner.req_states
    slots = [states.req_id_to_index[pending[i][1]] for i in valid]
    states.draft_tokens[slots, 0] = drafts.to(states.draft_tokens.dtype)
    if not getattr(worker, "das_hc_used", False):
        log.warning(
            "DMTP first draft initialized from remote HC requests=%d", len(valid)
        )
        worker.das_hc_used = True
