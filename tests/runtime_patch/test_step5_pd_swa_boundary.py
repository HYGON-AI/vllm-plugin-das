# SPDX-License-Identifier: Apache-2.0
"""Exercise the last prompt token's sliding window across a Mooncake handoff."""

import asyncio
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_manager import KVCacheBlocks
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import (
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec

from vllm_hcu.distributed.kv_transfer.kv_connector.v1.mooncake import (
    mooncake_connector as mc,
)

PAGE = 64


def _endpoint(role, windows, extra, capacity, model_type="step5"):
    config = NS(
        max_in_flight_tokens=512,
        model_config=NS(hf_config=NS(model_type=model_type)),
        cache_config=NS(block_size=PAGE, enable_prefix_caching=False),
        kv_transfer_config=NS(kv_connector="MooncakeConnector", kv_role=role),
        scheduler_config=NS(max_num_seqs=4, disable_hybrid_kv_cache_manager=False),
    )
    pool = BlockPool(capacity, enable_caching=False, hash_block_size=PAGE)
    groups, managers = [], []
    for index, window in enumerate(windows):
        fields = dict(block_size=PAGE, num_kv_heads=1, head_size=8, dtype=torch.float16)
        if window:
            spec = SlidingWindowSpec(
                **fields, sliding_window=window, extra_retained_tokens=extra,
            )
            cls = SlidingWindowManager
        else:
            spec = FullAttentionSpec(**fields)
            cls = FullAttentionManager
        groups.append(NS(kv_cache_spec=spec))
        cap = spec.max_admission_blocks_per_request(512, 140000) if window else None
        managers.append(cls(
            spec, block_pool=pool, enable_caching=False, kv_cache_group_id=index,
            scheduler_block_size=PAGE, max_admission_blocks_per_request=cap,
        ))
    cache = NS(kv_cache_groups=groups, has_mamba_layers=False)
    scheduler = object.__new__(Scheduler)
    scheduler.max_model_len = 140000
    scheduler.kv_cache_manager = NS(
        coordinator=NS(single_type_managers=managers), block_pool=pool,
        cache_blocks=lambda *_: None, kv_cache_config=cache,
    )
    connector = scheduler.connector = object.__new__(mc.MooncakeConnector)
    connector.connector_scheduler = mc.MooncakeConnectorScheduler(config, role, cache)
    connector._bind_step5_kv_admission(scheduler)
    return scheduler, managers


def _plan(p, src, dst):
    worker = object.__new__(mc.MooncakeConnectorWorker)
    worker._step5_pd = True
    worker.kv_cache_config = p.kv_cache_manager.kv_cache_config
    worker._physical_blocks_per_logical_kv_block = 1
    worker.transfer_topo = mc.TransferTopology(
        tp_rank=0, tp_size=1, block_size=PAGE, engine_id="p", is_mla=False,
        is_mamba=False, total_num_kv_heads=1, attn_backends=[],
    )
    # Use one address unit per page to decode the actual coalesced plan.
    capacity = p.kv_cache_manager.block_pool.num_gpu_blocks
    regions = [mc.TransferRegion(f"layer.{i}", i, 0, 1, 1, i, capacity)
               for i in range(len(src))]
    peer = NS(remote_hostname="d", remote_port=1, remote_tp_size=1,
              remote_tp_rank=0, req_blocks={"d": ("x", dst)})
    return asyncio.run(worker._build_transfer_params(
        [("d", NS(local_block_ids=src))], peer, regions, regions,
    ))


@pytest.mark.parametrize("n,windows", [
    (1, (None, 4096)),
    (4158, (None, 4096)),
    (4159, (None, 4096)),  # replay needs key 63 from the previous page
    (4160, (None, 4096)),
    (4161, (None, 4096)),  # MTP3 re-prefill can still need key 63
    (4162, (None, 4096)),
    (4223, (None, 4096, 512)),
    (4166, (None, 4103, 519)),  # neither window is page-aligned
    (131071, (None, 4096)),
    (131072, (None, 4096)),
    (131073, (None, 4096, 512)),
])
@pytest.mark.parametrize("producer_extra,consumer_extra", [(0, 0), (0, 2), (0, 3), (2, 2)])
def test_step5_replay_gets_every_attended_page(n, windows, producer_extra, consumer_extra):
    capacity = len(windows) * ((n + PAGE - 1) // PAGE) + 8
    p, sources = _endpoint("kv_producer", windows, producer_extra, capacity)
    d, targets = _endpoint("kv_consumer", windows, consumer_extra, capacity)
    original = []
    for source, target in zip(sources, targets):
        source.allocate_new_blocks("p", n, n)
        original.append([b.block_id for b in source.req_to_blocks["p"]])
        # Core clips the producer before request_finished. The consumer
        # initially allocates for the entire external hit, before rollback.
        source.remove_skipped_blocks("p", n, num_prompt_tokens=n)
        target.add_local_computed_blocks("d", [], 0, n)
        target.allocate_external_computed_blocks("d", 0, n)

    p_blocks = KVCacheBlocks(tuple(g.req_to_blocks["p"] for g in sources))
    d_blocks = KVCacheBlocks(tuple(g.req_to_blocks["d"] for g in targets))
    src = p.connector.connector_scheduler.get_sw_clipped_blocks(p_blocks.get_block_ids())
    dst = d.connector.connector_scheduler.get_sw_clipped_blocks(
        d_blocks.get_unhashed_block_ids_all_groups()
    )
    d.failed_recving_kv_req_ids = set()
    d.finished_recving_kv_req_ids = {"d"}
    req = NS(request_id="d", num_tokens=n, num_computed_tokens=n)
    d._update_waiting_for_remote_kv(req)
    assert req.num_computed_tokens == n - 1

    starts, ends, counts, errors, reason = _plan(p, src, dst)
    assert not errors, reason
    mapping = {end + j: start + j for start, end, count in zip(starts, ends, counts)
               for j in range(count)}
    for i, window in enumerate(windows):
        first_key = max(0, req.num_computed_tokens - (window - 1) - consumer_extra) if window else 0
        table = targets[i].req_to_blocks["d"]
        for page in range(first_key // PAGE, len(table)):
            assert not table[page].is_null, (i, first_key, page)
            assert mapping[table[page].block_id] == original[i][page], (i, first_key, page)


def test_incompatible_swa_retention_rejects_null_source_before_emitting_any_copy():
    p, sources = _endpoint("kv_producer", (None, 128), 0, 32)
    d, targets = _endpoint("kv_consumer", (None, 193), 0, 32)
    for source, target in zip(sources, targets):
        source.allocate_new_blocks("p", 320, 320)
        source.remove_skipped_blocks("p", 320, num_prompt_tokens=320)
        target.add_local_computed_blocks("d", [], 0, 320)
        target.allocate_external_computed_blocks("d", 0, 320)
    src = KVCacheBlocks(tuple(g.req_to_blocks["p"] for g in sources))
    dst = KVCacheBlocks(tuple(g.req_to_blocks["d"] for g in targets))
    clipped = p.connector.connector_scheduler.get_sw_clipped_blocks(src.get_block_ids())
    needed = dst.get_unhashed_block_ids_all_groups()
    assert len(clipped[1]) == len(needed[1]) == 4
    assert clipped[1][0] == mc.NULL_BLOCK_ID
    starts, ends, counts, errors, reason = _plan(p, clipped, needed)
    assert not starts and not ends and not counts
    assert errors == ["d"] and reason


def test_other_model_keeps_core_sliding_window_policy():
    _, groups = _endpoint("kv_consumer", (None, 4096), 0, 128, model_type="other")
    assert groups[1].extra_retained_tokens == 0
