# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Exercise native vLLM 0.33 KV cache and scheduler with Mamba checkpoint fixes."""

from __future__ import annotations

from types import ModuleType, SimpleNamespace

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    KVCacheGroup,
    MambaSpec,
)
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager
from vllm.v1.request import Request

from hcu_vllm_das import mamba_checkpoint_cache as cache_fix


@pytest.fixture(autouse=True)
def _activate_contract():
    cache_fix.apply_scheduler()
    init_none_hash(sha256)


def _request(name: str, tokens: list[int]) -> Request:
    return Request(
        request_id=name,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=17),
        pooling_params=None,
        block_hasher=get_request_block_hasher(16, sha256),
    )


def _manager(speculative: int = 0, checkpoints: int = 1, mamba_groups: int = 1):
    specs = [
        FullAttentionManager.layer_config(AttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        ))
    ]
    specs.extend(
        MambaManager.layer_config(MambaSpec(
            block_size=64,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
        ), enable_prefix_caching=True,
            num_speculative_blocks=speculative,
            num_prefill_checkpoint_blocks=checkpoints,
            prefill_checkpoint_alignment=16 if checkpoints else None,
        )
        for _ in range(mamba_groups)
    )
    config = KVCacheConfig(
        num_blocks=128,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({f"layer{i}": spec}) for i, spec in enumerate(specs)
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
        enable_mamba_shared_prefix_checkpoint=True,
        scheduler_block_size=64,
        hash_block_size=16,
    )


@pytest.mark.parametrize("source", ["local", "external"])
@pytest.mark.parametrize("chunk_end", [150, 192, 230])
@pytest.mark.parametrize("speculative", [0, 3])
@pytest.mark.parametrize("retention_interval", [None, 0])
@pytest.mark.parametrize("is_final_chunk", [True, False])
def test_mid_block_resume_never_publishes_a_false_boundary(
    source,
    chunk_end,
    speculative,
    retention_interval,
    is_final_chunk,
):
    """State@96 must never be published as state@128, including PD, MTP and chunks."""
    manager = _manager(speculative=speculative)
    manager.coordinator.retention_interval = retention_interval
    if source == "local":
        owner = _request("owner", list(range(100)))
        assert manager.allocate_slots(owner, 100) is not None
        # Drain the detached state before freeing the request, as the scheduler does.
        _, retained = manager.take_mamba_prefill_checkpoints()
        manager.block_pool.free_blocks(retained)
        manager.free(owner)
        manager.new_step_starts()
    manager.take_boundary_state_offloads()

    prompt_len = chunk_end if is_final_chunk else 300
    request = _request("resume", list(range(prompt_len)))
    computed, hit, _ = manager.get_computed_blocks(request)
    request.shared_prefix_boundary = 128
    external = 96 if source == "external" else 0
    assert hit + external == 96
    assert (
        manager.allocate_slots(
            request,
            chunk_end - 96,
            hit,
            computed,
            num_external_computed_tokens=external,
        )
        is not None
    )

    mamba = manager.coordinator.single_type_managers[1]
    resumed = manager.get_blocks(request.request_id).blocks[1][1]
    assert resumed.block_hash_num_tokens != 128
    at_boundary = manager.block_pool.get_cached_block(request.block_hashes[7], [1])
    offloads = manager.take_boundary_state_offloads().get(request.request_id, [])
    assert (1, resumed.block_id, 128) not in offloads

    pending, retained = manager.take_mamba_prefill_checkpoints()
    # Dense retention may legitimately publish an intermediate 128-token
    # checkpoint. It must be the detached output, never the 96-token input.
    expected_boundary = not is_final_chunk and retention_interval is None and chunk_end < 193
    if expected_boundary:
        assert at_boundary is not None and len(at_boundary) == 1
        assert pending[1][request.request_id] == (32, at_boundary[0].block_id)
        assert at_boundary[0].block_id != resumed.block_id
    else:
        assert at_boundary is None
    if is_final_chunk:
        offset, block_id = pending[1][request.request_id]
        assert offset == (chunk_end - 1) // 16 * 16 - 96
        assert block_id != resumed.block_id
        assert len(retained) == 1 and retained[0].block_id == block_id
        assert retained[0].block_hash_num_tokens == offset + 96
    for block in retained:
        assert block.block_id != resumed.block_id
    manager.block_pool.free_blocks(retained)

    manager.free(request)
    manager.new_step_starts()

    probe = _request("probe", list(range(128)) + [999] * 16)
    expected_hit = 128 if expected_boundary else (96 if source == "local" else 0)
    assert manager.get_computed_blocks(probe)[1] == expected_hit
    assert all(
        request.request_id not in state
        for state in (
            mamba._mid_block_states,
            mamba._pending_prefill_checkpoints,
        )
    )


@pytest.mark.parametrize("published_tokens", [192, 193, 195])
def test_mtp_publishes_the_slot_reserved_at_allocation(published_tokens):
    manager = _manager(speculative=3, mamba_groups=2)
    request = _request("mtp", list(range(192)))
    assert manager.allocate_slots(request, 192, delay_cache_blocks=False) is not None
    for mamba in manager.coordinator.single_type_managers[1:]:
        offset, block = mamba._pending_prefill_checkpoints[request.request_id]
        assert offset == 176 and block not in mamba.req_to_blocks[request.request_id]
    # Publication count may include speculative tokens across a block edge.
    manager.cache_blocks(request, published_tokens)
    for mamba in manager.coordinator.single_type_managers[1:]:
        blocks = mamba.req_to_blocks[request.request_id]
        assert all(b.block_hash_num_tokens != 176 for b in blocks)
        assert mamba._pending_prefill_checkpoints[request.request_id][1].block_hash_num_tokens == 176


def test_pending_external_read_does_not_publish_a_checkpoint():
    manager = _manager(speculative=3)
    req = _request("waiting", list(range(192)))
    assert manager.allocate_slots(req, 192, delay_cache_blocks=True) is not None
    assert manager.take_mamba_prefill_checkpoints() == ({}, [])


def test_admission_probe_does_not_replace_a_pending_checkpoint():
    manager = _manager(speculative=3)
    request = _request("probe", list(range(150)))
    assert manager.allocate_slots(request, 150, delay_cache_blocks=False) is not None
    mamba = manager.coordinator.single_type_managers[1]
    before = dict(mamba._pending_prefill_checkpoints)
    assert before[request.request_id][0] == 144
    mamba.get_num_blocks_to_allocate(
        request.request_id,
        233,
        [],
        150,
        0,
        230,
        apply_admission_cap=True,
        prefill_end=230,
    )
    assert before == mamba._pending_prefill_checkpoints


@pytest.mark.parametrize(
    ("start", "end", "position", "alignment", "expected"),
    [
        (96, 150, 144, 16, True),
        (96, 192, 176, 16, True),
        (96, 230, 224, 16, True),
        (128, 150, 144, 16, True),
        (0, 63, 48, 16, True),
        (97, 150, 144, 16, False),
        (96, 150, 144, None, False),
        (96, 150, 150, 16, False),
        (96, 150, 145, 16, False),
    ],
)
def test_checkpoint_validation_and_core_consumer_sync(
    start, end, position, alignment, expected
):
    from vllm.v1.core import single_type_kv_cache_manager as core_ckpt
    from vllm.v1.kv_cache_interface import is_mamba_prefill_checkpoint_valid

    assert (
        is_mamba_prefill_checkpoint_valid(start, end, position, 16, alignment)
        is expected
    )
    assert (
        core_ckpt.is_mamba_prefill_checkpoint_valid(
            start, end, position, 16, alignment
        )
        is expected
    )


@pytest.mark.parametrize(
    ("budget", "capable", "expected"),
    [(38400, True, 35264), (41600, True, 38863), (38400, False, 64)],
)
def test_long_resume_preserves_budget_and_required_boundaries(
    budget, capable, expected
):
    scheduler = SimpleNamespace(
        cache_config=SimpleNamespace(block_size=3200),
        hash_block_size=64,
        mamba_has_prefill_checkpoint_blocks=capable,
        mamba_prefill_checkpoint_alignment=64 if capable else None,
        use_eagle_block_drop=True,
        mamba_partial_cache_hit=True,
        mamba_shared_prefix_checkpoint=False,
        num_hash_lookahead_tokens=0,
        max_num_scheduled_tokens=budget,
        scheduler_config=SimpleNamespace(long_prefill_token_threshold=0),
    )
    request = SimpleNamespace(
        request_id="long",
        num_computed_tokens=211136,
        num_prompt_tokens=249999,
        num_tokens=249999,
        shared_prefix_boundary=0,
    )
    result = Scheduler._mamba_block_aligned_split(
        scheduler, request, min(budget, 38863)
    )
    assert result == expected
    assert result <= budget


def test_checkpoint_manager_preserves_upstream_implementation():
    from vllm.v1.core.single_type_kv_cache_manager import MambaManager

    assert MambaManager.prepare_prefill_checkpoint.__module__ == MambaManager.__module__
    assert not cache_fix.apply_scheduler()


def test_scheduler_adapter_rejects_an_unknown_stop_condition():
    class ChangedScheduler:
        def _mamba_block_aligned_split(
            self, request, num_new_tokens,
            num_new_local_computed_tokens=0, num_external_computed_tokens=0,
        ):
            return num_new_tokens

    module = ModuleType(cache_fix.SCHEDULER_MODULE)
    module.Scheduler = ChangedScheduler
    with pytest.raises(cache_fix.MambaCheckpointCompatibilityError, match="one resumed-block stop"):
        cache_fix.apply_scheduler(module)


def _uniform_128_manager(num_blocks: int, speculative: int = 0):
    specs = [
        FullAttentionManager.layer_config(AttentionSpec(
            block_size=128, num_kv_heads=1, head_size=1, dtype=torch.float32
        )),
        MambaManager.layer_config(MambaSpec(
            block_size=128,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
        ), enable_prefix_caching=True,
            num_speculative_blocks=speculative,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=64,
        ),
    ]
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup.from_layers({f"layer{i}": spec}) for i, spec in enumerate(specs)
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
        enable_mamba_shared_prefix_checkpoint=True,
        scheduler_block_size=128,
        hash_block_size=64,
    )


def _request_64(name: str, tokens: list[int]) -> Request:
    return Request(
        request_id=name,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=17),
        pooling_params=None,
        block_hasher=get_request_block_hasher(64, sha256),
    )


def test_sync_external_prefix_cross_block_reserves_initial_and_running_blocks():
    """Exact P1 regression: sync external partial-prefix crossing physical block.

    FA/Mamba block_size=128, hash/alignment=64, retention_interval=0,
    external_hit=64, prompt=1000, chunk_new=192 (end=256).
    Needs 2 FA blocks + 2 Mamba blocks (external initial state + running state) = 4.
    With 3 free blocks, allocate_slots must cleanly return None (not ValueError).
    With 4 free blocks, allocate_slots must succeed with 0 free blocks remaining.
    """
    # Note: KVCacheConfig reserves 1 null block out of num_blocks, so
    # num_blocks=4 gives 3 free blocks, and num_blocks=5 gives 4 free blocks.
    mgr_3free = _uniform_128_manager(num_blocks=4, speculative=0)
    mgr_3free.coordinator.retention_interval = 0
    assert mgr_3free.block_pool.get_num_free_blocks() == 3
    req = _request_64("ext-3free", list(range(1000)))
    assert (
        mgr_3free.allocate_slots(
            req,
            num_new_tokens=192,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
        )
        is None
    )
    assert mgr_3free.block_pool.get_num_free_blocks() == 3

    mgr_4free = _uniform_128_manager(num_blocks=5, speculative=0)
    mgr_4free.coordinator.retention_interval = 0
    assert mgr_4free.block_pool.get_num_free_blocks() == 4
    req4 = _request_64("ext-4free", list(range(1000)))
    assert (
        mgr_4free.allocate_slots(
            req4,
            num_new_tokens=192,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
        )
        is not None
    )
    assert mgr_4free.block_pool.get_num_free_blocks() == 0

    # Async external load (num_new_tokens=0) stays in block 0: needs 1 FA + 1 Mamba = 2.
    mgr_async = _uniform_128_manager(num_blocks=3, speculative=0)
    mgr_async.coordinator.retention_interval = 0
    assert mgr_async.block_pool.get_num_free_blocks() == 2
    req_async = _request_64("ext-async", list(range(1000)))
    assert (
        mgr_async.allocate_slots(
            req_async,
            num_new_tokens=0,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
            delay_cache_blocks=False,
        )
        is not None
    )
    assert mgr_async.block_pool.get_num_free_blocks() == 0

    # With speculative=3: needs 2 FA + (1 external + 1 running + 3 spec) Mamba = 7.
    mgr_spec6 = _uniform_128_manager(num_blocks=7, speculative=3)
    mgr_spec6.coordinator.retention_interval = 0
    assert mgr_spec6.block_pool.get_num_free_blocks() == 6
    assert (
        mgr_spec6.allocate_slots(
            _request_64("ext-spec6", list(range(1000))),
            num_new_tokens=192,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
        )
        is None
    )
    mgr_spec7 = _uniform_128_manager(num_blocks=8, speculative=3)
    mgr_spec7.coordinator.retention_interval = 0
    assert mgr_spec7.block_pool.get_num_free_blocks() == 7
    assert (
        mgr_spec7.allocate_slots(
            _request_64("ext-spec7", list(range(1000))),
            num_new_tokens=192,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
        )
        is not None
    )
    assert mgr_spec7.block_pool.get_num_free_blocks() == 0


@pytest.mark.parametrize("local_tokens", [0, 128])
@pytest.mark.parametrize("free_blocks", [4, 5, 6])
@pytest.mark.parametrize("full_sequence_must_fit", [False, True])
def test_sync_external_prefix_detached_checkpoint_admission(
    local_tokens, free_blocks, full_sequence_must_fit
):
    manager = _uniform_128_manager(num_blocks=free_blocks + 1)
    if local_tokens:
        owner = _request_64("owner", list(range(129)))
        assert manager.allocate_slots(owner, 129) is not None
        # Drain the detached state before freeing the request, as the scheduler does.
        _, retained = manager.take_mamba_prefill_checkpoints()
        manager.block_pool.free_blocks(retained)
        manager.free(owner)
        manager.new_step_starts()

    request = _request_64("resume", list(range(320)))
    computed, hit, _ = manager.get_computed_blocks(request)
    assert hit == local_tokens
    assert manager.block_pool.get_num_free_blocks() == free_blocks
    result = manager.allocate_slots(
        request,
        num_new_tokens=128,
        num_new_computed_tokens=hit,
        new_computed_blocks=computed,
        num_external_computed_tokens=192 - hit,
        full_sequence_must_fit=full_sequence_must_fit,
    )
    # Three FA blocks, two Mamba states and an independently held checkpoint.
    if free_blocks < 6:
        assert result is None
        assert manager.block_pool.get_num_free_blocks() == free_blocks
    else:
        assert result is not None
        assert manager.block_pool.get_num_free_blocks() == 0
        mamba = manager.coordinator.single_type_managers[1]
        offset, block = mamba._pending_prefill_checkpoints[request.request_id]
        assert offset == 64 and block.block_hash_num_tokens == 256


@pytest.mark.parametrize("total_tokens, expected", [(128, 4), (192, 3)])
def test_mixed_prefix_only_reserves_cow_for_a_touched_partial_hit(total_tokens, expected):
    # Both spans include a separately allocated checkpoint. Only the first
    # also needs copy-on-write for the partially cached input block.
    manager = _uniform_128_manager(num_blocks=8)
    mamba = manager.coordinator.single_type_managers[1]
    partial = SimpleNamespace(block_hash=None, ref_cnt=0, is_null=False)
    for probe in (True, False):
        assert mamba.get_num_blocks_to_allocate(
            request_id="partial",
            num_tokens=320,
            new_computed_blocks=[partial],
            total_computed_tokens=total_tokens,
            num_local_computed_tokens=64,
            num_tokens_main_model=320,
            apply_admission_cap=probe,
            prefill_end=320,
        ) == expected


def test_sync_external_prefix_distinct_checkpoint_column():
    # Distinct columns: external hit 64 (block 0) -> 384 (block 2) with
    # checkpoint at 320 (column 1) needs 3 FA + 3 Mamba = 6 blocks.
    mgr_sep5 = _uniform_128_manager(num_blocks=6, speculative=0)
    assert (
        mgr_sep5.allocate_slots(
            _request_64("ext-64-384-tight", list(range(384))),
            num_new_tokens=320,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
            full_sequence_must_fit=True,
        )
        is None
    )
    mgr_sep6 = _uniform_128_manager(num_blocks=7, speculative=0)
    assert (
        mgr_sep6.allocate_slots(
            _request_64("ext-64-384-ok", list(range(384))),
            num_new_tokens=320,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_external_computed_tokens=64,
            full_sequence_must_fit=True,
        )
        is not None
    )
    assert mgr_sep6.block_pool.get_num_free_blocks() == 0
