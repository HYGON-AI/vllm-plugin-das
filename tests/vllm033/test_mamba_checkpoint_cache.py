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
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)
from vllm.v1.request import Request

from hcu_vllm_das import mamba_checkpoint_cache as cache_fix


@pytest.fixture(autouse=True)
def _activate_contract():
    cache_fix.apply_all()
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
        FullAttentionSpec(
            block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
        )
    ]
    specs.extend(
        MambaSpec(
            block_size=64,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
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
            KVCacheGroupSpec([f"layer{i}"], spec) for i, spec in enumerate(specs)
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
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
    assert manager.block_pool.get_cached_block(request.block_hashes[7], [1]) is None
    offloads = manager.take_boundary_state_offloads().get(request.request_id, [])
    assert (1, resumed.block_id, 128) not in offloads

    if is_final_chunk:
        position, index = mamba._checkpoints[request.request_id]
        checkpoint = manager.get_blocks(request.request_id).blocks[1][index]
        assert checkpoint.block_hash_num_tokens == position
    elif request.request_id in mamba._checkpoints:
        # Under dense retention (retention_interval=None), Core checks
        # prefill_end=0 and may reserve a transient checkpoint; verify its
        # slot is never falsely cached at a full-block boundary either.
        position, index = mamba._checkpoints[request.request_id]
        checkpoint = manager.get_blocks(request.request_id).blocks[1][index]
        assert checkpoint.block_hash_num_tokens in (None, position)

    manager.free(request)
    manager.new_step_starts()

    probe = _request("probe", list(range(128)) + [999] * 16)
    assert manager.get_computed_blocks(probe)[1] == (96 if source == "local" else 0)
    assert all(
        request.request_id not in state
        for state in (
            mamba._mid_block_states,
            mamba._req_chunk_ranges,
            mamba._checkpoints,
        )
    )


@pytest.mark.parametrize("published_tokens", [192, 193, 195])
def test_mtp_publishes_the_slot_reserved_at_allocation(published_tokens):
    manager = _manager(speculative=3, mamba_groups=2)
    request = _request("mtp", list(range(192)))
    assert manager.allocate_slots(request, 192, delay_cache_blocks=True) is not None
    for mamba in manager.coordinator.single_type_managers[1:]:
        assert mamba._checkpoints[request.request_id] == (176, 1)
    # Publication count may include speculative tokens across a block edge.
    manager.cache_blocks(request, published_tokens)
    for mamba in manager.coordinator.single_type_managers[1:]:
        blocks = mamba.req_to_blocks[request.request_id]
        assert blocks[1].block_hash_num_tokens == 176
        assert blocks[2].block_hash_num_tokens != 176


def test_admission_probe_does_not_replace_a_pending_checkpoint():
    manager = _manager(speculative=3)
    request = _request("probe", list(range(150)))
    assert manager.allocate_slots(request, 150, delay_cache_blocks=True) is not None
    mamba = manager.coordinator.single_type_managers[1]
    before = [dict(mamba._checkpoints), dict(mamba._req_chunk_ranges)]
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
    assert before == [mamba._checkpoints, mamba._req_chunk_ranges]


@pytest.mark.parametrize(
    ("start", "end", "position", "alignment", "expected"),
    [
        (96, 150, 144, 16, True),
        (96, 192, 176, 16, True),
        (96, 230, 224, 16, True),
        # Short-tail and single-block positions are valid independently of
        # legacy in-table column layout; physical safety is enforced by
        # MambaManager._needs_internal_checkpoint and legacy fallback.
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
    from vllm.model_executor.layers.mamba import checkpoint as core_ckpt
    from vllm.v1.kv_cache_interface import is_mamba_prefill_checkpoint_valid

    assert (
        is_mamba_prefill_checkpoint_valid(start, end, position, 16, 64, alignment)
        is expected
    )
    assert (
        core_ckpt.is_mamba_prefill_checkpoint_valid(
            start, end, position, 16, 64, alignment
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


def test_adapters_are_idempotent():
    assert cache_fix.apply_all() == (False, False, False)


def test_scheduler_adapter_rejects_an_unknown_stop_condition():
    class ChangedScheduler:
        def _mamba_block_aligned_split(
            self,
            request,
            num_new_tokens,
            num_new_local_computed_tokens=0,
            num_external_computed_tokens=0,
        ):
            return num_new_tokens

        def _update_after_schedule(self, scheduler_output):
            return None

    module = ModuleType(cache_fix.SCHEDULER_MODULE)
    module.Scheduler = ChangedScheduler
    with pytest.raises(
        cache_fix.MambaCheckpointCompatibilityError, match="one resumed-block stop"
    ):
        cache_fix.apply_scheduler(module)


def test_short_tail_allocates_independent_checkpoint_and_exports_via_builder(monkeypatch):
    """Short tail [128, 150) with block_size=64 uses an independent slot at 144."""
    from vllm.model_executor.layers.mamba import checkpoint as core_ckpt
    from vllm.utils import torch_utils
    from vllm.v1.attention.backend import CommonAttentionMetadata

    from hcu_vllm_das import mamba_checkpoint_step as step_mod

    def unexpected_h2d(*args, **kwargs):
        pytest.fail("CPU checkpoint metadata must not require pinned memory or H2D")

    monkeypatch.setattr(torch_utils, "async_tensor_h2d", unexpected_h2d)
    step_mod.apply_checkpoint_builder()

    # Legacy compute_mamba_prefill_checkpoints declines [128, 150) without explicit target
    legacy_offsets, legacy_cols = core_ckpt.compute_mamba_prefill_checkpoints(
        seq_lens=[150],
        query_lens=[22],
        hash_block_size=16,
        mamba_block_size=64,
        checkpoint_alignment=16,
        drop_eagle_block=False,
        cache_hit_alignment_tokens=16,
    )
    assert legacy_offsets == [0]
    assert legacy_cols == [-1]

    manager = _manager(speculative=3, mamba_groups=2)
    # Seed prefix cache at 128 tokens (2 full blocks of 64)
    owner = _request("owner-128", list(range(128)))
    assert manager.allocate_slots(owner, 128) is not None
    manager.free(owner)
    manager.new_step_starts()
    manager.take_boundary_state_offloads()

    # Short-tail request resumes at 128 and runs to 150 -> checkpoint at 144
    req = _request("short-tail", list(range(150)))
    computed, hit, _ = manager.get_computed_blocks(req)
    assert hit == 128
    free_before = manager.block_pool.get_num_free_blocks()
    assert manager.allocate_slots(req, 22, hit, computed) is not None

    mamba1, mamba2 = manager.coordinator.single_type_managers[1:]
    assert req.request_id not in mamba1._checkpoints
    assert req.request_id in mamba1._hcu_checkpoint_targets
    assert req.request_id in mamba2._hcu_checkpoint_targets
    blk1, s1, e1, pos1 = mamba1._hcu_checkpoint_targets[req.request_id]
    blk2, s2, e2, pos2 = mamba2._hcu_checkpoint_targets[req.request_id]
    assert (s1, e1, pos1) == (128, 150, 144)
    assert (s2, e2, pos2) == (128, 150, 144)
    assert blk1.block_id != blk2.block_id
    # Both independent blocks were published at exact position 144 and offered for offload
    assert blk1.block_hash_num_tokens == 144
    assert blk2.block_hash_num_tokens == 144
    offloads = manager.take_boundary_state_offloads().get(req.request_id, [])
    assert (1, blk1.block_id, 144) in offloads
    assert (2, blk2.block_id, 144) in offloads

    # Collect physical targets onto scheduler_output and verify builder + regather
    sched_out = SimpleNamespace(num_scheduled_tokens={req.request_id: 22})
    step_mod.collect_checkpoint_targets(
        sched_out,
        manager.kv_cache_config,
        manager.coordinator.single_type_managers,
    )
    vllm_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            hash_block_size=16,
            cache_hit_alignment_tokens=16,
        ),
        speculative_config=None,
        num_hash_lookahead_tokens=0,
    )
    builder = core_ckpt.MambaPrefillCheckpointBuilder(
        vllm_cfg, mamba1.kv_cache_spec
    )
    common = CommonAttentionMetadata(
        query_start_loc=torch.tensor([0, 22], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 22], dtype=torch.int32),
        seq_lens=torch.tensor([150], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([150], dtype=torch.int32),
        num_reqs=1,
        num_actual_tokens=22,
        max_query_len=22,
        max_seq_len=150,
        block_table_tensor=torch.tensor([[1, 2, 3, 4]], dtype=torch.int32),
        slot_mapping=torch.zeros(22, dtype=torch.int64),
    )
    with step_mod.checkpoint_step_scope(sched_out):
        step_mod.bind_checkpoint_requests([req.request_id])
        with step_mod.checkpoint_layers_scope(["layer1"]):
            meta1 = builder.build(common, [0])
        assert meta1 is not None
        assert meta1.offsets == [16]
        assert meta1.state_indices.tolist() == [blk1.block_id]
        # Second Mamba group reusing metadata via regather gets its own physical slot
        with step_mod.checkpoint_layers_scope(["layer2"]):
            meta2 = meta1.regather_state_indices(
                torch.tensor([[10, 20, 30, 40]], dtype=torch.int32)
            )
        assert meta2.state_indices.tolist() == [blk2.block_id]

    # Free releases independent checkpoint blocks back to pool while preserving hash
    manager.free(req)
    manager.new_step_starts()
    assert req.request_id not in mamba1._hcu_checkpoint_targets
    assert req.request_id not in mamba1._hcu_checkpoint_blocks
    assert manager.block_pool.get_num_free_blocks() == free_before

    # Next request sharing the 144-token prefix hits the cached independent block!
    follower = _request("follower", list(range(144)) + [777] * 16)
    _, hit2, _ = manager.get_computed_blocks(follower)
    assert hit2 == 144


def test_mtp_intermediate_scratch_columns_excluded_from_full_block_cache():
    """Columns strictly between start_idx and last_idx are never published as full blocks."""
    manager = _manager(speculative=3)
    req = _request("mtp-chunked", list(range(256)))
    # First chunk: [0, 64) allocates column 0 + 3 speculative scratch blocks at cols 1, 2, 3
    assert manager.allocate_slots(req, 64) is not None
    req.num_computed_tokens = 64
    # Second chunk: [64, 256) skips col 1 & 2 (writes only final state at col 3 and checkpoint at col 2)
    assert manager.allocate_slots(req, 192) is not None
    mamba = manager.coordinator.single_type_managers[1]
    # Col 1 was never materialized by a kernel even if a scratch block sat there
    assert 1 in mamba._mid_block_states[req.request_id]
    assert manager.block_pool.get_cached_block(req.block_hashes[7], [1]) is None
    # Final full block col 3 (256) IS cleared from _mid_block_states
    assert 3 not in mamba._mid_block_states[req.request_id]


def test_scheduler_schedule_stays_inspectable_for_prefill_delayer():
    import inspect

    assert Scheduler.schedule.__closure__ is None
    assert inspect.getsource(Scheduler.schedule)


def test_checkpoint_builder_handles_mixed_decode_and_prefill_request_rows():
    """Prefill rows after decode rows (row != i) must index all_query_lens[row]."""
    from types import SimpleNamespace
    import torch
    from vllm.model_executor.layers.mamba.checkpoint import (
        MambaPrefillCheckpointBuilder,
    )
    from hcu_vllm_das import mamba_checkpoint_step as step

    step.apply_checkpoint_builder()

    vllm_config = SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            hash_block_size=16,
            cache_hit_alignment_tokens=16,
        ),
        num_hash_lookahead_tokens=0,
        speculative_config=None,
    )
    kv_spec = SimpleNamespace(
        block_size=64,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=16,
    )
    builder = MambaPrefillCheckpointBuilder(vllm_config, kv_spec)
    # 2 decode rows (len 1 each) followed by 1 prefill row (row=2, start=0, end=80, pos=64).
    common = SimpleNamespace(
        query_start_loc_cpu=torch.tensor([0, 1, 2, 82], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 1, 2, 82], dtype=torch.int32),
        seq_lens_cpu_upper_bound=torch.tensor([10, 20, 80], dtype=torch.int32),
        block_table_tensor=torch.tensor([[1, 2, 0], [3, 4, 0], [5, 6, 0]], dtype=torch.int32),
    )
    sched_out = SimpleNamespace()
    setattr(
        sched_out,
        step.TARGETS_ATTRIBUTE,
        {"gdn.0": {"req-prefill": (99, 0, 80, 64)}},
    )
    with step.checkpoint_step_scope(sched_out):
        step.bind_checkpoint_requests(["req-dec0", "req-dec1", "req-prefill"])
        with step.checkpoint_layers_scope(("gdn.0",)):
            meta = builder.build(common, [2])
    assert meta is not None
    assert meta.checkpoint_offsets.tolist() == [64]
    assert meta.state_indices.tolist() == [99]


def _uniform_128_manager(num_blocks: int, speculative: int = 0):
    specs = [
        FullAttentionSpec(
            block_size=128, num_kv_heads=1, head_size=1, dtype=torch.float32
        ),
        MambaSpec(
            block_size=128,
            shapes=((1, 1),),
            dtypes=(torch.float32,),
            mamba_cache_mode="align",
            num_speculative_blocks=speculative,
            num_prefill_checkpoint_blocks=1,
            prefill_checkpoint_alignment=64,
        ),
    ]
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec([f"layer{i}"], spec) for i, spec in enumerate(specs)
        ],
    )
    return KVCacheManager(
        config,
        max_model_len=8192,
        enable_caching=True,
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
            delay_cache_blocks=True,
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
@pytest.mark.parametrize("free_blocks", [4, 5])
@pytest.mark.parametrize("full_sequence_must_fit", [False, True])
def test_sync_external_prefix_reused_checkpoint_column_no_overcount(
    local_tokens, free_blocks, full_sequence_must_fit
):
    manager = _uniform_128_manager(num_blocks=free_blocks + 1)
    if local_tokens:
        owner = _request_64("owner", list(range(129)))
        assert manager.allocate_slots(owner, 129) is not None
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
    if free_blocks == 4:
        assert result is None
        assert manager.block_pool.get_num_free_blocks() == free_blocks
    else:
        assert result is not None
        assert manager.block_pool.get_num_free_blocks() == 0
        mamba = manager.coordinator.single_type_managers[1]
        assert mamba._checkpoints[request.request_id] == (256, 1)


@pytest.mark.parametrize("total_tokens, expected", [(128, 4), (192, 2)])
def test_mixed_prefix_only_reserves_cow_for_a_touched_partial_hit(total_tokens, expected):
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


def test_mixed_decode_and_short_tail_prefill_checkpoint_builder(caplog):
    import logging
    from vllm.model_executor.layers.mamba import checkpoint as ckpt_mod
    from hcu_vllm_das import mamba_checkpoint_step as step

    step.apply_checkpoint_builder()

    kv_spec = SimpleNamespace(
        block_size=512,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=32,
    )
    vllm_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            hash_block_size=32,
            cache_hit_alignment_tokens=32,
        ),
        num_hash_lookahead_tokens=0,
        speculative_config=None,
    )
    builder = ckpt_mod.MambaPrefillCheckpointBuilder(vllm_cfg, kv_spec)
    # Row 0 is MTP decode (query_len=4), row 1 is short-tail prefill [512, 602)
    # (query_len=90). request_rows only includes prefill row [1].
    m = SimpleNamespace(
        seq_lens_cpu_upper_bound=torch.tensor([120, 602], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4, 94], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4, 94], dtype=torch.int32),
        block_table_tensor=torch.tensor([[1, 2], [3, 4]], dtype=torch.int32),
    )
    sched_out = SimpleNamespace()
    setattr(
        sched_out,
        step.TARGETS_ATTRIBUTE,
        {"gdn.0": {"req-prefill": (77, 512, 602, 576)}},
    )
    with (
        caplog.at_level(logging.DEBUG, logger="vllm.hcu_vllm_das.mamba_checkpoint_step"),
        step.checkpoint_step_scope(sched_out, ["req-decode", "req-prefill"]),
        step.checkpoint_layers_scope(["gdn.0"]),
    ):
        meta = builder.build(m, request_rows=[1])

    assert meta is not None
    assert meta.offsets == [64]
    assert meta.state_indices.tolist() == [77]


def test_mrv1_worker_patches_bind_independent_checkpoint_target():
    from vllm.model_executor.layers.mamba import checkpoint as ckpt_mod
    from vllm.v1.worker import gpu_model_runner as mrv1_mod
    from hcu_vllm_das import mamba_checkpoint_step as step

    step.apply_worker_patches()
    assert getattr(
        mrv1_mod.GPUModelRunner, "_hcu_mamba_checkpoint_runner_v1_applied", False
    )

    kv_spec = SimpleNamespace(
        block_size=512,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=32,
    )
    vllm_cfg = SimpleNamespace(
        cache_config=SimpleNamespace(
            mamba_cache_mode="align",
            hash_block_size=32,
            cache_hit_alignment_tokens=32,
        ),
        num_hash_lookahead_tokens=0,
        speculative_config=None,
    )
    builder = ckpt_mod.MambaPrefillCheckpointBuilder(vllm_cfg, kv_spec)
    m = SimpleNamespace(
        seq_lens_cpu_upper_bound=torch.tensor([602], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 90], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 90], dtype=torch.int32),
        block_table_tensor=torch.tensor([[3, 4]], dtype=torch.int32),
    )
    captured = {}

    class _FakeMRV1Runner:
        def __init__(self):
            self.input_batch = SimpleNamespace(req_ids=[])

        def execute_model(self, scheduler_output, *args, **kwargs):
            self.input_batch.req_ids = ["req-short-tail"]
            with step.checkpoint_layers_scope(["gdn.0"]):
                captured["meta"] = builder.build(m, request_rows=[0])
            return "ok"

    fake_mod = SimpleNamespace(GPUModelRunner=_FakeMRV1Runner)
    assert step.apply_model_runner_v1(fake_mod) is True
    assert step.apply_model_runner_v1(fake_mod) is False

    sched_out = SimpleNamespace()
    setattr(
        sched_out,
        step.TARGETS_ATTRIBUTE,
        {"gdn.0": {"req-short-tail": (91, 512, 602, 576)}},
    )
    runner = _FakeMRV1Runner()
    assert runner.execute_model(sched_out) == "ok"
    assert captured["meta"] is not None
    assert captured["meta"].offsets == [64]
    assert captured["meta"].state_indices.tolist() == [91]


def test_discarded_independent_checkpoint_blocks_freed_during_long_prefill():
    # 4096-token prompt, chunk 256, retention 512, Mamba block_size=512.
    # 15 of 16 independent checkpoint blocks are discarded (not retained); they
    # must be released once their chunk finishes instead of pinned until request end.
    mamba_spec = MambaSpec(
        shapes=((2, 4), (2, 4)),
        dtypes=(torch.float32, torch.float32),
        block_size=512,
        mamba_cache_mode="align",
        num_speculative_blocks=0,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    fa_spec = FullAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=16,
        dtype=torch.float32,
    )
    cfg = KVCacheConfig(
        num_blocks=200,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["attn.0"], fa_spec),
            KVCacheGroupSpec(["mamba.0"], mamba_spec),
        ],
    )
    mgr = KVCacheManager(
        cfg,
        max_model_len=8192,
        enable_caching=True,
        scheduler_block_size=512,
        hash_block_size=64,
    )
    mgr.coordinator.retention_interval = 512
    mamba_mgr = mgr.coordinator.single_type_managers[1]
    req = _request_64("long-prefill-4096", list(range(4096)))

    peak_held_discarded = 0
    for chunk_idx in range(16):
        # Async-safety check: while previous chunk is still in-flight, its
        # discarded block must NOT be freed prematurely.
        if chunk_idx > 0:
            req.num_in_flight_tokens = 256
            mgr.remove_skipped_blocks(
                req.request_id,
                processed_computed_tokens=req.num_computed_tokens - req.num_in_flight_tokens,
                num_prompt_tokens=req.num_prompt_tokens,
            )
            assert len(mamba_mgr._hcu_discarded_checkpoint_blocks.get(req.request_id, ())) >= 1
            req.num_in_flight_tokens = 0

        blocks = mgr.allocate_slots(req, num_new_tokens=256)
        assert blocks is not None
        req.num_computed_tokens += 256
        held_discarded = len(
            mamba_mgr._hcu_discarded_checkpoint_blocks.get(req.request_id, ())
        )
        peak_held_discarded = max(peak_held_discarded, held_discarded)

    # At most 1 in-flight discarded independent block is held at any time,
    # never all 15 accumulated until request completion.
    assert peak_held_discarded <= 1
    assert len(mamba_mgr._hcu_checkpoint_blocks.get(req.request_id, ())) <= 2

    mgr.free(req)
    assert req.request_id not in mamba_mgr._hcu_checkpoint_blocks
    assert req.request_id not in mamba_mgr._hcu_discarded_checkpoint_blocks
