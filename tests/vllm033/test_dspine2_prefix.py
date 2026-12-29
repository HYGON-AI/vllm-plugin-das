# SPDX-License-Identifier: Apache-2.0
"""Exercise Core's cache/CoW and chunk splitter without model weights."""

from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.dspine2 import ARCH, prefix
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_manager import KVCacheManager, Request
from vllm.v1.core.kv_cache_utils import init_none_hash, get_request_block_hasher
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    MambaSpec,
)

PAGE, UNIT = 2208, 32


def engine(
    role="kv_producer",
    enabled=True,
    arch=ARCH,
    page=PAGE,
    alignment=None,
    retention=None,
):
    init_none_hash(sha256)
    groups = [
        KVCacheGroupSpec(
            ["kv"],
            FullAttentionSpec(
                block_size=page, num_kv_heads=1, head_size=1, dtype=torch.float32
            ),
        )
    ]
    for i, name in enumerate(("gdn", "ple"), 1):
        groups.append(
            KVCacheGroupSpec(
                [name],
                MambaSpec(
                    block_size=page,
                    shapes=((i, 1),),
                    dtypes=(torch.float32,),
                    mamba_cache_mode="align",
                    num_prefill_checkpoint_blocks=int(alignment is not None),
                    prefill_checkpoint_alignment=alignment,
                ),
            )
        )
    cache = KVCacheManager(
        KVCacheConfig(
            num_blocks=2048,
            kv_cache_tensors=[],
            kv_cache_groups=groups,
            prefix_cache_retention_interval=retention,
        ),
        max_model_len=262144,
        scheduler_block_size=page,
        hash_block_size=UNIT,
        enable_caching=True,
        use_eagle=False,
        enable_mamba_shared_prefix_checkpoint=enabled,
    )
    cfg = NS(
        cache_config=NS(
            block_size=page,
            enable_prefix_caching=True,
            enable_mamba_shared_prefix_checkpoint=enabled,
        ),
        kv_transfer_config=NS(kv_role=role, kv_connector="MooncakeConnector"),
        speculative_config=NS(
            method="dflash",
            max_num_new_slots_for_drafting=0,
            draft_model_config=NS(hf_config=NS(architectures=[arch])),
        ),
    )
    scheduler = NS(
        requests={},
        vllm_config=cfg,
        kv_cache_manager=cache,
        cache_config=cfg.cache_config,
        scheduler_config=NS(
            long_prefill_token_threshold=0, max_num_batched_tokens=10240
        ),
        num_prefill_lookahead=1,
        max_num_scheduled_tokens=10240,
        use_eagle_block_drop=False,
        num_hash_lookahead_tokens=0,
        hash_block_size=UNIT,
        mamba_has_prefill_checkpoint_blocks=alignment is not None,
        mamba_prefill_checkpoint_alignment=alignment,
        mamba_partial_cache_hit=cache.coordinator.enable_partial_hash_hits,
        mamba_shared_prefix_checkpoint=cache.mamba_shared_prefix_checkpoint,
    )
    scheduler._mamba_block_aligned_split = Scheduler._mamba_block_aligned_split.__get__(
        scheduler
    )
    prefix._configure(scheduler)
    return scheduler


def request(i, shared=51456, length=60000, salt=None):
    sp = SamplingParams(max_tokens=1)
    sp.update_from_generation_config({}, eos_token_id=100)
    return Request(
        request_id=str(i),
        prompt_token_ids=[7] * shared + [100 + i] * (length - shared),
        sampling_params=sp,
        pooling_params=None,
        block_hasher=get_request_block_hasher(UNIT, sha256),
        cache_salt=salt,
    )


def prefill(s, req):
    s.requests[req.request_id] = req
    cache = s.kv_cache_manager
    blocks, hit, req.shared_prefix_boundary = cache.get_computed_blocks(req)
    ends = []
    while req.num_computed_tokens < req.num_tokens:
        local = hit if not ends else 0
        start = req.num_computed_tokens + local
        n = Scheduler._mamba_block_aligned_split(
            s, req, min(10240, req.num_tokens - start), local, 0
        )
        assert n > 0
        assert (
            cache.allocate_slots(
                req,
                n,
                num_new_computed_tokens=local,
                new_computed_blocks=blocks if not ends else None,
                has_scheduled_reqs=False,
            )
            is not None
        )
        req.num_computed_tokens = start + n
        ends.append(start + n)
        _, kept = cache.take_kv_cache_block_copies()
        if kept:
            cache.block_pool.free_blocks(kept)
        cache.new_step_starts()
    cache.free(req)
    s.requests.pop(req.request_id)
    return hit, ends


@pytest.mark.parametrize(
    ("shared", "length"),
    [
        (51456, 60000),
        (214400, 250000),
        (4901, 7300),
        (512, 1500),
        (51469, 60000),
        (4800, 5200),
        (4800, PAGE * 3),
        (PAGE * 2, 7500),
    ],
)
def test_discover_fork_and_reuse(shared, length):
    s = engine()
    expected = shared // UNIT * UNIT
    assert s.mamba_shared_prefix_checkpoint
    assert not s.kv_cache_manager.coordinator.eagle_group_ids
    assert prefill(s, request(0, shared, length))[0] == 0
    hit, ends = prefill(s, request(1, shared, length))
    assert hit <= expected
    assert expected == hit or expected in ends
    for i in range(2, 5):
        assert prefill(s, request(i, shared, length))[0] == expected


@pytest.mark.parametrize(
    "kwargs",
    [dict(role="kv_consumer"), dict(enabled=False), dict(arch="DFlash2DraftModel")],
)
def test_disabled(kwargs):
    s = engine(**kwargs)
    assert not s.mamba_shared_prefix_checkpoint
    assert [prefill(s, request(i))[0] for i in range(4)][-1] == 50784


def test_no_cross_salt_skip_or_stale_alias():
    s = engine()
    cache = s.kv_cache_manager
    prefill(s, request(0))
    assert cache.get_computed_blocks(request(1, salt="different"))[1:] == (0, 0)
    skip = request(2)
    skip.skip_reading_prefix_cache = True
    assert cache.get_computed_blocks(skip)[1:] == (0, 0)
    assert cache.get_computed_blocks(request(3), 50100)[1] <= 50100
    assert cache.reset_prefix_cache()
    assert cache.get_computed_blocks(request(4))[1:] == (0, 0)
    assert prefill(s, request(5))[0] == 0
    prefill(s, request(6))
    assert cache.get_computed_blocks(request(7))[1] == 51456
    assert cache.reset_prefix_cache()
    assert cache.get_computed_blocks(request(8))[1:] == (0, 0)


def test_evicted_page_cannot_create_alias():
    s = engine()
    cache = s.kv_cache_manager
    owner = request(0)
    prefill(s, owner)
    pool = cache.block_pool
    # Evict only the dense page straddling the fork. Its hash hint remains.
    (page,) = pool.get_cached_block(owner.block_hashes[24 * PAGE // UNIT - 1], [0])
    pool.evict_blocks({page.block_id})
    follower = request(1)
    _, hit, junction = cache.get_computed_blocks(follower)
    assert max(hit, junction) <= 23 * PAGE
    assert pool.get_cached_block(follower.block_hashes[51456 // UNIT - 1], [0]) is None


def test_multiple_branches_do_not_overwrite_earlier_state():
    s = engine()
    for i in range(3):
        prefill(s, request(i))
    for i in range(3, 6):
        prefill(s, request(i, shared=51712))
    for i, shared in enumerate((51456, 51712, 51456), 6):
        assert prefill(s, request(i, shared=shared))[0] == shared


@pytest.mark.parametrize("unsupported", ["events", "lookahead", "eagle", "mixed"])
def test_unsupported_paths_keep_native_lookup(unsupported):
    s = engine(enabled=False)
    s.vllm_config.cache_config.enable_mamba_shared_prefix_checkpoint = True
    cache = s.kv_cache_manager
    if unsupported == "events":
        cache.enable_kv_cache_events = True
    elif unsupported == "lookahead":
        s.num_hash_lookahead_tokens = 1
    elif unsupported == "eagle":
        s.use_eagle_block_drop = True
    else:
        cache.coordinator.single_type_managers[-1].block_size *= 2
    lookup = cache.get_computed_blocks
    prefix._configure(s)
    assert not s.mamba_shared_prefix_checkpoint
    assert cache.get_computed_blocks == lookup


def test_index_drops_oldest_chain_without_touching_cached_blocks():
    s = engine()
    cache = s.kv_cache_manager
    owner = request(0)
    prefill(s, owner)
    index = prefix._PageIndex(cache.coordinator.single_type_managers[0])
    index.capacity = 1
    index.remember(owner, 0, 2 * index.width)
    assert list(index.pages) == [owner.block_hashes[index.width]]
    assert not index.extend(request(1, shared=512), 0, PAGE)
    assert cache.block_pool.get_cached_block(owner.block_hashes[index.width - 1], [0])


@pytest.mark.parametrize("retention", [None, 0])
@pytest.mark.parametrize("shared", [51456, 51424])
def test_internal_checkpoint_preserves_fork_and_prompt_tail(shared, retention):
    from hcu_vllm_das import mamba_checkpoint_cache

    mamba_checkpoint_cache.apply_all()
    s = engine(page=2304, alignment=64, retention=retention)
    for i in range(2):
        prefill(s, request(i, shared=shared))
    hit, ends = prefill(s, request(2, shared=shared))
    assert hit == shared
    if shared == 51456:
        assert ends == [60000]
    else:
        # The 8,544-token checkpoint offset misses the kernel's 64-token grid.
        assert len(ends) > 1
    assert s.kv_cache_manager.get_computed_blocks(request(2, shared=shared))[1] == 59968
    assert (
        s.kv_cache_manager.get_computed_blocks(request(3, shared=shared))[1] == shared
    )


@pytest.mark.parametrize("shared,expected", [(51456, 0), (51424, 1568), (214400, 2176)])
def test_defer_only_when_whole_suffix_can_finish(shared, expected, monkeypatch):
    from hcu_vllm_das import mamba_checkpoint_cache

    mamba_checkpoint_cache.apply_all()
    monkeypatch.setenv("DAS_DSPINE2_WHOLE_SUFFIX", "1")
    s = engine(page=2304, alignment=64, retention=0)
    length = 250000 if shared > 60000 else 60000
    req = request(3, shared, length)
    budget = 2304 - shared % 2304
    assert s._mamba_block_aligned_split(req, budget, shared, 0) == expected
    assert s._mamba_block_aligned_split(req, budget, shared, 0) == budget
    assert (
        s._mamba_block_aligned_split(request(4, shared, length), budget, 0, shared)
        == budget
    )
    if not expected:
        assert (
            s._mamba_block_aligned_split(req, length - shared, shared, 0)
            == length - shared
        )
        other = request(4, shared, length)
        other.shared_prefix_boundary = shared + 512
        assert s._mamba_block_aligned_split(other, budget, shared, 0) == 512


def test_whole_suffix_requires_opt_in_and_internal_checkpoints(monkeypatch):
    from hcu_vllm_das import mamba_checkpoint_cache

    mamba_checkpoint_cache.apply_all()
    monkeypatch.delenv("DAS_DSPINE2_WHOLE_SUFFIX", raising=False)
    s = engine(page=2304, alignment=64)
    assert s._mamba_block_aligned_split(request(5), 1536, 51456, 0) == 1536
    monkeypatch.setenv("DAS_DSPINE2_WHOLE_SUFFIX", "1")
    s = engine(page=2304, alignment=None)
    assert s._mamba_block_aligned_split(request(6), 1536, 51456, 0) == 1536
