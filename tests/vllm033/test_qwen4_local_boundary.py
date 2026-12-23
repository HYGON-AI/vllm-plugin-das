# SPDX-License-Identifier: Apache-2.0
"""Local DMTP lookahead fallback against the real Core block pool, CPU only."""

from hashlib import sha256
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_boundary as b


def test_local_gate(monkeypatch):
    from hcu_vllm_das import qwen4_dmtp

    monkeypatch.setattr(qwen4_dmtp, "_has_native_mtp_prefix", lambda sp: True)
    pc = NS(
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
        data_parallel_size=1,
    )
    config = NS(
        kv_transfer_config=None,
        speculative_config=NS(),
        parallel_config=pc,
        cache_config=NS(enable_prefix_caching=True),
        model_config=NS(hf_text_config=NS(mtp_num_hidden_layers=1)),
        use_v2_model_runner=True,
        num_hash_lookahead_tokens=1,
    )
    monkeypatch.delenv("DAS_DMTP_LOCAL_BOUNDARY", raising=False)
    assert not b.local(config)
    monkeypatch.setenv("DAS_DMTP_LOCAL_BOUNDARY", "1")
    assert b.local(config)
    for obj, name, value in (
        (config, "kv_transfer_config", object()),
        (config, "use_v2_model_runner", False),
        (config, "num_hash_lookahead_tokens", 0),
        (config.cache_config, "enable_prefix_caching", False),
        (config.model_config.hf_text_config, "mtp_num_hidden_layers", 2),
        *((pc, name, 2) for name in vars(pc)),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, name, value)
            assert not b.local(config)


@pytest.fixture
def setup(monkeypatch):
    monkeypatch.setattr(b, "_LOCAL_MIN_TOKENS", 0)
    from vllm.v1.core import kv_cache_utils as core
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.request import RequestStatus

    monkeypatch.setattr(core, "NONE_HASH", bytes(32), raising=False)
    hasher = core.get_request_block_hasher(
        64, lambda key: sha256(repr(key).encode()).digest(), 1
    )
    spec = FullAttentionSpec(
        block_size=256, num_kv_heads=2, head_size=256, dtype=torch.float8_e5m2
    )
    groups = [
        KVCacheGroupSpec([name], spec, is_eagle_group="mtp" in name)
        for name in (
            "target.attn",
            "mtp.layers.40.self_attn.attn",
            "mtp.layers.40.self_attn.indexer.compressed_key_cache",
        )
    ]
    cache = KVCacheManager(
        KVCacheConfig(64, [], groups),
        max_model_len=4096,
        scheduler_block_size=256,
        hash_block_size=64,
        num_hash_lookahead_tokens=1,
        num_prefill_lookahead=1,
    )
    b.configure_local(cache)

    def request(rid, successor=7, salt=None, last=1):
        ids = [1] * 511 + [last, successor] + [2] * 70
        req = NS(
            request_id=rid,
            all_token_ids=ids,
            prompt_token_ids=ids,
            num_tokens=len(ids),
            num_prompt_tokens=len(ids),
            num_output_tokens=0,
            num_computed_tokens=0,
            num_in_flight_tokens=0,
            status=RequestStatus.WAITING,
            block_hashes=[],
            shared_prefix_boundary=0,
            mm_features=[],
            cache_salt=salt,
            prompt_embeds=None,
            lora_request=None,
            resumable=False,
            num_preemptions=0,
            skip_reading_prefix_cache=False,
        )
        req.block_hashes = hasher(req)
        return req

    src = request("source")
    assert cache.get_computed_blocks(src)[1] == 0
    assert cache.allocate_slots(src, src.num_tokens) is not None
    src.num_output_tokens = 1
    return cache, request, src


def test_local_fork_and_replay(setup):
    cache, request, src = setup
    source = cache.get_block_ids(src.request_id)
    fork = request("fork", 9)
    hashes = fork.block_hashes.copy()
    # In-flight pages cannot yet promise a snapshot.
    assert cache.get_computed_blocks(fork)[1] < 512
    cache.free(src)
    assert cache.get_computed_blocks(fork, 511)[1] < 512
    blocks, hit, missing = cache.get_computed_blocks(fork)
    assert (hit, missing) == (512, 0)
    assert fork.block_hashes == hashes
    assert cache.allocate_slots(fork, fork.num_tokens - hit, hit, blocks) is not None
    copies, retained = cache.take_kv_cache_block_copies()
    private = cache.get_block_ids(fork.request_id)
    assert private[0][1] == source[0][1]
    assert set(copies) == {(source[g][1], private[g][1]) for g in (1, 2)}
    assert len(retained) == 4
    cache.block_pool.free_blocks(retained)
    cache.free(fork)
    replay = request("replay")
    blocks, hit, _ = cache.get_computed_blocks(replay, 512)
    assert hit == 512
    assert cache.allocate_slots(replay, 1, hit, blocks) is not None
    assert not cache.take_kv_cache_block_copies()[0]
    assert all(ids[1] == source[i][1] for i, ids in enumerate(blocks.get_block_ids()))


@pytest.mark.parametrize("state", ["completed", "aborted", "preempted", "pending"])
def test_only_completed_fork_publishes_its_own_hash(setup, state):
    cache, request, src = setup
    cache.free(src)
    fork = request("fork", 9)
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == 512
    assert cache.allocate_slots(fork, fork.num_tokens - hit, hit, blocks) is not None
    copies, retained = cache.take_kv_cache_block_copies()
    assert len(copies) == 2
    pool = cache.block_pool
    groups = [1, 2]
    original = pool.get_cached_block(src.block_hashes[7], groups)
    private = [cache.get_blocks("fork").blocks[g][1] for g in groups]
    assert pool.get_cached_block(fork.block_hashes[7], groups) is None
    if state != "pending":
        pool.free_blocks(retained)
    fork.num_output_tokens = int(state != "aborted")
    fork.num_preemptions = int(state == "preempted")
    cache.free(fork)
    if state == "pending":
        pool.free_blocks(retained)
    expected = private if state == "completed" else None
    assert pool.get_cached_block(fork.block_hashes[7], groups) == expected
    assert pool.get_cached_block(src.block_hashes[7], groups) == original


def test_local_ineligible_and_evicted(setup):
    cache, request, src = setup
    cache.free(src)
    for req in (request("salt", 9, "other"), request("tail", 9, last=8)):
        assert cache.get_computed_blocks(req)[1] < 512
    for name, value in (
        ("resumable", True),
        ("num_preemptions", 1),
        ("lora_request", object()),
        ("skip_reading_prefix_cache", True),
        ("mm_features", [object()]),
        ("prompt_embeds", object()),
    ):
        fork = request("fork", 9)
        setattr(fork, name, value)
        assert cache.get_computed_blocks(fork)[1] < 512
    assert cache.reset_prefix_cache()
    assert cache.get_computed_blocks(request("after_reset", 9))[1] == 0


@pytest.mark.parametrize(
    "shared,expected",
    [
        (124031, 121856),
        (124032, 124032),
        (124033, 124032),
        (121856, 121856),
        (121857, 121856),
    ],
)
def test_chunk_checkpoint_and_lookahead(shared, expected):
    from hcu_vllm_das import mamba_checkpoint_cache as ck
    from hcu_vllm_das import mamba_checkpoint_step as step
    from vllm.model_executor.layers.mamba import checkpoint
    from vllm.sampling_params import SamplingParams
    from vllm.utils.hashing import sha256 as core_hash
    from vllm.v1.core import kv_cache_utils as core
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import Request

    ck.apply_all()
    step.apply_checkpoint_builder()
    core.init_none_hash(core_hash)
    hasher = core.get_request_block_hasher(64, core_hash, 1)
    size, length = 2176, 131072
    attention = FullAttentionSpec(
        block_size=size, num_kv_heads=2, head_size=256, dtype=torch.float8_e5m2
    )
    recurrent = MambaSpec(
        block_size=size,
        shapes=((1, 1),),
        dtypes=(torch.float32,),
        mamba_cache_mode="align",
        num_speculative_blocks=3,
        num_prefill_checkpoint_blocks=1,
        prefill_checkpoint_alignment=64,
    )
    names = [
        "mtp.layers.40.self_attn.attn",
        "mtp.layers.40.self_attn.indexer.compressed_key_cache",
    ]
    cfg = KVCacheConfig(
        512,
        [],
        [
            KVCacheGroupSpec(names, attention, is_eagle_group=True),
            KVCacheGroupSpec(["gdn"], recurrent),
        ],
        prefix_cache_retention_interval=size,
    )
    cache = KVCacheManager(
        cfg,
        262144,
        size,
        64,
        num_hash_lookahead_tokens=1,
        num_prefill_lookahead=1,
        enable_mamba_shared_prefix_checkpoint=True,
    )
    b.configure_local(cache)

    def req(rid, tokens):
        return Request(
            rid, tokens, SamplingParams(max_tokens=8), None, block_hasher=hasher
        )

    src = req("src", [1] * length)
    assert cache.get_computed_blocks(src)[1] == 0
    for count in [6528] * 19 + [7040]:
        cache.new_step_starts()
        assert cache.allocate_slots(src, count) is not None
        src.num_computed_tokens += count
        if src.num_computed_tokens == 124032:
            out = NS(num_scheduled_tokens={"src": count})
            step.collect_checkpoint_targets(
                out, cfg, cache.coordinator.single_type_managers
            )
            config = NS(
                cache_config=NS(
                    mamba_cache_mode="align",
                    hash_block_size=64,
                    cache_hit_alignment_tokens=64,
                ),
                speculative_config=None,
                num_hash_lookahead_tokens=1,
            )
            builder = checkpoint.MambaPrefillCheckpointBuilder(config, recurrent)
            meta = NS(
                seq_lens_cpu_upper_bound=torch.tensor([124032]),
                query_start_loc_cpu=torch.tensor([0, count]),
                block_table_tensor=torch.tensor([cache.get_block_ids("src")[1]]),
                query_start_loc=torch.tensor([0, count]),
            )
            with (
                step.checkpoint_step_scope(out, ["src"]),
                step.checkpoint_layers_scope(["gdn"]),
            ):
                result = builder.build(meta, [0])
            assert result.offsets == [4352]
            page = cache.block_pool.get_cached_block(
                src.block_hashes[121856 // 64 - 1], [1]
            )[0]
            assert result.state_indices.tolist() == [page.block_id]
            assert page.block_hash_num_tokens == 121856
    src.append_output_token_ids(8)
    cache.free(src)
    cache.new_step_starts()
    fork = req("fork", [1] * shared + [2] * (length - shared))
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == expected
    assert isinstance(blocks.blocks[0], b._RepairBlocks) == (shared == expected)
    if shared == expected:
        remaining = length - hit
        first = min(6528, remaining) if remaining > 8192 else remaining
        assert cache.allocate_slots(fork, first, hit, blocks) is not None
        fork.num_computed_tokens = hit + first
        copies, retained = cache.take_kv_cache_block_copies()
        assert len(copies) == 1
        cache.block_pool.free_blocks(retained)
        if remaining > first:
            cache.new_step_starts()
            assert cache.allocate_slots(fork, remaining - first) is not None
            fork.num_computed_tokens = length
        fork.append_output_token_ids(7)
        cache.free(fork)
        cache.new_step_starts()
        again = req("again", fork.prompt_token_ids.copy())
        replay, length_hit, _ = cache.get_computed_blocks(again)
        assert length_hit == 131008
        assert not isinstance(replay.blocks[0], b._RepairBlocks)
    # Exact replay keeps the terminal 64-token checkpoint, not the previous page.
    assert cache.get_computed_blocks(req("same", [1] * length))[1] == 131008


def test_selective_worker_ignores_native_hits_and_checks_both_copies(monkeypatch):
    monkeypatch.setattr(b, "_LOCAL_MIN_TOKENS", 0)
    layer = NS(ple=None, self_attn=NS(indexer=NS(compress_ratio=4)))
    cfg = NS(
        kv_cache_groups=[
            NS(
                layer_names=["mtp.layers.40.self_attn." + suffix],
                kv_cache_spec=NS(block_size=256),
            )
            for suffix in ("attn", "indexer.compressed_key_cache")
        ]
    )
    obj = b.Boundary(cfg, NS(model=NS(model=NS(layers=[layer]))), selective=True)
    exact = NS(req_id="exact", num_computed_tokens=256, block_ids=([1], [2]))
    partial = NS(req_id="partial", num_computed_tokens=192, block_ids=([3], [4]))
    fork = NS(
        req_id="fork",
        num_computed_tokens=256,
        block_ids=([5], [6]),
        prompt_token_ids=list(range(257)),
    )
    batch = NS(
        scheduled_new_reqs=[exact, partial, fork],
        kv_cache_block_copies=[(7, 3), (8, 4), (1, 5), (2, 6)],
    )
    obj.update(batch)
    assert obj.pending == {"fork": (256, 5, 6, [253, 254, 255, 256])}
    batch.kv_cache_block_copies.pop()
    with pytest.raises(RuntimeError, match="shared MTP"):
        obj.update(batch)


def test_same_hash_reinserted_without_prefill_cannot_reuse_stale_hint(setup):
    cache, request, src = setup
    page = cache.get_blocks(src.request_id).blocks[1][1]
    tag = page.block_hash
    cache.free(src)
    # Keep the same page ID and hash value, but simulate a new hash registration.
    page.reset_hash()
    page.set_block_hash(bytes(bytearray(tag)), num_tokens=512)
    assert page.block_hash == tag and page.block_hash is not tag
    assert cache.get_computed_blocks(request("fork", 9))[1] < 512


def test_short_prompt_neither_probes_nor_publishes(setup, monkeypatch):
    cache, request, src = setup
    cache.free(src)
    monkeypatch.setattr(b, "_LOCAL_MIN_TOKENS", 65536)
    fork = request("fork", 9)
    assert cache.get_computed_blocks(fork)[1] < 512
    assert not hasattr(fork, "_das_local_hit")
    assert cache.get_computed_blocks(request("same"))[1] >= 512


def test_short_prefill_does_not_read_device_page_ids():
    repair = object.__new__(b.Boundary)
    repair.selective = True
    repair.model = NS(layers=[NS(self_attn=NS(layer_name="mtp"))])
    batch = NS(
        has_prefill=True,
        req_ids=["short"],
        num_reqs=1,
        is_prefilling_np=[True],
        prefill_len_np=[65535],
    )
    repair.step(batch, {"mtp": NS(block_table=None)}, None)
