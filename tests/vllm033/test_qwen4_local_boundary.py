# SPDX-License-Identifier: Apache-2.0
"""Local DMTP lookahead fallback against the real Core block pool, CPU only."""

from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_boundary as b


def _config(monkeypatch):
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
        cache_config=NS(
            enable_prefix_caching=True, prefix_match_unit=64, cache_dtype="fp8_e5m2"
        ),
        quant_config=NS(
            target_scheme_map={
                "Linear": {
                    "weights": NS(num_bits=8, type="int"),
                    "input_activations": NS(num_bits=8, type="int"),
                }
            }
        ),
        kv_events_config=None,
        model_config=NS(
            hf_text_config=NS(
                mtp_num_hidden_layers=1,
                indexer_compress_ratio=4,
                num_hidden_layers=40,
                ple_layer_ids=[2],
                hidden_size=2048,
                hc_count=4,
                num_experts=256,
                num_experts_per_tok=8,
            ),
            max_model_len=131072,
            quantization="compressed-tensors",
        ),
        use_v2_model_runner=True,
        num_hash_lookahead_tokens=1,
    )
    return config


def test_local_scope(monkeypatch):
    config = _config(monkeypatch)
    monkeypatch.delenv("DAS_DMTP_LOCAL_BOUNDARY", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert b.local(config)
    text = config.model_config.hf_text_config
    scheme = config.quant_config.target_scheme_map["Linear"]
    for obj, name, value in (
        (config.cache_config, "cache_dtype", "fp8_e4m3"),
        (text, "hidden_size", 4096),
        (text, "num_hidden_layers", 80),
        (text, "num_experts", 128),
        (text, "hc_count", 2),
        (config, "quant_config", None),
        (scheme["weights"], "num_bits", 4),
        (scheme["input_activations"], "type", "float"),
    ):
        with monkeypatch.context() as m:
            m.setattr(obj, name, value)
            assert not b.local(config)
            m.setenv("DAS_DMTP_LOCAL_BOUNDARY", "1")
            assert b.local(config)


def test_local_gate(monkeypatch):
    config = _config(monkeypatch)
    pc = config.parallel_config
    monkeypatch.delenv("DAS_DMTP_LOCAL_BOUNDARY", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert b.local(config)
    monkeypatch.setenv("DAS_DMTP_LOCAL_BOUNDARY", "0")
    assert not b.local(config)
    monkeypatch.setenv("DAS_DMTP_LOCAL_BOUNDARY", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert not b.local(config)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert b.local(config)
    for obj, name, value in (
        (config, "kv_transfer_config", object()),
        (config, "kv_events_config", NS(enable_kv_cache_events=True)),
        (config.model_config, "max_model_len", 65536),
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
        KVCacheGroupSpec(
            [name],
            replace(spec, tokens_per_state=4) if "indexer" in name else spec,
            is_eagle_group="mtp" in name,
        )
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
    src.status = RequestStatus.FINISHED_STOPPED
    src.num_output_tokens = 1
    return cache, request, src


@pytest.mark.parametrize("ratio,ple", [(8, [2]), (4, [2, 41]), (None, [])])
def test_unsupported_mtp_layer_bypasses_local(setup, monkeypatch, ratio, ple):
    config = _config(monkeypatch)
    text = config.model_config.hf_text_config
    text.indexer_compress_ratio = ratio
    text.ple_layer_ids = ple
    cache, _, _ = setup
    assert not b.local_for_cache(config, cache.kv_cache_config)
    assert not b.local(config)
    monkeypatch.setenv("DAS_DMTP_LOCAL_BOUNDARY", "1")
    assert not b.local_for_cache(config, cache.kv_cache_config)


@pytest.mark.parametrize("combined", [False, True])
def test_unsupported_layout_compression(setup, monkeypatch, combined):
    from vllm.v1.core.kv_cache_utils import generate_scheduler_kv_cache_config
    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    config = _config(monkeypatch)
    cache, _, _ = setup
    worker = cache.kv_cache_config
    group = worker.kv_cache_groups[2]
    if combined:
        group.layer_names.extend(worker.kv_cache_groups.pop(1).layer_names)
    spec = replace(group.kv_cache_spec, tokens_per_state=8)
    group.kv_cache_spec = UniformTypeKVCacheSpecs(
        block_size=spec.block_size,
        kv_cache_specs={name: spec for name in group.layer_names},
    )
    scheduler = generate_scheduler_kv_cache_config([worker])
    assert not b.local_for_cache(config, scheduler)
    assert not b.local_for_cache(config, worker)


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
    assert private[0][1] != source[0][1]
    assert set(copies) == {(source[g][1], private[g][1]) for g in (0, 1, 2)}
    assert len(retained) == 6
    cache.block_pool.free_blocks(retained)
    cache.free(fork)
    replay = request("replay")
    blocks, hit, _ = cache.get_computed_blocks(replay, 512)
    assert hit == 512
    assert cache.allocate_slots(replay, 1, hit, blocks) is not None
    assert not cache.take_kv_cache_block_copies()[0]
    assert all(ids[1] == source[i][1] for i, ids in enumerate(blocks.get_block_ids()))


@pytest.mark.parametrize(
    "state", ["completed", "aborted", "preempted", "first_preempt", "pending"]
)
def test_only_completed_fork_publishes_its_own_hash(setup, state):
    cache, request, src = setup
    cache.free(src)
    fork = request("fork", 9)
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == 512
    assert cache.allocate_slots(fork, fork.num_tokens - hit, hit, blocks) is not None
    copies, retained = cache.take_kv_cache_block_copies()
    assert len(copies) == 3
    pool = cache.block_pool
    groups = [0, 1, 2]
    original = pool.get_cached_block(src.block_hashes[7], groups)
    private = [cache.get_blocks("fork").blocks[g][1] for g in groups]
    assert pool.get_cached_block(fork.block_hashes[7], groups) is None
    if state != "pending":
        pool.free_blocks(retained)
    from vllm.v1.request import RequestStatus

    fork.status = {
        "first_preempt": RequestStatus.RUNNING,
        "aborted": RequestStatus.FINISHED_ABORTED,
    }.get(state, RequestStatus.FINISHED_LENGTH_CAPPED)
    fork.num_output_tokens = 1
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


@pytest.fixture
def long_prefix(request, monkeypatch):
    from hcu_vllm_das import mamba_checkpoint_cache as ck
    from hcu_vllm_das import mamba_checkpoint_step as step
    from vllm.model_executor.layers.mamba import checkpoint
    from vllm.sampling_params import SamplingParams
    from vllm.utils import torch_utils
    from vllm.utils.hashing import sha256 as core_hash
    from vllm.v1.core import kv_cache_utils as core
    from vllm.v1.core.kv_cache_manager import KVCacheManager
    from vllm.v1.kv_cache_interface import (
        FullAttentionSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
        MambaSpec,
    )
    from vllm.v1.request import Request, RequestStatus

    # Core stages checkpoint metadata on the host even in CPU-only replays.
    monkeypatch.setattr(torch_utils, "PIN_MEMORY", False)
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
    groups = [
        KVCacheGroupSpec(names, attention, is_eagle_group=True),
        KVCacheGroupSpec(["gdn"], recurrent),
    ]
    if getattr(request, "param", None) == "split":
        groups.append(KVCacheGroupSpec(["target.attn"], attention))
    cfg = KVCacheConfig(
        1024,
        [],
        groups,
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
    src.status = RequestStatus.FINISHED_STOPPED
    cache.free(src)
    cache.new_step_starts()
    return cache, req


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
def test_chunk_checkpoint_and_lookahead(long_prefix, shared, expected):
    from vllm.v1.request import RequestStatus

    cache, req = long_prefix
    length = 131072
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
        fork.status = RequestStatus.FINISHED_LENGTH_CAPPED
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
    layer = NS(ple=None, self_attn=NS(layer_name="mtp", indexer=NS(compress_ratio=4)))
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
        _das_repair_end=256,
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
    # No source permission must never silently suppress a promised repair.
    step = NS(
        has_prefill=True,
        num_reqs=1,
        req_ids=["fork"],
        is_prefilling_np=[True],
        num_computed_tokens_np=[256],
    )
    with pytest.raises(RuntimeError, match="Missing MTP boundary checkpoint"):
        obj.step(step, {"mtp": NS(block_table=None)}, None)
    for pairs in ([(1, 5)], [(2, 6)], [(7, 3)], None):
        batch.kv_cache_block_copies = pairs
        with pytest.raises(RuntimeError, match="shared MTP"):
            obj.update(batch)
    fork._das_repair_end = 512
    with pytest.raises(RuntimeError, match="Inconsistent scheduled"):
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
    repair.sources = set()
    repair.pending = {}
    repair.model = NS(layers=[NS(self_attn=NS(layer_name="mtp"))])
    batch = NS(
        has_prefill=True,
        req_ids=["short"],
        num_reqs=1,
        is_prefilling_np=[True],
        prefill_len_np=[65535],
    )
    repair.step(batch, {"mtp": NS(block_table=None)}, None)


def test_duplicate_physical_pages_keep_live_snapshot(setup):
    cache, request, src = setup
    other = request("duplicate")
    # Two simultaneous cold prefills register distinct pages for the same key.
    assert cache.get_computed_blocks(other, 0)[1] == 0
    assert cache.allocate_slots(other, other.num_tokens) is not None
    other.num_output_tokens = 1
    other.status = src.status
    first, second = [cache.get_blocks(r.request_id).blocks[1][1] for r in (src, other)]
    assert first is not second and first.block_hash == second.block_hash
    cache.free(src)
    cache.free(other)
    blocks, hit, _ = cache.get_computed_blocks(request("fork", 9))
    assert hit == 512 and blocks.blocks[1][1] is first
    cache.block_pool.evict_blocks({first.block_id})
    blocks, hit, _ = cache.get_computed_blocks(request("next", 9))
    assert hit == 512 and blocks.blocks[1][1] is second


def test_bounded_sources_keep_recent_alternatives(setup):
    cache, request, first = setup
    pages = [cache.get_blocks(first.request_id).blocks[1][1]]
    cache.free(first)
    for successor in range(8, 12):
        src = request(str(successor), successor)
        assert cache.get_computed_blocks(src, 0)[1] == 0
        assert cache.allocate_slots(src, src.num_tokens) is not None
        pages.append(cache.get_blocks(src.request_id).blocks[1][1])
        src.status = first.status
        src.num_output_tokens = 1
        cache.free(src)
        cache.new_step_starts()
    # Re-register the newest successor. It must not crowd out another
    # successor, or retain the old physical registration as the hint.
    newest = pages.pop()
    cache.block_pool.evict_blocks({newest.block_id})
    duplicate = request("newest", 11)
    assert cache.get_computed_blocks(duplicate, 0)[1] == 0
    assert cache.allocate_slots(duplicate, duplicate.num_tokens) is not None
    pages.append(cache.get_blocks(duplicate.request_id).blocks[1][1])
    duplicate.status = first.status
    duplicate.num_output_tokens = 1
    cache.free(duplicate)
    cache.new_step_starts()
    for page in reversed(pages[1:]):
        blocks, hit, _ = cache.get_computed_blocks(request("fork", 12))
        assert hit == 512 and blocks.blocks[1][-1] is page
        cache.block_pool.evict_blocks({page.block_id})
    # The oldest remains physically registered but is outside the four hints.
    assert cache.block_pool.get_cached_block(first.block_hashes[7], [1])
    assert cache.get_computed_blocks(request("fork", 12))[1] < 512


@pytest.mark.parametrize("missing_group", [0, 1])
def test_earlier_source_survives_incomplete_successor(long_prefix, missing_group):
    from vllm.v1.request import RequestStatus

    cache, request = long_prefix
    end = 124032
    pool = cache.block_pool
    original = request("A", [1] * 131072)
    tag = original.block_hashes[end // 64 - 1]
    source = pool.get_cached_block(tag, [0, 1])
    assert source is not None

    # A second cold prefill shares the text through the page, but its
    # successor (and therefore its native lookahead hash) differs.
    other = request("B", [1] * end + [2] * 7040)
    assert cache.get_computed_blocks(other, 0)[1] == 0
    for count in [6528] * 19 + [7040]:
        cache.new_step_starts()
        assert cache.allocate_slots(other, count) is not None
        other.num_computed_tokens += count
    other.append_output_token_ids(8)
    other.status = RequestStatus.FINISHED_STOPPED
    cache.free(other)
    cache.new_step_starts()
    other_tag = other.block_hashes[end // 64 - 1]
    assert tag != other_tag
    other_pages = pool.get_cached_block(other_tag, [0, 1])
    assert other_pages is not None
    pool.evict_blocks({other_pages[missing_group].block_id})
    assert pool.get_cached_block(other_tag, [1 - missing_group]) is not None
    assert cache.get_computed_blocks(original)[1] == 131008
    fork = request("C", [1] * end + [3] * 7040)
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == end
    assert blocks.blocks[0][-1] is source[0]
    assert blocks.blocks[1][-1] is source[1]
    assert fork._das_repaired_tail
    pool.evict_blocks({source[0].block_id})
    assert cache.get_computed_blocks(fork)[1] == 121856
    assert not fork._das_repaired_tail


def test_consecutive_forks_across_duplicate_page(long_prefix):
    from vllm.v1.request import RequestStatus

    cache, request = long_prefix
    end = 119680
    second = request("B", [1] * (end + 1) + [2] * (131072 - end - 1))
    second.shared_prefix_boundary = end
    blocks, hit, _ = cache.get_computed_blocks(second)
    assert hit == 117504
    key = second.block_hashes[end // 64 - 1]
    first = cache.block_pool.get_cached_block(key, [0])[0]
    assert cache.allocate_slots(second, 2176, hit, blocks) is not None
    second.num_computed_tokens = end
    for count in (6528, 4864):
        cache.new_step_starts()
        assert cache.allocate_slots(second, count) is not None
        second.num_computed_tokens += count
    duplicate = cache.get_blocks("B").blocks[0][54]
    assert duplicate is not first and duplicate.block_hash == first.block_hash
    second.append_output_token_ids(8)
    second.status = RequestStatus.FINISHED_STOPPED
    cache.free(second)
    cache.new_step_starts()
    for name, expected in (("C", first), ("D", duplicate)):
        fork = request(name, [1] * end + [3] * (131072 - end))
        blocks, hit, _ = cache.get_computed_blocks(fork)
        assert hit == end and blocks.blocks[0][-1] is expected
        cache.block_pool.evict_blocks({expected.block_id})


@pytest.mark.parametrize(
    "repairs,ordinary", [(1, 0), (64, 0), (65, 0), (1, 31), (1, 32)]
)
def test_bounded_cow_tracks_complete_plan(long_prefix, monkeypatch, repairs, ordinary):
    import numpy as np
    from hcu_vllm_das.qwen4_dmtp_ops import install_bounded_cow
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.request import RequestStatus
    from vllm.v1.worker import utils
    from vllm.v1.worker.gpu import model_runner

    # Keep Core's allocator, request payload, V2 update and page copy. Use
    # successor IDs as KV markers instead of running the model projection.
    monkeypatch.setattr(utils, "async_tensor_h2d", torch.as_tensor)
    cache, request = long_prefix
    cfg = cache.kv_cache_config
    boundary = _worker(cache)
    pages = torch.ones(cfg.num_blocks, 1, dtype=torch.long)
    end = 124032
    col = end // boundary.size - 1
    reqs, payload = {}, []
    for i in range(ordinary + repairs):
        tokens = [1] * 131072 if i < ordinary else [1] * end + [i + 2] * 128
        req = request(str(i), tokens)
        blocks, hit, _ = cache.get_computed_blocks(req)
        assert hit == (131008 if i < ordinary else end)
        assert cache.allocate_slots(req, len(tokens) - hit, hit, blocks) is not None
        req.num_computed_tokens = hit
        reqs[str(i)] = req
        payload.append(NewRequestData.from_request(req, cache.get_block_ids(str(i))))
    pairs, retained = cache.take_kv_cache_block_copies()
    assert len(pairs) == repairs + 2 * ordinary
    output = NS(
        scheduled_new_reqs=payload,
        scheduled_cached_reqs=NS(req_ids=[], num_computed_tokens=[], new_block_ids=[]),
        new_block_ids_to_zero=None,
        kv_cache_block_copies=pairs,
    )
    scheduler = NS(requests=reqs, _update_after_schedule=lambda out: None)
    b._mark_local_repairs(scheduler)
    scheduler._update_after_schedule(output)
    for src, _ in pairs:
        boundary.pages[src] = (end, torch.full((4, 2), src))

    class Draft:
        _boundary = boundary

    class Runner:
        speculator = Draft()
        kv_caches = (pages,)
        kv_cache_config = cfg
        req_states = NS(
            num_computed_tokens_np=np.zeros(1),
            prefill_len=NS(np=np.zeros(1)),
            num_computed_prefill_tokens=np.zeros(1),
        )
        update_requests = model_runner.GPUModelRunner.update_requests

    monkeypatch.setattr(model_runner, "GPUModelRunner", Runner)
    install_bounded_cow(model_runner, Draft)
    for _, dst in pairs:
        pages[dst] = -1
    Runner().update_requests(output)
    assert output.kv_cache_block_copies is pairs
    assert all(pages[dst].item() == 1 for _, dst in pairs)
    assert len(boundary.pending) == repairs
    assert boundary.sources == set(reqs)

    def write(model, hidden, ids, pos, main, index, size):
        assert pos == end and main == index
        pages[main] = ids[-1]

    monkeypatch.setattr(b, "write_group", write)
    n = len(reqs)
    batch = NS(
        has_prefill=True,
        num_reqs=n,
        req_ids=list(reqs),
        is_prefilling_np=[True] * n,
        prefill_len_np=[r.num_prompt_tokens for r in reqs.values()],
        num_computed_tokens_np=[r.num_computed_tokens for r in reqs.values()],
        num_scheduled_tokens=[1] * n,
        query_start_loc_np=list(range(n)),
    )
    boundary.step(batch, {"mtp": NS(block_table=None)}, torch.zeros(n, 2))
    assert not boundary.pending and boundary.count == repairs
    assert all(pages[src].item() == 1 for src, _ in pairs)
    cache.block_pool.free_blocks(retained)
    for req in reqs.values():
        req.num_computed_tokens = req.num_prompt_tokens
        req.append_output_token_ids(8)
        req.status = RequestStatus.FINISHED_STOPPED
        cache.free(req)
    cache.new_step_starts()
    for i in range(ordinary, n):
        replay = request("again", reqs[str(i)].prompt_token_ids.copy())
        blocks, hit, _ = cache.get_computed_blocks(replay)
        assert hit == end + 64 and not isinstance(blocks.blocks[0], b._RepairBlocks)
        assert pages[blocks.blocks[0][col].block_id].item() == i + 2


def test_first_preemption_via_scheduler(long_prefix):
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import RequestStatus

    cache, request = long_prefix
    fork = request("fork", [1] * 124032 + [2] * 128)
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == 124032
    assert cache.allocate_slots(fork, 128, hit, blocks) is not None
    _, retained = cache.take_kv_cache_block_copies()
    cache.block_pool.free_blocks(retained)
    fork.num_computed_tokens = fork.num_prompt_tokens
    fork.append_output_token_ids(8)
    fork.status = RequestStatus.RUNNING
    scheduler = object.__new__(Scheduler)
    scheduler.aux_output_connector = None
    scheduler.encoder_cache_manager = NS(free=lambda req: None)
    scheduler.kv_cache_manager = cache
    scheduler.defer_block_free = False
    scheduler._pending_encoder_input_ids = {}
    scheduler._inflight_prefills = set()
    scheduler.log_stats = False
    scheduler.waiting = NS(prepend_request=lambda req: None)
    scheduler.reset_preempted_req_ids = set()
    scheduler._preempt_request(fork, 0.0)
    assert fork.num_preemptions == 1 and fork.status == RequestStatus.PREEMPTED
    assert (
        cache.block_pool.get_cached_block(fork.block_hashes[124032 // 64 - 1], [0])
        is None
    )
    scheduler.requests = {"fork": fork}
    scheduler._update_after_schedule = lambda output: None
    b._mark_local_repairs(scheduler)
    resumed = NS(req_id="fork")
    scheduler._update_after_schedule(NS(scheduled_new_reqs=[resumed]))
    assert not hasattr(resumed, "_das_repair_end")
    assert not hasattr(resumed, "_das_hc_source")


def test_worker_uniform_group_matches_scheduler(setup, monkeypatch):
    from copy import deepcopy

    from vllm.v1.kv_cache_interface import UniformTypeKVCacheSpecs

    config = _config(monkeypatch)
    cache, _, _ = setup
    cfg = cache.kv_cache_config
    worker = deepcopy(cfg)
    for group in worker.kv_cache_groups:
        spec = group.kv_cache_spec
        group.kv_cache_spec = UniformTypeKVCacheSpecs(
            block_size=spec.block_size,
            kv_cache_specs={name: spec for name in group.layer_names},
        )
    assert b.local_for_cache(config, cfg)
    assert b.local_for_cache(config, worker)
    assert isinstance(worker.kv_cache_groups[0].kv_cache_spec, UniformTypeKVCacheSpecs)
    config.kv_events_config = NS(enable_kv_cache_events=True)
    assert not b.local_for_cache(config, worker)


def test_layout_veto_for_both_scheduler_and_worker(setup, monkeypatch):
    from vllm.v1.kv_cache_interface import KVCacheGroupRole

    monkeypatch.delenv("DAS_DMTP_LOCAL_BOUNDARY", raising=False)
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    config = _config(monkeypatch)
    cache, _, _ = setup
    cfg = cache.kv_cache_config
    assert b.local_for_cache(config, cfg)
    config.kv_events_config = NS(enable_kv_cache_events=True)
    assert not b.local_for_cache(config, cfg)
    config.kv_events_config = None
    config.cache_config.prefix_match_unit = 256
    assert not b.local_for_cache(config, cfg)
    config.cache_config.prefix_match_unit = 64
    cfg.kv_cache_groups[0].role = KVCacheGroupRole.HISPARSE_SOURCE
    assert not b.local_for_cache(config, cfg)
    cfg.kv_cache_groups[0].role = KVCacheGroupRole.DEFAULT
    cfg.kv_cache_groups[1].layer_names = ["other.attn"]
    assert not b.local_for_cache(config, cfg)


def test_first_preempt_does_not_advertise_source(setup):
    from vllm.v1.request import RequestStatus

    cache, request, src = setup
    src.status = RequestStatus.RUNNING
    assert src.num_preemptions == 0 and src.num_output_tokens
    cache.free(src)
    assert cache.get_computed_blocks(request("fork", 9))[1] < 512


def test_only_completed_duplicate_can_supply_snapshot(setup):
    from vllm.v1.request import RequestStatus

    cache, request, src = setup
    other = request("duplicate")
    assert cache.get_computed_blocks(other, 0)[1] == 0
    assert cache.allocate_slots(other, other.num_tokens) is not None
    other.num_output_tokens = 1
    other.status = RequestStatus.FINISHED_STOPPED
    second = cache.get_blocks(other.request_id).blocks[1][1]
    src.status = RequestStatus.RUNNING
    cache.free(src)
    cache.free(other)
    blocks, hit, _ = cache.get_computed_blocks(request("fork", 9))
    assert hit == 512 and blocks.blocks[1][1] is second
    cache.block_pool.evict_blocks({second.block_id})
    assert cache.get_computed_blocks(request("next", 9))[1] < 512


@pytest.mark.parametrize("long_prefix", ["split"], indirect=True)
def test_replay_with_separate_target_group(long_prefix):
    from vllm.v1.request import RequestStatus

    cache, request = long_prefix
    end = 124032
    fork = request("fork", [1] * end + [2] * (131072 - end))
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == end
    source = blocks.blocks[0][-1]
    target = blocks.blocks[2][-1]
    original_hash = target.block_hash
    assert cache.allocate_slots(fork, 7040, hit, blocks) is not None
    fork.num_computed_tokens = 131072
    _, retained = cache.take_kv_cache_block_copies()
    cache.block_pool.free_blocks(retained)
    fork.append_output_token_ids(7)
    fork.status = RequestStatus.FINISHED_LENGTH_CAPPED
    cache.free(fork)
    cache.new_step_starts()
    assert target.block_hash is original_hash
    for evict in (False, True):
        if evict:
            cache.block_pool.evict_blocks({source.block_id})
        replay, hit, _ = cache.get_computed_blocks(
            request("again", fork.prompt_token_ids.copy())
        )
        assert hit == 131008
        assert all(not isinstance(g, b._RepairBlocks) for g in replay.blocks)
        assert replay.blocks[2][end // 2176 - 1] is not target


def _worker(cache):
    layer = NS(ple=None, self_attn=NS(layer_name="mtp", indexer=NS(compress_ratio=4)))
    return b.Boundary(
        cache.kv_cache_config, NS(model=NS(model=NS(layers=[layer]))), selective=True
    )


def _admit(worker, requests, **kwargs):
    scheduler = NS(
        requests={r.request_id: r for r in requests},
        _update_after_schedule=lambda out: None,
    )
    b._mark_local_repairs(scheduler)
    output = NS(
        scheduled_new_reqs=[
            NS(req_id=r.request_id, num_computed_tokens=r.num_computed_tokens)
            for r in requests
        ],
        kv_cache_block_copies=None,
        **kwargs,
    )
    scheduler._update_after_schedule(output)
    worker.update(output)


@pytest.mark.parametrize("remaining", [3, 2, 1])
def test_streaming_input_at_tail(long_prefix, remaining):
    from collections import deque

    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.request import StreamingUpdate

    cache, request = long_prefix
    worker = _worker(cache)
    req = request("stream", [3] * 67451)
    req.resumable = True
    assert cache.get_computed_blocks(req)[1] == 0
    _admit(worker, [req])
    scheduler = object.__new__(Scheduler)
    scheduler.log_stats = False
    scheduler.cache_config = NS(block_size=2176)
    scheduler.hash_block_size = scheduler.mamba_prefill_checkpoint_alignment = 64
    scheduler.mamba_partial_cache_hit = scheduler.mamba_shared_prefix_checkpoint = True
    scheduler.mamba_has_prefill_checkpoint_blocks = True
    scheduler.use_eagle_block_drop = False
    scheduler.num_hash_lookahead_tokens = 1
    scheduler.scheduler_config = NS(long_prefill_token_threshold=0)
    scheduler.max_num_scheduled_tokens = 8192

    def prefill(count):
        cache.new_step_starts()
        assert cache.allocate_slots(req, count) is not None
        table = torch.tensor([cache.get_block_ids(req.request_id)[0]])
        batch = NS(
            has_prefill=True,
            req_ids=[req.request_id],
            num_reqs=1,
            is_prefilling_np=[True],
            prefill_len_np=[req.num_prompt_tokens],
            num_computed_tokens_np=[req.num_computed_tokens],
            num_scheduled_tokens=[count],
            query_start_loc_np=[0],
        )
        worker.step(batch, {"mtp": NS(block_table=table)}, torch.zeros(count, 2))
        req.num_computed_tokens += count

    for count in [6528] * 10 + [2171]:
        prefill(count)
    req.append_output_token_ids([9] * (6 - remaining))
    req.num_computed_tokens = req.num_tokens - 1
    update = request("stream", [4] * 128)
    update.resumable = True
    req.streaming_queue = deque([StreamingUpdate.from_request(update)])
    assert not scheduler._handle_stopped_request(req)
    assert req.num_computed_tokens == 67456 - remaining
    _admit(worker, [req])
    count = scheduler._mamba_block_aligned_split(req, 128)
    assert count == remaining
    prefill(count)
    assert not worker.pages


def test_mixed_source_admission_and_id_reuse(setup):
    cache, request, _ = setup
    worker = _worker(cache)
    cold = request("cold", salt="new")
    assert cache.get_computed_blocks(cold)[1] == 0
    others = []
    for attr, value in (
        ("resumable", True),
        ("lora_request", object()),
        ("num_preemptions", 1),
        ("skip_reading_prefix_cache", True),
    ):
        req = request(attr)
        setattr(req, attr, value)
        cache.get_computed_blocks(req)
        others.append(req)
    _admit(worker, [cold, *others])
    batch = NS(
        has_prefill=True,
        req_ids=[cold.request_id, *(r.request_id for r in others)],
        num_reqs=5,
        is_prefilling_np=[True] * 5,
        prefill_len_np=[583] * 5,
        num_computed_tokens_np=[252] * 5,
        num_scheduled_tokens=[4] * 5,
        query_start_loc_np=list(range(0, 20, 4)),
    )
    # Only the cold source has a readable page table row.
    worker.step(batch, {"mtp": NS(block_table=torch.tensor([[1]]))}, torch.ones(20, 2))
    assert set(worker.pages) == {1}
    _admit(worker, [], preempted_req_ids={"cold"})
    worker.step(batch, {"mtp": NS(block_table=None)}, None)
    _admit(worker, [cold])
    _admit(worker, [], finished_req_ids={"cold"})
    worker.step(batch, {"mtp": NS(block_table=None)}, None)
    _admit(worker, [cold])
    reused = request("cold")
    reused.resumable = True
    _admit(worker, [reused])
    worker.step(batch, {"mtp": NS(block_table=None)}, None)


def _admission_scheduler(
    long_prefix,
    async_mode,
    capacity,
    reserve_full,
    watermark,
    *,
    five_groups=False,
    background=False,
):
    from vllm.config import SchedulerConfig
    from vllm.v1.core.sched.async_scheduler import AsyncScheduler
    from vllm.v1.core.sched.scheduler import Scheduler
    from vllm.v1.kv_cache_interface import (
        CircularBufferSpec,
        KVCacheConfig,
        KVCacheGroupSpec,
    )
    from vllm.v1.outputs import ModelRunnerOutput

    template, request = long_prefix
    groups = list(template.kv_cache_config.kv_cache_groups)
    if len(groups) == 3 or five_groups:
        ring = CircularBufferSpec(
            block_size=8, num_kv_heads=1, head_size=128, dtype=torch.bfloat16
        )
        groups.append(KVCacheGroupSpec(["qsa.raw"], ring))
        if five_groups:
            groups = [
                KVCacheGroupSpec([f"gdn{i}"], groups[1].kv_cache_spec) for i in range(3)
            ] + [groups[-1], groups[0]]
    cfg = KVCacheConfig(capacity, [], groups, prefix_cache_retention_interval=2176)
    config = NS(
        scheduler_config=SchedulerConfig(
            max_model_len=132096,
            is_encoder_decoder=False,
            max_num_batched_tokens=8192,
            max_num_seqs=64,
            enable_chunked_prefill=True,
            watermark=watermark,
            scheduler_reserve_full_isl=reserve_full,
            async_scheduling=async_mode,
        ),
        cache_config=NS(
            num_gpu_blocks=capacity,
            block_size=2176,
            enable_prefix_caching=True,
            mamba_cache_mode="align",
            enable_mamba_shared_prefix_checkpoint=True,
        ),
        model_config=NS(
            uses_mrope=False,
            is_encoder_decoder=False,
            max_model_len=132096,
            runner_type="generate",
            is_diffusion=False,
            supports_multimodal_inputs=False,
            return_sampling_mask=False,
        ),
        parallel_config=NS(
            data_parallel_index=0,
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            data_parallel_size=1,
        ),
        observability_config=NS(
            per_request_spec_decode_metrics="none",
            kv_cache_metrics=False,
            enable_logging_iteration_details=False,
        ),
        speculative_config=NS(
            max_num_new_slots_for_drafting=4,
            num_speculative_tokens_per_batch_size=None,
            use_eagle=lambda: True,
            use_eagle_block_drop=lambda: False,
            needs_eagle_block_drop=lambda: False,
        ),
        aux_output_config=NS(enabled=False),
        ec_manager_config=NS(get_encoder_cache_manager_obj=lambda: None),
        is_mm_encoder_only=False,
        lora_config=None,
        kv_events_config=None,
        kv_transfer_config=None,
        ec_transfer_config=None,
        num_speculative_tokens=3,
        num_lookahead_tokens=4,
        num_prefill_lookahead_tokens=1,
        num_hash_lookahead_tokens=1,
        use_v2_model_runner=True,
        max_in_flight_tokens=8192,
    )
    scheduler = (AsyncScheduler if async_mode else Scheduler)(
        config, cfg, NS(accept_tokens=lambda *args: True), 2176, 64
    )
    cache = scheduler.kv_cache_manager
    native = cache.get_computed_blocks
    b._configure_local_scheduler(scheduler)

    def enqueue(rid, ids):
        r = request(rid, ids)
        r.max_tokens = 1
        scheduler.add_request(r)
        return r

    def complete(step):
        ids = list(step.num_scheduled_tokens)
        assert ids
        tokens = [
            [] if scheduler.requests[rid].is_prefill_chunk else [9] for rid in ids
        ]
        scheduler.update_from_output(
            step, ModelRunnerOutput(ids, {rid: i for i, rid in enumerate(ids)}, tokens)
        )

    if background:
        for i in range(25):
            enqueue(f"bg{i}", [10 + i] * (40000 if i == 0 else 128)).max_tokens = 1024
        for _ in range(12):
            complete(scheduler.schedule())
            if all(r.num_output_tokens for r in scheduler.requests.values()):
                break
        assert len(scheduler.running) == 25
    enqueue("A", [1] * 131072)
    for _ in range(20):
        complete(scheduler.schedule())
    if background:
        assert "A" not in scheduler.requests and len(scheduler.running) == 25
    else:
        assert (
            not scheduler.running
            and cache.block_pool.get_num_free_blocks() == capacity - 1
        )
    return scheduler, native, enqueue, complete


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("with_short", [False, True])
@pytest.mark.parametrize(
    "long_prefix,capacity,repair",
    [
        ("split", 131, False),
        ("split", 132, True),
        ("combined", 68, False),
        ("combined", 69, True),
    ],
    indirect=["long_prefix"],
)
def test_cow_admission_progress(
    long_prefix, async_mode, with_short, capacity, repair, reserve_full
):
    scheduler, native, enqueue, complete = _admission_scheduler(
        long_prefix, async_mode, capacity, reserve_full, watermark=0.0
    )
    cache = scheduler.kv_cache_manager
    _, request = long_prefix
    fork = enqueue("B", [1] * 124032 + [2] * 7040)
    if with_short:
        enqueue("C", [3] * 128)
    _, normal, junction = native(fork)
    step = scheduler.schedule()
    # Core's junction stop depends on which source pages survived eviction.
    split = len(cache.kv_cache_config.kv_cache_groups) == 4
    native_chunk = 4352 if split else 6528
    assert step.num_scheduled_tokens.get("B") == (7040 if repair else native_chunk)
    data = step.scheduled_new_reqs[0]
    assert (
        data.num_computed_tokens
        == fork._das_local_hit
        == (124032 if repair else normal)
    )
    assert fork._das_repaired_tail is repair
    if repair:
        assert data._das_repair_end == 124032 and step.kv_cache_block_copies
    else:
        assert fork.shared_prefix_boundary == junction
        if split:
            assert normal == 117504
        assert not hasattr(data, "_das_repair_end") and not step.kv_cache_block_copies
        if with_short:
            assert step.num_scheduled_tokens["C"] == 128
    complete(step)
    if repair:
        # Check before admitting C: its allocations may evict B at capacity.
        replay, hit, _ = cache.get_computed_blocks(
            request("replay", fork.prompt_token_ids.copy())
        )
        assert hit == 131008 and not isinstance(replay.blocks[0], b._RepairBlocks)
    for _ in range(20):
        if not scheduler.requests:
            break
        complete(scheduler.schedule())
    assert not scheduler.requests and fork.num_computed_tokens == 131072
    assert not fork.num_preemptions


@pytest.mark.parametrize("long_prefix", ["split"], indirect=True)
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize(
    "capacity,watermark,decoding,repair",
    [
        (140, 0.015, True, False),  # 131 free: native 129 + 2 fits, CoW does not.
        (142, 0.015, True, True),  # CoW 131 + 2 fits exactly.
        (140, 0.0, True, True),  # No headroom requested.
        (132, 0.016, False, True),  # No running request: do not charge watermark.
    ],
)
def test_cow_admission_watermark(
    long_prefix, async_mode, reserve_full, capacity, watermark, decoding, repair
):
    scheduler, native, enqueue, complete = _admission_scheduler(
        long_prefix, async_mode, capacity, reserve_full, watermark
    )
    cache = scheduler.kv_cache_manager
    assert cache.watermark_blocks == (2 if watermark else 0)
    if decoding:
        decode = enqueue("D", [4] * 128)
        decode.max_tokens = 129
        complete(scheduler.schedule())
        assert scheduler.running == [decode]
    assert cache.block_pool.get_num_free_blocks() == capacity - (9 if decoding else 1)
    fork = enqueue("B", [1] * 124032 + [2] * 7040)
    enqueue("C", [3] * 128)
    _, normal, junction = native(fork)
    step = scheduler.schedule()
    assert step.num_scheduled_tokens.get("B") == (7040 if repair else 6528)
    data = next(r for r in step.scheduled_new_reqs if r.req_id == "B")
    assert fork._das_repaired_tail is repair
    if repair:
        assert data._das_repair_end == fork._das_local_hit == 124032
        assert step.kv_cache_block_copies
    else:
        assert normal == fork._das_local_hit == data.num_computed_tokens == 121856
        assert fork.shared_prefix_boundary == junction
        assert not hasattr(data, "_das_repair_end") and not step.kv_cache_block_copies
    short_turn = None
    for turn in range(1, 132):
        if "C" in step.num_scheduled_tokens:
            assert not decoding or "D" in step.num_scheduled_tokens
            short_turn = turn
        complete(step)
        if not scheduler.requests:
            break
        step = scheduler.schedule()
    assert short_turn == (2 if repair else 3)
    assert not scheduler.requests and not fork.num_preemptions


@pytest.mark.parametrize("long_prefix", ["combined", "split"], indirect=True)
@pytest.mark.parametrize("async_mode", [False, True])
@pytest.mark.parametrize("end", [121856, 124032])
def test_cow_admission_live_replay(long_prefix, async_mode, end):
    scheduler, _, enqueue, complete = _admission_scheduler(
        long_prefix, async_mode, 1024, True, 0.0
    )
    ids = [1] * end + [2] * (131072 - end)
    fork = enqueue("B", ids.copy())
    fork.max_tokens = 1024
    cache = scheduler.kv_cache_manager
    groups = [0, 2] if len(cache.kv_cache_config.kv_cache_groups) > 2 else [0]
    tag = fork.block_hashes[end // 64 - 1]
    for _ in range(4):
        step = scheduler.schedule()
        assert step.num_scheduled_tokens.get("B")
        assert fork._das_repaired_tail
        assert cache.block_pool.get_cached_block(tag, groups) is None
        complete(step)
        if fork.num_output_tokens:
            break
    assert fork.num_output_tokens and scheduler.running == [fork]
    followers = [enqueue(str(i), ids.copy()) for i in range(31)]
    for r in followers:
        r.max_tokens = 1024
    remaining = 0
    for _ in range(80):
        step = scheduler.schedule()
        remaining += sum(
            131072 - r.num_computed_tokens for r in step.scheduled_new_reqs
        )
        complete(step)
        if all(r.num_output_tokens for r in followers):
            break
    assert len(scheduler.running) == 32 and all(r.num_output_tokens for r in followers)
    assert remaining == 31 * 64
    assert all(not r._das_repaired_tail for r in followers)
    assert all(not r.num_preemptions for r in [fork, *followers])


@pytest.mark.parametrize("draft_slots,front", [(0, 1152), (4, 1144)])
@pytest.mark.parametrize(
    "extra,capacity,hit,turn",
    [
        (0, 100, 124032, 2),  # Exact fit: no need for overlapping states.
        (1, 100, 121856, 4),  # One token over: fall back before CoW.
        (1, 106, 124032, 3),  # Enough pages for the overlapped second chunk.
    ],
)
def test_cow_admission_remaining_budget(
    long_prefix, draft_slots, front, extra, capacity, hit, turn
):
    from vllm.v1.outputs import ModelRunnerOutput

    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix, True, capacity, True, 0.0, five_groups=True
    )
    scheduler.vllm_config.speculative_config.max_num_new_slots_for_drafting = (
        draft_slots
    )
    enqueue("front", [3] * (front + extra))
    fork = enqueue("fork", [1] * 124032 + [2] * 7040)
    fork.max_tokens = 1024
    pending = None
    prefill = 0
    first_hit = None
    for step_no in range(1, 31):
        step = scheduler.schedule()
        ids = list(step.num_scheduled_tokens)
        if step_no == 1:
            assert step.num_scheduled_tokens["front"] == front + extra
            first_hit = next(
                r.num_computed_tokens
                for r in step.scheduled_new_reqs
                if r.req_id == "fork"
            )
        count = step.num_scheduled_tokens.get("fork", 0)
        prefill += min(
            count, max(0, fork.num_prompt_tokens - fork.num_computed_tokens + count)
        )
        tokens = [[] if scheduler.requests[r].is_prefill_chunk else [9] for r in ids]
        if pending:
            scheduler.update_from_output(*pending)
        pending = (
            step,
            ModelRunnerOutput(ids, {r: i for i, r in enumerate(ids)}, tokens),
        )
        if fork.num_output_tokens:
            break
    assert fork.num_output_tokens
    assert (first_hit, prefill, step_no) == (hit, 131072 - hit, turn)


def _decode_two(scheduler, enqueue, front, length, *, pipeline=True, fallback=False):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    scheduler.vllm_config.speculative_config.max_num_new_slots_for_drafting = 0
    enqueue("front", [3] * front).max_tokens = 256
    fork = enqueue("fork", [1] * 124032 + [2] * (length - 124032))
    fork.max_tokens = 256
    cache = scheduler.kv_cache_manager
    pending = None
    prefill = 0
    turns, hits = [], []
    target = length
    for turn in range(1, 80):
        step = scheduler.schedule()
        ids = list(step.num_scheduled_tokens)
        assert "front" in ids
        for data in step.scheduled_new_reqs:
            if data.req_id == "fork":
                hits.append(data.num_computed_tokens)
                target = fork.num_tokens
        if turn == 1:
            assert fork._das_local_hit == (121856 if fallback else 124032)
            assert (
                hasattr(
                    next(r for r in step.scheduled_new_reqs if r.req_id == "fork"),
                    "_das_repair_end",
                )
                is not fallback
            )
        n = step.num_scheduled_tokens.get("fork", 0)
        start = fork.num_computed_tokens - n
        prefill += min(n, max(0, target - start))
        if not fallback:
            assert not fork.num_preemptions
        if (
            fork._das_repaired_tail
            and n
            and fork.is_prefill_chunk
            and start // 2176 == (fork.num_computed_tokens - 1) // 2176
            and fork.num_computed_tokens < length - 64
        ):
            for manager in cache.coordinator.single_type_managers[:3]:
                assert "fork" not in manager._hcu_checkpoint_targets
                assert not manager._hcu_checkpoint_blocks.get("fork")
        if not fallback and not fork.num_output_tokens:
            assert fork._das_repaired_tail
        tokens = [[] if scheduler.requests[r].is_prefill_chunk else [9] for r in ids]
        if pending:
            scheduler.update_from_output(*pending)
        pending = (
            step,
            ModelRunnerOutput(ids, {r: i for i, r in enumerate(ids)}, tokens),
        )
        if not pipeline:
            scheduler.update_from_output(*pending)
            pending = None
        if fork.num_output_tokens > len(turns):
            turns.append(turn)
        if len(turns) == 2:
            break
    assert not fork._das_repaired_tail
    if fallback:
        assert (hits, prefill, fork.num_preemptions) == (
            [121856, 126208, 128320],
            6593,
            2,
        )
    else:
        assert hits == [124032] and prefill == length - 124032
    if pending:
        scheduler.update_from_output(*pending)
    scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert (
        cache.block_pool.get_num_free_blocks() == cache.kv_cache_config.num_blocks - 1
    )
    return turns


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize(
    "capacity,length,second",
    [
        (100, 130556, 3),
        (100, 130557, 4),
        (100, 130558, 4),
        (100, 130559, 4),
        (100, 130560, 4),
        (100, 130561, 3),
        (101, 130560, 3),
        (540, 130560, 4),
    ],
)
def test_cow_admission_first_decode(
    long_prefix, reserve_full, capacity, length, second
):
    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix,
        True,
        capacity,
        reserve_full,
        0.0,
        five_groups=True,
        background=capacity == 540,
    )
    assert _decode_two(scheduler, enqueue, 1408, length) == [2, second]


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize(
    "capacity,front,second",
    [
        (100, 2176, 8),
        (101, 2176, 4),
        (102, 2176, 4),
        (103, 2176, 4),
        (104, 2176, 3),
        (540, 2176, 8),
        (100, 2177, 4),
        (101, 2177, 3),
        (104, 2177, 3),
    ],
)
def test_cow_admission_ordinary_decode_pressure(
    long_prefix, reserve_full, capacity, front, second
):
    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix,
        True,
        capacity,
        reserve_full,
        0.0,
        five_groups=True,
        background=capacity == 540,
    )
    fallback = capacity in (100, 540) and front == 2176
    assert _decode_two(scheduler, enqueue, front, 128384, fallback=fallback) == [
        5 if fallback else 2,
        second,
    ]


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize(
    "threshold,front,length,capacity,hits,prefill",
    [
        (0, 8193, 125056, 101, [121856], 3200),
        # At 101 pages only the front's final chunk fits on step two.
        # At 104 the first decode also fits. Follow the later re-entry.
        (2176, 4352, 126208, 101, [124032, 126208], 2177),
        (2176, 4352, 126208, 104, [124032, 126208], 2178),
        (2176, 8192, 126208, 104, [124032, 126208], 2179),
        (0, 8193, 125056, 104, [124032], 1024),
        (2176, 4352, 126208, 110, [124032], 2176),
        (2176, 8192, 126208, 114, [124032], 2176),
        # Intermediate single-page chunks no longer hold discarded slots.
        *[(2176, 8704, 126208, pages, [124032], 2176) for pages in range(106, 117)],
        # The first 2047 tokens are still in flight at fork admission.
        # The next 129 have already moved the state to an aligned boundary.
        *[(2047, 4096, 125832, pages, [124032], 1800) for pages in range(99, 105)],
    ],
)
def test_cow_admission_behind_chunked_prefill(
    long_prefix, reserve_full, threshold, front, length, capacity, hits, prefill
):
    _check_chunked_prefill(
        long_prefix,
        reserve_full,
        threshold,
        front,
        length,
        capacity,
        hits,
        prefill,
        outputs=8 if threshold == 2176 else 2,
    )


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize(
    "threshold,front,shared,length,capacity,hits,prefill,first",
    [
        # Both the first decode and its lookahead fit on existing pages.
        (2048, 6528, 121856, 123656, 104, [121856], 1800, 2),
        # Watch beyond the third output, when the fork used to lose its hit.
        (2176, 13056, 124032, 126208, 114, [124032], 2176, 2),
        # The successor matches. This is an ordinary hit, not a repaired fork.
        (2176, 8704, 121857, 126208, 544, [121856, 126144], 4417, 3),
    ],
)
def test_chunked_prefix_pressure(
    long_prefix,
    reserve_full,
    threshold,
    front,
    shared,
    length,
    capacity,
    hits,
    prefill,
    first,
):
    _check_chunked_prefill(
        long_prefix,
        reserve_full,
        threshold,
        front,
        length,
        capacity,
        hits,
        prefill,
        outputs=8,
        shared=shared,
        background=capacity == 544,
        first=first,
    )


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize(
    "capacity,threshold,front,hits,prefill,first,second",
    [
        (549, 4352, 26112, [121856, 126144], 4417, 3, 10),
        (551, 4352, 26112, [121856, 126144], 4417, 3, 10),
        (551, 0, 21760, [121856], 4352, 7, 8),
    ],
)
def test_waiting_prefix_survives_front_chunks(
    long_prefix, reserve_full, capacity, threshold, front, hits, prefill, first, second
):
    if capacity == 551 and threshold and not reserve_full:
        hits = [121856, 126144, 126208]
        second = 8
    _check_chunked_prefill(
        long_prefix,
        reserve_full,
        threshold,
        front,
        126208,
        capacity,
        hits,
        prefill,
        outputs=8,
        shared=121857,
        background=True,
        first=first,
        second=second,
    )


def _check_chunked_prefill(
    long_prefix,
    reserve_full,
    threshold,
    front,
    length,
    capacity,
    hits,
    prefill,
    *,
    outputs,
    shared=124032,
    background=False,
    first=None,
    second=None,
):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix,
        True,
        capacity,
        reserve_full,
        0.0,
        five_groups=True,
        background=background,
    )
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    scheduler.vllm_config.speculative_config.max_num_new_slots_for_drafting = 0
    enqueue("front", [3] * front).max_tokens = 8
    pending = None
    if threshold == 2047:
        # A lone request bypasses the normal threshold. Give its first
        # batch an explicit budget before admitting the fork.
        budget = scheduler.max_num_scheduled_tokens
        scheduler.max_num_scheduled_tokens = threshold
        step = scheduler.schedule()
        scheduler.max_num_scheduled_tokens = budget
        assert step.num_scheduled_tokens == {"front": 2047}
        pending = step, ModelRunnerOutput(["front"], {"front": 0}, [[]])
    fork = enqueue("fork", [1] * shared + [2] * (length - shared))
    fork.max_tokens = 256
    actual_hits = []
    computed = 0
    first_output = None
    second_output = None
    for turn in range(24):
        step = scheduler.schedule()
        ids = list(step.num_scheduled_tokens)
        if turn == 0:
            assert 0 < step.num_scheduled_tokens["front"] < front
            if threshold == 2047:
                assert step.num_scheduled_tokens["front"] == 129
                assert scheduler.requests["front"].num_computed_tokens == 2176
        if turn == 1 and threshold == 2176 and capacity == 101:
            assert step.num_scheduled_tokens == {"front": 2176}
        for row in step.scheduled_new_reqs:
            if row.req_id == "fork":
                actual_hits.append(row.num_computed_tokens)
                if background:
                    assert not hasattr(row, "_das_repair_end")
        n = step.num_scheduled_tokens.get("fork", 0)
        computed += min(n, max(0, fork.num_tokens - fork.num_computed_tokens + n))
        tokens = [[] if scheduler.requests[r].is_prefill_chunk else [9] for r in ids]
        if pending:
            scheduler.update_from_output(*pending)
        pending = (
            step,
            ModelRunnerOutput(ids, {r: i for i, r in enumerate(ids)}, tokens),
        )
        if fork.num_output_tokens and first_output is None:
            first_output = turn + 1
        if fork.num_output_tokens >= 2 and second_output is None:
            second_output = turn + 1
        if fork.num_output_tokens >= outputs:
            break
    if first is not None:
        assert first_output == first
    if second is not None:
        assert second_output == second
    assert actual_hits == hits
    assert computed == prefill
    assert fork.num_preemptions == len(hits) - 1
    assert fork.num_output_tokens >= outputs
    if threshold == 2047:
        assert turn + 2 <= 11
    scheduler.update_from_output(*pending)
    scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert scheduler.kv_cache_manager.block_pool.get_num_free_blocks() == capacity - 1


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize("capacity", [106, 113])
@pytest.mark.parametrize(
    "threshold,first",
    [(128, 56), (1024, 10), (2047, 8), (2048, 7), (2112, 7), (2176, 5)],
)
def test_cow_admission_subpage_chunks(
    long_prefix, reserve_full, capacity, threshold, first
):
    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix, True, capacity, reserve_full, 0.0, five_groups=True
    )
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    assert _decode_two(scheduler, enqueue, 128, 131072) == [first, first + 1]


@pytest.mark.parametrize("reserve_full", [False, True])
@pytest.mark.parametrize("pipeline", [False, True])
@pytest.mark.parametrize(
    "threshold,chunks", [(2176, 4), (4096, 3), (4351, 3), (4352, 2)]
)
def test_cow_admission_single_page_chunks(
    long_prefix, reserve_full, pipeline, threshold, chunks
):
    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix, True, 106, reserve_full, 0.0, five_groups=True
    )
    scheduler.scheduler_config.long_prefill_token_threshold = threshold
    first = chunks + int(pipeline)
    assert _decode_two(scheduler, enqueue, 128, 131072, pipeline=pipeline) == [
        first,
        first + 1,
    ]


@pytest.mark.parametrize("kind", ["cold", "ordinary", "fork"])
@pytest.mark.parametrize("target", ["discard", "shared", "final"])
@pytest.mark.parametrize("chunk", [2048, 2176])
def test_single_page_checkpoint_retention(long_prefix, kind, target, chunk):
    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix, True, 128, True, 0.0, five_groups=True
    )
    cache = scheduler.kv_cache_manager
    start = 0 if kind == "cold" else 124032
    end = start + chunk
    length = end if target == "final" else start + 7040
    matched = start + int(kind == "ordinary")
    fork = enqueue("fork", [1] * matched + [2] * (length - matched))
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert hit == start
    assert getattr(fork, "_das_repaired_tail", False) == (kind == "fork")
    if target == "shared":
        fork.shared_prefix_boundary = end - 64
    assert cache.allocate_slots(fork, chunk, hit, blocks) is not None
    for manager in cache.coordinator.single_type_managers[:3]:
        if target == "discard":
            assert "fork" not in manager._hcu_checkpoint_targets
            assert not manager._hcu_checkpoint_blocks.get("fork")
            continue
        page, *bounds = manager._hcu_checkpoint_targets["fork"]
        assert bounds == [start, end, end - 64]
        assert page.ref_cnt == 1 and page.block_hash_num_tokens == end - 64
    _, retained = cache.take_kv_cache_block_copies()
    cache.block_pool.free_blocks(retained)
    cache.free(fork)
    assert cache.block_pool.get_num_free_blocks() == 127


def test_cow_admission_running_and_step_reset(long_prefix):
    scheduler, _, enqueue, complete = _admission_scheduler(
        long_prefix, True, 100, True, 0.0, five_groups=True
    )
    front = enqueue("front", [3] * 1145)
    front.max_tokens = 10
    complete(scheduler.schedule())
    fork = enqueue("fork", [1] * 124032 + [2] * 7040)
    # The prior prefill is not part of this step's budget. Just the
    # running decode and this admission's two sets of draft slots count.
    step = scheduler.schedule()
    assert 0 < step.num_scheduled_tokens["front"] <= 4
    assert step.num_scheduled_tokens["fork"] == 7040
    assert fork._das_local_hit == 124032
    complete(step)


def test_cow_admission_async_capacity(long_prefix):
    from vllm.v1.outputs import ModelRunnerOutput
    from vllm.v1.request import RequestStatus

    # Reproduce the 128K C32 burst with the production scheduler layout:
    # three state groups, one ring and one combined attention group.
    scheduler, _, enqueue, _ = _admission_scheduler(
        long_prefix, True, 540, True, 0.0, five_groups=True
    )
    cache = scheduler.kv_cache_manager
    managers = cache.coordinator.single_type_managers[:3]
    forks = []
    for i in range(32):
        fork = enqueue(str(i), [1] * 121856 + [2 + i] * 9216)
        fork.max_tokens = 1024
        forks.append(fork)
    pending = None
    single_page_chunks = 0
    for _ in range(45):
        step = scheduler.schedule()
        ids = list(step.num_scheduled_tokens)
        tokens = [
            []
            if scheduler.requests[rid].is_prefill_chunk
            else [9] * (1 + min(2, len(step.scheduled_spec_decode_tokens.get(rid, ()))))
            for rid in ids
        ]
        for rid in ids:
            req = scheduler.requests[rid]
            if (
                req.is_prefill_chunk
                and step.num_scheduled_tokens[rid] == 2176
                and getattr(req, "_das_repaired_tail", False)
            ):
                single_page_chunks += 1
                assert all(not m._hcu_checkpoint_blocks.get(rid) for m in managers)
        if pending:
            scheduler.update_from_output(*pending)
        pending = (
            step,
            ModelRunnerOutput(ids, {r: i for i, r in enumerate(ids)}, tokens),
        )
    scheduler.update_from_output(*pending)
    assert single_page_chunks
    assert all(not r.num_preemptions for r in forks)
    assert len(scheduler.running) >= 24
    assert all(r.num_output_tokens for r in scheduler.running)
    assert all(not m._hcu_checkpoint_blocks for m in managers)
    # Abort after publishing: no second release of the independent slots.

    scheduler.finish_requests(None, RequestStatus.FINISHED_ABORTED)
    assert cache.block_pool.get_num_free_blocks() == 539
    assert all(p.ref_cnt == 0 for p in cache.block_pool.blocks if not p.is_null)


def test_cow_admission_pending_fence(setup):
    from vllm.v1.request import RequestStatus

    cache, request, src = setup
    cache.free(src)
    fork = request("fork", 9)
    blocks, hit, _ = cache.get_computed_blocks(fork)
    assert cache.allocate_slots(fork, fork.num_tokens - hit, hit, blocks) is not None
    _, retained = cache.take_kv_cache_block_copies()
    fork.status = RequestStatus.RUNNING
    fork.num_output_tokens = 1
    tag = fork.block_hashes[7]
    pool = cache.block_pool
    cache.cache_blocks(fork, fork.num_prompt_tokens)
    assert all(pool.get_cached_block(tag, [g]) is None for g in range(3))
    pool.free_blocks(retained)
    cache.cache_blocks(fork, fork.num_prompt_tokens - 1)
    assert pool.get_cached_block(tag, [0, 1, 2]) is None
    cache.cache_blocks(fork, fork.num_prompt_tokens)
    assert pool.get_cached_block(tag, [0, 1, 2]) is not None
    cache.cache_blocks(fork, fork.num_prompt_tokens)
    cache.free(fork)


def test_discarded_checkpoints_keep_cached_and_active_slots():
    cached = NS(block_hash=b"retained")
    active = NS(block_hash=None)
    unused = NS(block_hash=None)
    freed = []
    manager = NS(
        _hcu_checkpoint_blocks={"B": [cached, active, unused]},
        _hcu_checkpoint_targets={"B": (active, 0, 128, 64)},
        block_pool=NS(free_blocks=freed.extend),
    )
    for _ in range(2):
        b._release_discarded_checkpoints(manager, "B")
    assert len(freed) == 1 and freed[0] is unused
    kept = manager._hcu_checkpoint_blocks["B"]
    assert len(kept) == 2 and kept[0] is cached and kept[1] is active
