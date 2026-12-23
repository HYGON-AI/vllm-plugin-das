# SPDX-License-Identifier: Apache-2.0
"""No accelerator needed for scheduler, fork ownership and seed contracts."""

from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_boundary as b
from hcu_vllm_das import qwen4_seed as s


def config():
    return NS(
        kv_cache_groups=[
            NS(
                layer_names=["mtp.layers.40.self_attn." + name],
                kv_cache_spec=NS(block_size=8),
            )
            for name in ["attn", "indexer.compressed_key_cache"]
        ]
    )


def test_private_tail():
    m = NS(
        get_num_blocks_to_allocate=lambda *a, **kw: 3,
        add_local_computed_blocks=lambda *a: None,
        block_size=8,
        _partial_hit_reqs={},
    )
    b.private_tail(m)
    page = NS(is_null=False)
    assert m.get_num_blocks_to_allocate("a", 24, [page]) == 4
    assert m.get_num_blocks_to_allocate("a", 24, []) == 3
    m.add_local_computed_blocks("a", [page], 8, 0)
    assert m._partial_hit_reqs == {"a": (0, page)}
    with pytest.raises(RuntimeError):
        m.add_local_computed_blocks("b", [page], 7, 0)


def test_forked_group(monkeypatch):
    layer = NS(ple=None, self_attn=NS(layer_name="a", indexer=NS(compress_ratio=4)))
    obj = b.Boundary(config(), NS(model=NS(model=NS(layers=[layer]))))
    h = torch.arange(8 * 3).reshape(8, 3)
    for start, count in [(0, 6), (6, 2)]:
        batch = NS(
            req_ids=["r"],
            prefill_len_np=[9],
            num_reqs=1,
            has_prefill=True,
            is_prefilling_np=[True],
            num_computed_tokens_np=[start],
            num_scheduled_tokens=[count],
            query_start_loc_np=[0],
        )
        obj.step(
            batch, {"a": NS(block_table=torch.tensor([[1]]))}, h[start : start + count]
        )
    h.fill_(-1)
    calls = []
    monkeypatch.setattr(b, "write_group", lambda *a: calls.append(a))
    for successor in (7, 9):
        req = NS(
            req_id="r",
            num_computed_tokens=8,
            prompt_token_ids=list(range(8)) + [successor],
            block_ids=([3, 5], [4, 6]),
        )
        with pytest.raises(RuntimeError):
            obj.update(NS(kv_cache_block_copies=[(1, 3)], scheduled_new_reqs=[req]))
        obj.update(NS(kv_cache_block_copies=[(1, 3), (2, 4)], scheduled_new_reqs=[req]))
        batch.num_computed_tokens_np = [8]
        batch.num_scheduled_tokens = [1]
        obj.step(batch, {"a": NS(block_table=torch.tensor([[3, 5]]))}, h[:1])
    for call, token in zip(calls, (7, 9), strict=True):
        assert call[1].equal(torch.arange(12, 24).view(4, 3))
        assert call[2].tolist() == [5, 6, 7, token]
        assert call[3:] == (8, 3, 4, 8)


@pytest.mark.parametrize("temp,seed,expected", [(0, 9, 2), (1, 9, 0), (0, 7, 0)])
def test_first_slot_only(temp, seed, expected):
    req = NS(
        req_id="r",
        prompt_len=2,
        num_computed_tokens=2,
        prefill_token_ids=[1, 2, seed],
        sampling_params=NS(temperature=temp),
        mm_features=[],
        lora_request=None,
        block_ids=([1],),
    )
    out = NS(scheduled_new_reqs=[req], scheduled_spec_decode_tokens={"r": [-1] * 3})
    data = torch.zeros(2, s.WIDTH + 8, dtype=torch.bfloat16)
    data[1, s.WIDTH :].view(torch.int32).copy_(torch.tensor([s.MAGIC, 2, 9, 2]))
    data[1, 2] = 1
    worker = NS(das_hc_group=0, das_hc_size=8, das_hc=data)
    states = NS(
        draft_tokens=torch.zeros(2, 3, dtype=torch.int32), req_id_to_index={"r": 1}
    )
    mtp = NS(
        model=NS(hyper_connection_mixer=NS(mix=lambda x: (x, x, None))),
        compute_logits=lambda x: x,
    )
    runner = NS(speculator=NS(mtp_helper=NS(model=mtp)), req_states=states)
    s.seed(runner, worker, out)
    assert states.draft_tokens.tolist() == [[0, 0, 0], [expected, 0, 0]]


def test_collect_graph_indices():
    helper = NS(
        max_num_reqs=3,
        device="cpu",
        last_token_indices=torch.tensor([1, 0, 17]),
        _run_model=lambda: (None, torch.arange(2 * s.WIDTH).reshape(2, -1).bfloat16()),
    )
    buf = s.capture(helper)
    _, hc = helper._run_model()
    assert buf[0].equal(hc[1]) and buf[1].equal(hc[0])


def test_publish_uses_request_mapping_and_skips_nonfinal_chunks():
    batch = NS(
        num_reqs=3,
        prefill_len_np=[7, 9, 3],
        is_prefilling_np=[True, True, False],
        num_computed_tokens_np=[5, 8, 3],
        num_scheduled_tokens=[1, 1, 1],
        query_start_loc_np=[0, 1, 2, 3],
        input_ids=torch.tensor([21, 22, 23]),
        idx_mapping_np=[2, 0, 1],
    )
    worker = NS(das_hc_size=8, das_hc=torch.zeros(5, s.WIDTH + 8, dtype=torch.bfloat16))
    buf = torch.arange(1, 4).bfloat16().view(-1, 1).expand(-1, s.WIDTH)
    meta = {"a": NS(block_table=torch.tensor([[1, 0], [2, 4], [3, 0]]))}
    s.publish(
        worker, buf, batch, meta, NS(layer_name="a"), torch.tensor([[32], [33], [34]])
    )
    assert worker.das_hc[:4].count_nonzero() == 0
    assert worker.das_hc[4, : s.WIDTH].equal(buf[1])
    assert worker.das_hc[4, s.WIDTH :].view(torch.int32).tolist() == [
        s.MAGIC,
        9,
        32,
        22,
    ]


def test_packed_layout_and_read_only_lookup():
    cfg = config()
    cfg.kv_cache_groups[0].layer_names += cfg.kv_cache_groups.pop().layer_names
    assert b.boundary_groups(cfg) == (0, 0)
    from collections import namedtuple

    group = namedtuple("Group", "use_eagle")
    manager = NS(
        get_num_blocks_to_allocate=lambda *a: 0,
        block_size=8,
        add_local_computed_blocks=lambda *a: None,
        _partial_hit_reqs={},
    )

    class Coordinator:
        attention_groups = (group(True),)
        single_type_managers = (manager,)
        kv_cache_config = cfg
        scheduler_block_size = 8

        def find_longest_cache_hit(self, hashes, limit):
            assert limit == 8 and hashes == ["hash"]
            return (["page"],), 0 if self.attention_groups[0].use_eagle else 8, 0

    cache = NS(
        coordinator=Coordinator(),
        enable_kv_cache_events=False,
        get_computed_blocks=lambda *a: None,
        empty_kv_cache_blocks=(),
        create_kv_cache_blocks=lambda blocks: blocks,
        prefix_cache_lookup_enabled=lambda req: True,
    )
    b.configure_cache(cache)
    req = NS(
        mm_features=[],
        prompt_embeds=None,
        lora_request=None,
        num_tokens=9,
        block_hashes=["hash"],
    )
    assert cache.get_computed_blocks(req) == ((["page"],), 8, 0)
    assert cache.coordinator.attention_groups[0].use_eagle
    assert manager.get_num_blocks_to_allocate("a", 9, ["page"]) == 1
    req.mm_features = ["image"]
    assert cache.get_computed_blocks(req) == ((), 0, 0)


def test_rebuild_only_final_compression_group(monkeypatch):
    # Record the actual fused prepare arguments without an accelerator.
    calls = []
    index = NS(project=lambda x: (x, x), _fused_prepare=lambda *a: calls.append(a))
    attn = NS(
        indexer=index,
        qkv_proj=lambda x: (x, None),
        use_fused_qsa_prepare=True,
        num_heads=2,
        head_dim=16,
    )
    model = NS(layers=[NS(self_attn=attn)])
    hidden = torch.arange(4 * 8).reshape(4, 8)
    monkeypatch.setattr(b, "project", lambda *args: hidden)
    b.write_group(model, hidden, torch.arange(4), 214400, 6, 9, 2144)
    (args,) = calls
    axes, raw, compressed, main_slots = args[2], args[3], args[4], args[7]
    assert axes.tolist() == [list(range(214396, 214400))] * 3
    assert main_slots.tolist() == list(range(7 * 2144 - 4, 7 * 2144))
    assert compressed.slot_mapping.tolist() == [-1, -1, -1, 10 * 536 - 1]
    assert raw.slot_mapping.tolist() == [-1] * 4
    assert raw.query_start_loc.tolist() == [0, 4]


def test_opt_in_is_scoped_to_supported_handoff(monkeypatch):
    from hcu_vllm_das import qwen4_dmtp

    monkeypatch.setattr(qwen4_dmtp, "_has_native_mtp_prefix", lambda sp: True)
    kv = NS(kv_role="kv_producer", kv_connector="MooncakeConnector")
    pc = NS(
        pipeline_parallel_size=1,
        tensor_parallel_size=1,
        prefill_context_parallel_size=1,
        decode_context_parallel_size=1,
    )
    hf = NS(mtp_num_hidden_layers=1, hc_count=4, hidden_size=2048)
    config = NS(
        kv_transfer_config=kv,
        speculative_config=NS(),
        parallel_config=pc,
        cache_config=NS(enable_prefix_caching=True),
        model_config=NS(hf_text_config=hf, dtype=torch.bfloat16),
    )
    for flag in ("DAS_DMTP_BOUNDARY", "DAS_DMTP_SEED"):
        monkeypatch.delenv(flag, raising=False)
    assert not s.enabled(config) and not b.producer(config)
    monkeypatch.setenv("DAS_DMTP_BOUNDARY", "1")
    assert not s.enabled(config) and b.producer(config)
    monkeypatch.setenv("DAS_DMTP_SEED", "1")
    assert s.enabled(config) and b.producer(config)
    kv.kv_role = "kv_consumer"
    assert s.enabled(config) and not b.producer(config)
    hf.hidden_size = 4096
    assert not s.enabled(config)
    pc.tensor_parallel_size = 2
    kv.kv_role = "kv_producer"
    assert not b.producer(config)


def test_clear_recycled_pages_and_ignore_padded_end():
    worker = NS(das_hc_size=8, das_hc=torch.ones(5, s.WIDTH + 8, dtype=torch.bfloat16))
    batch = NS(
        num_reqs=1,
        prefill_len_np=[17],
        is_prefilling_np=[True],
        num_computed_tokens_np=[8],
        num_scheduled_tokens=[12],
    )
    meta = {"a": NS(block_table=torch.tensor([[1, 2, 3]]))}
    s.publish(worker, None, batch, meta, NS(layer_name="a"), None)
    assert worker.das_hc[2:4].count_nonzero() == 0
    assert worker.das_hc[[0, 1, 4]].eq(1).all()
