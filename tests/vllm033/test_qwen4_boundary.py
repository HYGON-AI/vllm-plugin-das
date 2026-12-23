# SPDX-License-Identifier: Apache-2.0
"""No accelerator needed for scheduler, and fork ownership."""

from types import SimpleNamespace as NS

import pytest
import torch
from hcu_vllm_das import qwen4_boundary as b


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
