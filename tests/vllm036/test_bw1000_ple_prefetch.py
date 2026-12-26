# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from threading import Barrier
from types import SimpleNamespace as NS

import pytest
import torch
from torch import nn

from hcu_vllm_das import environment


@pytest.mark.parametrize("master,child,want", [
    (None, None, False), (None, "1", True), ("1", "0", False),
    ("0", "1", False), ("0", "invalid", False), ("1", "yes", True),
])
def test_policy(monkeypatch, master, child, want):
    key = "VLLM_HCU_PLE_PREFETCH_STREAM"
    for name, value in [("VLLM_HCU_USE_CUSTOM_OPS", master), (key, child)]:
        if value is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, value)
    env = NS(environment_variables={}, compile_factors=lambda: {})
    environment.register_compile_factors(env)
    environment.register_compile_factors(env)
    assert env.environment_variables[key]() is want


class Previous(nn.Module):
    def __init__(self, events):
        super().__init__()
        self.events = events

    def forward(self, **kwargs):
        self.events.append("decoder")
        return None, kwargs["input_ids"] + 1, None


@pytest.fixture
def setup(monkeypatch):
    from hcu_vllm_das.qwen4 import ple_prefetch as p

    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(p, "get_etp_group", lambda: NS(world_size=1))
    cls = p.HcuQwen4NGramEmbedding
    emb = cls.__new__(cls)
    nn.Module.__init__(emb)
    emb.ngram_heads = emb.embedding_dim = 2
    emb.layer_name = "ple"
    emb.use_sequence_parallel = False
    events = []
    table = NS(supports_prefetch=True, embedding_method=NS(lookup_dtype=lambda _: torch.float32))
    emb.ngram_embedding = table

    def start(ids):
        table.rows = ids.float().clone()
        events.append("start")

    def finish(total_tokens):
        assert table.rows.shape[0] == total_tokens
        events.append("finish")
        return table.rows

    def sync(ids):
        events.append("sync")
        table.rows = ids.float().unsqueeze(-1)
        return table.rows

    table.start_prefetch, table.finalize_prefetch, table.sync_lookup = start, finish, sync
    owner = NS(ple_embedding=emb)
    ctx = NS(no_compile_layers={"ple": owner}, cudagraph_runtime_mode=p.CUDAGraphMode.NONE)
    monkeypatch.setattr(p, "get_forward_context", lambda: ctx)
    emb.layer_multipliers = emb.ngram_heads_vocab_sizes = emb.ngram_heads_offsets = None
    emb.eos_token_id, emb.heads_per_ngram = 2, 1
    monkeypatch.setattr(p.ple_layer, "ple_ngram_ids",
                        lambda **kw: kw["input_ids"][:, None].expand(-1, emb.ngram_heads))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(gcnArchName="gfx936"))
    backbone = NS(start_layer=0, end_layer=2, layers=[Previous(events), NS(ple=owner)])
    config = NS(engram_config=NS(cpu_offload=True), parallel_config=NS(enable_dbo=False, ubatch_size=0))
    return p, backbone, config, emb, ctx, events


@pytest.mark.parametrize("skip", ["dbo", "ubatch", "resident", "pp", "unsupported"])
def test_skip(setup, skip):
    p, backbone, config, emb, _, _ = setup
    if skip == "dbo":
        config.parallel_config.enable_dbo = True
    elif skip == "ubatch":
        config.parallel_config.ubatch_size = 2
    elif skip == "resident":
        config.engram_config.cpu_offload = False
    elif skip == "pp":
        backbone.start_layer = 1
    else:
        emb.ngram_embedding.supports_prefetch = False
    p.configure(backbone, config)
    assert not emb._lookahead and not backbone.layers[0]._forward_pre_hooks


@pytest.mark.parametrize("mode", ["NONE", "FULL", "PIECEWISE"])
def test_lookahead_replay(setup, mode, monkeypatch):
    p, backbone, config, emb, ctx, events = setup
    assert p.logger.name.startswith("vllm.")
    ctx.cudagraph_runtime_mode = getattr(p.CUDAGraphMode, mode)
    p.configure(backbone, config)
    p.configure(backbone, config)
    prev = backbone.layers[0]
    assert len(prev._forward_pre_hooks) == 1
    monkeypatch.setattr(torch.ops.vllm, "hcu_ple_start", p._start)
    monkeypatch.setattr(torch.ops.vllm, "hcu_ple_finish", p._finish)
    for offset, n in enumerate((3, 3, 1, 7)):
        events.clear()
        x = torch.arange(n) + n + offset
        prev(input_ids=x, query_start_loc=x, ngram_context=x)
        result = emb(x, x, x)
        assert events == (["decoder", "sync"] if mode == "PIECEWISE" else ["start", "decoder", "finish"])
        assert result.data_ptr() == emb.ngram_embedding.rows.data_ptr()
        torch.testing.assert_close(result, x[:, None].expand(-1, 2).float())
        with pytest.raises(RuntimeError, match="lookahead"):
            emb(x, x, x)


@pytest.mark.parametrize("case", ["master", "child", "arch", "api", "layer", "peer"])
def test_etp_mismatch_before_hooks(setup, monkeypatch, case):
    p, backbone, config, emb, _, events = setup
    cpu = object()
    monkeypatch.setattr(p, "get_etp_group", lambda: NS(world_size=2, cpu_group=cpu))
    if case == "master":
        monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    elif case == "child":
        monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", "0")
    elif case == "arch":
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(gcnArchName="gfx938"))
    elif case == "api":
        emb.ngram_embedding.finalize_prefetch = None

    def gather(plans, plan, group):
        assert group is cpu
        if case in ("master", "child", "arch"):
            assert plan == ()
        plans[:] = [plan, {"layer": (2,), "peer": ()}.get(case, (1,))]
        events.append("agreed")

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match="ETP PLE prefetch plans"):
        p.configure(backbone, config)
    assert events == ["agreed"] and not emb._lookahead
    assert not backbone.layers[0]._forward_pre_hooks
    assert not backbone.layers[0]._forward_hooks


@pytest.mark.parametrize("fault", ["supports_prefetch", "sync_lookup", "property"])
def test_etp_table_error_reaches_both_ranks(setup, monkeypatch, fault):
    p, backbone, config, _, _, _ = setup
    peers = [backbone, deepcopy(backbone)]
    bad = peers[1].layers[1].ple.ple_embedding
    if fault == "supports_prefetch":
        del bad.ngram_embedding.supports_prefetch
    elif fault == "sync_lookup":
        bad.ngram_embedding.sync_lookup = None
    else:
        class BrokenTable:
            @property
            def supports_prefetch(self):
                raise LookupError("broken capability property")

        bad.ngram_embedding = BrokenTable()

    # Simulate the rendezvous, not the result: neither rank can proceed
    # unless both have submitted their own plan or error.
    barrier = Barrier(2, timeout=5)
    submitted = []
    monkeypatch.setattr(p, "get_etp_group", lambda: NS(world_size=2, cpu_group="etp"))

    def gather(plans, plan, group):
        assert group == "etp"
        submitted.append(plan)
        barrier.wait()
        plans[:] = submitted

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(p.configure, peer, config) for peer in peers]
        for future in futures:
            with pytest.raises(RuntimeError, match=fault):
                future.result()
    assert len(submitted) == 2 and (1,) in submitted
    for peer in peers:
        assert not peer.layers[1].ple.ple_embedding._lookahead
        assert not peer.layers[0]._forward_pre_hooks
        assert not peer.layers[0]._forward_hooks


@pytest.mark.parametrize("enabled", [False, True])
def test_etp_consensus(setup, monkeypatch, enabled):
    p, backbone, config, emb, _, events = setup
    monkeypatch.setenv("VLLM_HCU_PLE_PREFETCH_STREAM", str(int(enabled)))
    monkeypatch.setattr(p, "get_etp_group", lambda: NS(world_size=4, cpu_group="etp"))

    def gather(plans, plan, group):
        assert group == "etp" and len(plans) == 4
        plans[:] = [plan] * 4
        events.append("agreed")

    monkeypatch.setattr(torch.distributed, "all_gather_object", gather)
    p.configure(backbone, config)
    assert events == ["agreed"] and emb._lookahead is enabled


def test_finish_meta(setup):
    ids = torch.empty((11, 4), device="meta", dtype=torch.int64)
    out = torch.ops.vllm.hcu_ple_finish(ids, ids, "ple", 256, torch.bfloat16)
    assert out.shape == (11, 256) and out.dtype == torch.bfloat16 and out.is_meta
