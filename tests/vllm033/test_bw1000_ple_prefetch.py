# SPDX-License-Identifier: Apache-2.0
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
    def forward(self, **kwargs):
        return None, kwargs["input_ids"] + 1, None


@pytest.fixture
def setup(monkeypatch):
    from hcu_vllm_das.qwen4 import ple_prefetch as p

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
        return ids.float().unsqueeze(-1)

    table.start_prefetch, table.finalize_prefetch, table.sync_lookup = start, finish, sync
    owner = NS(ple_embedding=emb)
    ctx = NS(no_compile_layers={"ple": owner}, cudagraph_runtime_mode=p.CUDAGraphMode.NONE)
    monkeypatch.setattr(p, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(p.ple_layer, "qwen4_exp_amd_ple_ngram_ids",
                        lambda x, starts, context, ids, name: ids.copy_(x[:, None]))
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: NS(gcnArchName="gfx936"))
    backbone = NS(start_layer=0, end_layer=2, layers=[Previous(), NS(ple=owner)])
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
    for n in (3, 1, 7):
        events.clear()
        x = torch.arange(n) + n
        prev(input_ids=x, query_start_loc=x, ngram_context=x)
        events.append("decoder")
        result = emb(x, x, x)
        assert events == (["decoder", "sync"] if mode == "PIECEWISE" else ["start", "decoder", "finish"])
        torch.testing.assert_close(result, x[:, None].expand(-1, 2).float())
        with pytest.raises(RuntimeError, match="lookahead"):
            emb(x, x, x)
