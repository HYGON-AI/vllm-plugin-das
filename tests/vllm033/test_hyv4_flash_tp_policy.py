# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for HY4 constructor decisions and optional leaves."""
from types import ModuleType, SimpleNamespace as NS
from unittest.mock import Mock
import sys

import pytest
import torch


@pytest.mark.parametrize("mode", ["uniform", "mixed_arch", "mixed_cu", "off", "one_off"])
def test_dfly_tp4_agreement_at_init(monkeypatch, mode):
    from hcu_vllm_das.models.hy_v4_flash import dfly, dfly_compat

    group = object()
    props = NS()
    votes = []

    def vote(value, op, group):
        assert group is tp.cpu_group and op == torch.distributed.ReduceOp.MIN
        assert value.device.type == "cpu" and value.numel() == 1
        votes.append(value.item())
        if mode != "uniform":
            value.zero_()

    tp = NS(cpu_group=group)
    monkeypatch.setattr("vllm.distributed.get_tp_group", lambda: tp)
    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda *a: props)
    monkeypatch.setattr(dfly, "is_hcu_platform", lambda: True)
    monkeypatch.setattr(dfly_compat, "validate_dfly_runtime", lambda cfg: None)
    monkeypatch.setattr(dfly, "HYV4DFlyModel", lambda **kw: NS(config=NS(vocab_size=120832)))
    monkeypatch.setattr(dfly, "LogitsProcessor", lambda n: NS(
        org_vocab_size=n, scale=1.0, soft_cap=None, logits_as_input=False,
        get_top_tokens=lambda head, x: "local"))
    cfg = NS(parallel_config=NS(tensor_parallel_size=4))
    for rank in range(4):
        props.gcnArchName = "gfx938" if mode == "mixed_arch" and rank == 3 else "gfx936"
        props.multi_processor_count = 64 if mode == "mixed_cu" and rank == 3 else 80
        monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
        if mode == "off" or (mode == "one_off" and rank == 3):
            monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
        model = dfly.HYV4DFlyForCausalLM(vllm_config=cfg)
        model.lm_head = NS(tp_size=4, org_vocab_size=120832, num_embeddings=120832,
                           num_embeddings_per_partition=30208)
        model.compute_logits = lambda x: NS(argmax=lambda dim: "full")
        assert len(votes) == rank + 1
        assert votes[-1] == int(mode == "uniform" or (rank != 3 and mode != "off"))
        for rows in (1, 4, 7, 17, 32, 128):
            x = NS(shape=(rows, 3072), dtype=torch.bfloat16)
            assert model.greedy_draft_tokens(x) == ("local" if mode == "uniform" else "full")
        assert len(votes) == rank + 1


@pytest.mark.parametrize("enabled", [False, True])
def test_master_binds_optional_leaves_once(monkeypatch, enabled):
    from hcu_vllm_das.models.hy_v4_flash import aiter_w4a8_moe as moe, quantization, swa

    def leaf(name, fn):
        mod = ModuleType(name)
        op = Mock()
        setattr(mod, fn, op)
        monkeypatch.setitem(sys.modules, name, mod)
        return op

    routes = leaf("hcu_vllm_das.moe.packed_routes", "prepare_routes")
    window = leaf("hcu_vllm_das.models.hy_v4_flash.window_rows", "write_window_rows")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1" if enabled else "off")
    monkeypatch.setattr("vllm.config.get_current_vllm_config", lambda: NS())
    monkeypatch.setattr(quantization, "_validate_aiter_w4a8_weight_residency", lambda cfg: False)
    monkeypatch.setattr(moe.HYV4FlashChannelW4A8Method, "create_weights", lambda *a: None)
    cls = moe.HYV4FlashAiterW4A8Method
    method = cls.__new__(cls)
    method.moe = NS(moe_backend="aiter", moe_parallel_config=NS(use_ep=False))
    method.create_weights(None)
    buffer = torch.empty(2, 2048, dtype=torch.int32)
    indexer = swa.FlashWindowIndexer(512, buffer, "attn")
    meta = NS(seq_lens=torch.tensor([2], dtype=torch.int32), num_actual_tokens=2,
              query_start_loc=torch.tensor([0, 2], dtype=torch.int32))
    monkeypatch.setattr(swa, "get_forward_context", lambda: NS(attn_metadata={"attn": meta}))
    monkeypatch.setattr(swa, "is_hcu_platform", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda d: NS(gcnArchName="gfx936"))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0" if enabled else "1")
    x = torch.ones(2, 1536)
    ids = torch.arange(16).repeat(2, 1)
    result = method._prepare_routes(x, torch.ones(2, 16), ids, 512)
    output = indexer(x, None, None)
    assert method.moe.moe_backend == "aiter"
    assert routes.call_count == window.call_count == int(enabled)
    if not enabled:
        assert torch.equal(result[2], ids)
        assert torch.equal(output, swa.window_indices(torch.arange(2), 512, 2048))
