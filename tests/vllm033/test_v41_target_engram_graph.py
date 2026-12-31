# SPDX-License-Identifier: Apache-2.0
"""Admission and staging for the INT4 PCP1 target. No device required."""

from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CUDAGraphMode

from hcu_vllm_das import v41_pcp_activation as activation
from hcu_vllm_das import v41_target_engram as target


@pytest.fixture
def cfg(monkeypatch):
    monkeypatch.setattr(activation, "_state", None)
    monkeypatch.delenv(activation._HOST_FLAG, raising=False)
    return NS(
        parallel_config=NS(prefill_context_parallel_size=1,
                           decode_context_parallel_size=1, pipeline_parallel_size=1,
                           tensor_parallel_size=1, data_parallel_size=8,
                           enable_eplb=False, enable_elastic_ep=False, enable_dbo=False),
        engram_config=NS(cpu_offload=True, dp_shared_memory=False, use_thp=False,
                         embedding_across_dp=True),
        model_config=NS(enforce_eager=False, hf_config=NS(engram_layer_ids=[1, 14])),
        use_v2_model_runner=True, lora_config=None,
        compilation_config=NS(cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE),
        quant_config=NS(engram_embed_int4=True),
    )


@pytest.mark.parametrize("mode", [CUDAGraphMode.FULL_AND_PIECEWISE,
                                   CUDAGraphMode.FULL_DECODE_ONLY, CUDAGraphMode.FULL])
def test_int4_decode_graph_requires_opt_in(cfg, mode, monkeypatch):
    cfg.compilation_config.cudagraph_mode = mode
    assert not target.use_host_target(cfg)
    monkeypatch.setenv(activation._HOST_FLAG, "0")
    assert not target.use_host_target(cfg)
    monkeypatch.setenv(activation._HOST_FLAG, "1")
    assert target.use_host_target(cfg)
    assert cfg.compilation_config.cudagraph_mode is mode
    assert cfg.model_config.enforce_eager is False


def test_native_and_explicit_eager_unchanged(cfg, monkeypatch):
    cfg.quant_config.engram_embed_int4 = False
    assert not target.use_host_target(cfg)
    monkeypatch.setenv(activation._HOST_FLAG, "1")
    with pytest.raises(ValueError):
        target.use_host_target(cfg)
    cfg.model_config.enforce_eager = True
    assert target.use_host_target(cfg)
    cfg.quant_config = None
    assert target.use_host_target(cfg)
    cfg.parallel_config.prefill_context_parallel_size = 8
    assert not target.use_host_target(cfg)


def test_int4_requires_owned_model_and_layers(cfg, monkeypatch):
    assert not target.use_host_target(cfg)
    monkeypatch.setenv(activation._HOST_FLAG, "1")
    cfg.model_config.hf_config.engram_layer_ids = []
    assert not target.use_host_target(cfg)


@pytest.mark.parametrize("section,key,value", [
    ("engram_config", "dp_shared_memory", True),
    ("engram_config", "use_thp", True),
    ("engram_config", "cpu_offload", False),
    ("engram_config", "embedding_across_dp", False),
    ("parallel_config", "pipeline_parallel_size", 2),
    ("parallel_config", "decode_context_parallel_size", 2),
    ("parallel_config", "tensor_parallel_size", 2),
    ("parallel_config", "enable_dbo", True),
    ("parallel_config", "enable_eplb", True),
    ("parallel_config", "enable_elastic_ep", True),
    ("compilation_config", "cudagraph_mode", None),
    ("compilation_config", "cudagraph_mode", CUDAGraphMode.NONE),
    (None, "quant_config", None),
    (None, "quant_config", NS()),
    ("quant_config", "engram_embed_int4", 1),
    ("compilation_config", "cudagraph_mode", CUDAGraphMode.PIECEWISE),
    (None, "use_v2_model_runner", False),
    (None, "lora_config", object()),
])
def test_invalid_host_contract_still_rejected(cfg, monkeypatch, section, key, value):
    monkeypatch.setenv(activation._HOST_FLAG, "1")
    setattr(getattr(cfg, section) if section else cfg, key, value)
    with pytest.raises(ValueError):
        target.use_host_target(cfg)


def test_host_flag_cannot_override_runner_requirement(cfg, monkeypatch):
    monkeypatch.setenv(activation._HOST_FLAG, "1")
    cfg.use_v2_model_runner = False
    cfg.model_config.enforce_eager = True
    with pytest.raises(ValueError, match="MRV2"):
        target.use_host_target(cfg)
    cfg.use_v2_model_runner = True
    assert target.use_host_target(cfg)


def test_reuse_staging_across_different_token_counts():
    layer = object.__new__(target.HcuV41HostEngram)
    torch.nn.Module.__init__(layer)
    calls = []

    def lookup(ids, out):
        calls.append(out.data_ptr())
        out.fill_(ids[0, 0].item())

    layer.embed_tokens = NS(dp_size=8, part_n_hash_cols=3, lookup=lookup)
    layer._init_staging(24, 256)
    assert layer._prefetch_stream is None and layer._prefetch_done is None
    for n in (192, 48, 144, 192):
        layer.prepare_embeddings(torch.full((n, 24), n, dtype=torch.int32))
        assert torch.all(layer.staged_rows[:n] == n)
    assert calls == [layer.staged_rows.data_ptr()] * 4
