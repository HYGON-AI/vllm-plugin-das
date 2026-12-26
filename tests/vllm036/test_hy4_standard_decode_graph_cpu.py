# SPDX-License-Identifier: Apache-2.0
"""Startup and DP ownership policy; not distributed Graph qualification."""
from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch
from vllm.config import CompilationMode, CUDAGraphMode


def config():
    return NS(
        model_config=NS(
            hf_config=NS(model_type="hy_v4", hy4_standard_vl=True),
            dtype=torch.bfloat16, enforce_eager=False,
            multimodal_config=NS(get_limit_per_prompt=lambda modality: 0),
        ),
        parallel_config=NS(
            tensor_parallel_size=1, pipeline_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            data_parallel_size=16, data_parallel_rank=0,
            enable_expert_parallel=True, all2all_backend="deepep_low_latency",
            enable_dbo=False, enable_eplb=False, enable_elastic_ep=False,
        ),
        compilation_config=NS(mode=CompilationMode.NONE,
                              cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE),
        speculative_config=NS(method="dfly", enforce_eager=True,
                              draft_model_config=NS(enforce_eager=True)),
        cache_config=NS(cache_dtype="auto"),
        use_v2_model_runner=True, lora_config=None,
        attention_config=NS(hisparse_config=None),
        kv_transfer_config=NS(kv_connector="MooncakeConnector",
            kv_connector_module_path="hcu_vllm_das.hy4_pcp_mooncake",
            kv_role="kv_consumer"),
    )


def policy():
    from hcu_vllm_das.models.hy4_standard import decode_graph
    return decode_graph


def enable(monkeypatch):
    monkeypatch.setenv("HCU_VLLM_HY4_STANDARD_DECODE_GRAPH", "1")
    monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "1")


def test_optin_accepts_target_mixed_graph_with_independent_eager_draft(monkeypatch):
    enable(monkeypatch)
    cfg = config()
    before = deepcopy(vars(cfg.parallel_config))
    assert policy().requested(cfg.model_config, cfg.parallel_config)
    assert policy().enabled(cfg)
    from hcu_vllm_das.models.hy4_standard.pd_policy import classify_standard_hy4_role
    assert classify_standard_hy4_role(cfg) == "decode"
    from hcu_vllm_das.models.hy4_standard import model
    model.require_execution_mode(cfg)
    assert vars(cfg.parallel_config) == before


@pytest.mark.parametrize("change", [
    "unset", "child_off", "breakable_off", "identity", "dtype", "mm",
    "tp", "pcp", "dp", "ep", "ht", "dbo", "eplb", "elastic", "rank",
    "compile", "full_only", "piecewise_only", "runner", "lora", "hisparse",
    "method", "draft_graph", "draft_config_graph", "producer", "connector", "kv",
])
def test_unqualified_graph_configs_are_rejected(monkeypatch, change):
    enable(monkeypatch)
    cfg = config()
    if change == "unset": monkeypatch.delenv("HCU_VLLM_HY4_STANDARD_DECODE_GRAPH")
    if change == "child_off": monkeypatch.setenv("HCU_VLLM_HY4_STANDARD_DECODE_GRAPH", "0")
    if change == "breakable_off": monkeypatch.setenv("VLLM_USE_BREAKABLE_CUDAGRAPH", "0")
    if change == "identity": cfg.model_config.hf_config.hy4_standard_vl = False
    if change == "dtype": cfg.model_config.dtype = torch.float16
    if change == "mm": cfg.model_config.multimodal_config.get_limit_per_prompt = lambda modality: 1
    if change == "tp": cfg.parallel_config.tensor_parallel_size = 2
    if change == "pcp": cfg.parallel_config.prefill_context_parallel_size = 16
    if change == "dp": cfg.parallel_config.data_parallel_size = 8
    if change == "ep": cfg.parallel_config.enable_expert_parallel = False
    if change == "ht": cfg.parallel_config.all2all_backend = "deepep_high_throughput"
    if change == "dbo": cfg.parallel_config.enable_dbo = True
    if change == "eplb": cfg.parallel_config.enable_eplb = True
    if change == "elastic": cfg.parallel_config.enable_elastic_ep = True
    if change == "rank": cfg.parallel_config.data_parallel_rank = 16
    if change == "compile": cfg.compilation_config.mode = CompilationMode.VLLM_COMPILE
    if change == "full_only": cfg.compilation_config.cudagraph_mode = CUDAGraphMode.FULL
    if change == "piecewise_only": cfg.compilation_config.cudagraph_mode = CUDAGraphMode.PIECEWISE
    if change == "runner": cfg.use_v2_model_runner = False
    if change == "lora": cfg.lora_config = object()
    if change == "hisparse": cfg.attention_config.hisparse_config = object()
    if change == "method": cfg.speculative_config.method = "mtp"
    if change == "draft_graph": cfg.speculative_config.enforce_eager = False
    if change == "draft_config_graph": cfg.speculative_config.draft_model_config.enforce_eager = False
    if change == "producer": cfg.kv_transfer_config.kv_role = "kv_producer"
    if change == "connector": cfg.kv_transfer_config.kv_connector_module_path = "foreign"
    if change == "kv": cfg.cache_config.cache_dtype = "fp8_ds_mla"
    assert not policy().enabled(cfg)
    from hcu_vllm_das.models.hy4_standard import model
    with pytest.raises(ValueError):
        model.require_execution_mode(cfg)


def test_default_eager_execution_remains_available(monkeypatch):
    monkeypatch.delenv("HCU_VLLM_HY4_STANDARD_DECODE_GRAPH", raising=False)
    cfg = config()
    cfg.model_config.enforce_eager = True
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE
    from hcu_vllm_das.models.hy4_standard import model
    model.require_execution_mode(cfg)


@pytest.mark.parametrize("rank,local_reqs", [(0, 0), (3, 2), (15, 7)])
def test_existing_target_graph_consensus_covers_eager_local_draft(rank, local_reqs):
    from hcu_vllm_das.models.hy_v4_flash.dfly_topology import validate_rank_local_dfly_step
    state = NS(eager=False, num_reqs=7, num_tokens_across_dp=[56] * 16)
    validate_rank_local_dfly_step(16, rank, state, local_reqs=local_reqs,
                                  dummy_run=False, allow_graph_target=True)
    with pytest.raises(ValueError):
        validate_rank_local_dfly_step(16, rank, state, local_reqs=local_reqs,
                                      dummy_run=False)


@pytest.mark.parametrize("state", [None, NS(eager=False, num_reqs=7, num_tokens_across_dp=[56]*8)])
def test_optin_still_requires_valid_target_consensus(state):
    from hcu_vllm_das.models.hy_v4_flash.dfly_topology import validate_rank_local_dfly_step
    with pytest.raises(ValueError):
        validate_rank_local_dfly_step(16, 0, state, local_reqs=0,
                                      dummy_run=False, allow_graph_target=True)


def test_graph_draft_topology_requires_explicit_allowance(monkeypatch):
    enable(monkeypatch)
    cfg = config()
    from hcu_vllm_das.models.hy_v4_flash.dfly_topology import (
        make_rank_local_draft_parallel, validate_standard_dfly_runtime_parallel,
    )
    target = cfg.parallel_config
    target.is_moe_model = True
    draft = make_rank_local_draft_parallel(target)
    validate_standard_dfly_runtime_parallel(draft, target, enforce_eager=False,
                                           allow_decode_graph=True)
    with pytest.raises(ValueError):
        validate_standard_dfly_runtime_parallel(draft, target, enforce_eager=False)
