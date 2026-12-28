from dataclasses import replace
import pytest
from test_aiter_int8_public import config
from hcu_vllm_das.moe import int8_experts as owner
from vllm.model_executor.layers.fused_moe.config import FusedMoEParallelConfig


def make_config():
    parallel = replace(FusedMoEParallelConfig.make_no_parallel(), use_ep=True, ep_size=8)
    return config(num_experts=256, num_logical_experts=256, num_local_experts=32,
                  hidden_dim=3072, intermediate_size=1536, experts_per_token=8,
                  moe_parallel_config=parallel)


def test_minimax_ep8_geometry(monkeypatch):
    monkeypatch.setattr(owner, '_device_architecture', lambda *a: 'gfx936')
    assert owner.config_rejection(make_config()) is None


@pytest.mark.parametrize('field,value', [('num_local_experts',128), ('hidden_dim',2048), ('intermediate_size_per_partition',512), ('experts_per_token',4)])
def test_other_geometries_remain_rejected(monkeypatch,field,value):
    monkeypatch.setattr(owner, '_device_architecture', lambda *a: 'gfx936')
    cfg=make_config();setattr(cfg,field,value)
    assert owner.config_rejection(cfg) is not None


@pytest.mark.parametrize('field,value', [('dp_size',2),('pcp_size',2),('sp_size',2),('enable_eplb',True),('tp_size',2),('all2all_backend','deepep_low_latency')])
def test_other_topologies_remain_rejected(monkeypatch,field,value):
    monkeypatch.setattr(owner, '_device_architecture', lambda *a: 'gfx936')
    cfg=make_config();setattr(cfg.moe_parallel_config,field,value)
    assert owner.config_rejection(cfg) is not None
