"""Real official class/seam wiring; CPU only, not device acceptance."""
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_adapter.bridges import vllm_cli
from hcu_adapter.kernels import pcp_fork
from hcu_vllm_das import v41_pcp as binding
from hcu_vllm_das.models import v41_pcp as model
from test_pcp_merge_contracts import config
from test_pcp_merge_contracts import prefill_runtime_targets, publication  # noqa: F401


@pytest.fixture
def split(monkeypatch):
    monkeypatch.setenv('VLLM_HCU_DSV41_PCP_ATTENTION', '1')
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'native')
    monkeypatch.setenv('HCU_VLLM_FP4_INDEXER_IMPL', 'stock')
    monkeypatch.delenv('HCU_DISABLE_OPS', raising=False)
    cfg = config()
    cfg.additional_config = {'hcu_layer_split': {'enabled': True}}
    cfg.model_config.hf_config.kv_source_layer_ids = [2, 8, 14, 20]
    return cfg


def test_actual_model_selector_uses_plugin_subclass_only_when_enabled(split, monkeypatch):
    from hcu_vllm_das.v41_pcp_layer_split import HcuV41PcpAttention
    assert model.select_attention(split) is HcuV41PcpAttention
    from hcu_vllm_das.v41_pcp_layer_split import LayerSplitAttentionMixin
    assert HcuV41PcpAttention.__bases__ == (LayerSplitAttentionMixin, pcp_fork.build_classes()['attention'])
    assert HcuV41PcpAttention.forward is pcp_fork.build_classes()['attention'].forward
    split.additional_config = {}
    assert model.select_attention(split) is pcp_fork.build_classes()['attention']


@pytest.fixture
def cold_w4a8_pcp8(split, publication, monkeypatch):
    from hcu_adapter.bridges import vllm_kv_cache
    from hcu_adapter.infra import hcu_config
    from hcu_adapter.kernels import pcp_rope_policy

    # Start with empty registries. Let 0.36 activation decide PCP ownership.
    monkeypatch.setattr(vllm_cli, '_switches', {})
    monkeypatch.setattr(pcp_fork, '_automatic_defaults', False)
    monkeypatch.setattr(vllm_kv_cache, '_provider', None)
    monkeypatch.setattr(hcu_config, 'load', lambda: {'ops': {}, 'overrides': {}})
    monkeypatch.setattr(pcp_rope_policy, '_process_arch', lambda _pid: 'gfx936')
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    monkeypatch.delenv('HCU_VLLM_FP4_INDEXER_IMPL')
    split.model_config.quantization = 'hcu_dsv41_ct_w4a8'
    split.model_config.hf_text_config = NS(
        model_type='deepseek_v41_text', num_hidden_layers=40, hidden_size=5120,
    )
    return split, publication


@pytest.mark.parametrize('width', [4, 8])
def test_v036_cold_cli_layer_split_defaults(cold_w4a8_pcp8, monkeypatch, width):
    from hcu_vllm_das.v41_pcp_layer_split import HcuV41PcpAttention

    cfg, (activation, context, selected, models) = cold_w4a8_pcp8
    monkeypatch.delenv('VLLM_HCU_DSV41_PCP_ATTENTION')
    monkeypatch.delenv('HCU_VLLM_PCP_IMPL')
    monkeypatch.setattr(sys, 'argv', ['vllm', 'serve', 'model', '--enable-layer-split'])
    cfg.parallel_config.prefill_context_parallel_size = width
    activation.activate_extension(context)
    assert len(selected) == 1
    assert activation._key(models.models[activation._ARCH]) == activation._PLUGIN
    vllm_cli.validate_config_switches(cfg)
    assert model.select_attention(cfg) is HcuV41PcpAttention
    cfg.additional_config = {}
    assert not activation.pcp_enabled_for(cfg)


@pytest.mark.parametrize('key,value', [
    ('VLLM_HCU_DSV41_PCP_ATTENTION', '0'), ('HCU_VLLM_PCP_IMPL', 'stock'),
    ('HCU_DISABLE_OPS', 'vllm_pcp'), ('VLLM_HCU_USE_CUSTOM_OPS', '0'),
])
def test_v036_cold_layer_split_honors_disable(cold_w4a8_pcp8, monkeypatch, key, value):
    cfg, (activation, context, _, _) = cold_w4a8_pcp8
    monkeypatch.delenv('VLLM_HCU_DSV41_PCP_ATTENTION')
    monkeypatch.delenv('HCU_VLLM_PCP_IMPL')
    monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, 'argv', ['vllm', 'serve', 'model', '--enable-layer-split'])
    activation.activate_extension(context)
    with pytest.raises(ValueError, match='Layer Split'):
        vllm_cli.validate_config_switches(cfg)


def test_v036_cold_layer_split_rejects_implicit_pcp(cold_w4a8_pcp8, monkeypatch):
    cfg, (activation, context, selected, _) = cold_w4a8_pcp8
    monkeypatch.delenv('VLLM_HCU_DSV41_PCP_ATTENTION')
    monkeypatch.delenv('HCU_VLLM_PCP_IMPL')
    activation.activate_extension(context)
    assert not selected
    with pytest.raises(ValueError, match='Layer Split requires native PCP'):
        vllm_cli.validate_config_switches(cfg)


def test_v036_cold_layer_split_rejects_graph_producer(cold_w4a8_pcp8):
    """The producer's PCP cache writes require eager execution on v0.36."""
    cfg, (activation, context, _, _) = cold_w4a8_pcp8
    cfg.model_config.enforce_eager = False
    activation.activate_extension(context)
    with pytest.raises(ValueError, match='DSA layer split requires eager execution'):
        vllm_cli.validate_config_switches(cfg)


def test_v036_cold_layer_split_selects_explicit_native_pcp(cold_w4a8_pcp8):
    from hcu_vllm_das.v41_pcp_layer_split import HcuV41PcpAttention

    cfg, (activation, context, selected, models) = cold_w4a8_pcp8
    activation.activate_extension(context)
    assert len(selected) == 1
    assert activation._key(models.models[activation._ARCH]) == activation._PLUGIN
    vllm_cli.validate_config_switches(cfg)
    assert model.select_attention(cfg) is HcuV41PcpAttention


@pytest.mark.parametrize('width', [4, 8])
def test_serving_profile_allows_layer_split_with_both_pcp_variables_unset(split, monkeypatch, width):
    from hcu_vllm_das import v41_pcp_activation as activation
    from hcu_vllm_das.v41_pcp_layer_split import HcuV41PcpAttention

    monkeypatch.delenv('VLLM_HCU_DSV41_PCP_ATTENTION')
    monkeypatch.delenv('HCU_VLLM_PCP_IMPL')
    monkeypatch.setattr(pcp_fork, '_automatic_defaults', True)
    monkeypatch.setattr(activation, '_state', None)
    split.parallel_config.prefill_context_parallel_size = width
    split.parallel_config.tensor_parallel_size = 1
    split.parallel_config.enable_expert_parallel = True
    split.model_config.hf_text_config = NS(
        model_type='deepseek_v41_text', num_hidden_layers=40, hidden_size=5120,
    )
    assert model.select_attention(split) is HcuV41PcpAttention
    for key, value in [('VLLM_HCU_USE_CUSTOM_OPS', '0'),
                       ('VLLM_HCU_DSV41_PCP_ATTENTION', '0'),
                       ('HCU_DISABLE_OPS', 'vllm_pcp')]:
        with monkeypatch.context() as context:
            context.setenv(key, value)
            with pytest.raises(ValueError, match='Layer Split'):
                model.select_attention(split)
    with monkeypatch.context() as context:
        context.setattr(split, 'additional_config', {})
        assert not activation.pcp_enabled_for(split)
    monkeypatch.setenv('HCU_VLLM_PCP_IMPL', 'stock')
    with pytest.raises(ValueError, match='requires native PCP'):
        model.select_attention(split)


@pytest.mark.parametrize('name,value', [
    ('HCU_VLLM_PCP_IMPL', 'stock'), ('HCU_DISABLE_OPS', 'vllm_pcp'),
    ('VLLM_HCU_DSV41_PCP_ATTENTION', '0'),
])
def test_incompatible_policy_cannot_silently_select_unsharded_model(split, monkeypatch, name, value):
    monkeypatch.setenv(name, value)
    with pytest.raises(ValueError, match='Layer Split'):
        model.select_attention(split)


def test_fp4_policy_cannot_bypass_disabled_pcp(split, monkeypatch):
    from hcu_vllm_das.adapter_api import adapter_module

    fp4 = adapter_module('fp4_indexer')
    monkeypatch.setattr(fp4, 'selected', lambda: True)
    monkeypatch.setenv('HCU_DISABLE_OPS', 'vllm_pcp')
    with pytest.raises(ValueError, match='native PCP'):
        model.select_attention(split)


def test_layer_split_requires_real_pcp_and_source_layers(split):
    split.parallel_config.prefill_context_parallel_size = 1
    with pytest.raises(ValueError, match='PCP>1'):
        model.select_attention(split)


def test_transfer_hook_keeps_official_guards_and_requires_owner_protocol(split, monkeypatch):
    binding.bind_adapter_classes()
    split.kv_transfer_config = NS(kv_connector='HcuLayerSplitMooncakeConnector',
        kv_connector_module_path='hcu_vllm_das.mooncake_layer_split', kv_role='kv_producer')
    assert binding.validate_config(split)
    assert pcp_fork.validate_config(split)  # Also called inside base constructors.
    split.speculative_config = NS(method='eagle')
    with pytest.raises(ValueError, match='supports DSpark speculative decoding only'):
        pcp_fork.validate_config(split)
    split.speculative_config = None
    split.kv_transfer_config.kv_role = 'kv_consumer'
    with pytest.raises(ValueError, match='producer'):
        pcp_fork.validate_config(split)
    split.kv_transfer_config.kv_role = 'kv_producer'
    split.additional_config = {}
    with pytest.raises(ValueError, match='replicated-cache'):
        pcp_fork.validate_config(split)


def test_empty_rank_collectives_precede_official_query_filter(split, monkeypatch):
    from hcu_vllm_das import v41_pcp_layer_split as impl
    from vllm.models.deepseek_v41.amd import rocm
    events = []
    obj = object.__new__(impl.HcuV41PcpAttention)
    torch.nn.Module.__init__(obj)
    obj.swa_cache_layer = NS(prefix='swa')
    metadata = NS(attn_metadata={'swa': NS(num_decode_tokens=0, num_prefill_tokens=0)})
    monkeypatch.setattr(impl, 'get_forward_context', lambda: metadata)
    monkeypatch.setattr(binding, 'get_forward_context', lambda: metadata)
    monkeypatch.setattr(obj, '_broadcast_compressed_cache', lambda: events.append('main'))
    monkeypatch.setattr(obj, '_broadcast_swa_cache', lambda: events.append('swa'))
    monkeypatch.setattr(rocm.DeepseekV41ROCMAiterMLAAttention, 'forward_mqa',
                        lambda *args: pytest.fail('empty rank ran native attention'))
    q = torch.ones(2, 1, 4)
    output = torch.full_like(q, 999)
    obj.forward_mqa(q, q, torch.arange(2), output)
    assert events == ['main', 'swa']
    assert torch.count_nonzero(output) == 0


def test_new_profile_worker_delegates_cache_localization(split, monkeypatch):
    from hcu_adapter.bridges.vllm_worker import Worker
    from hcu_vllm_das.dsv41.worker import HcuDSV41PcpWorker
    worker = object.__new__(HcuDSV41PcpWorker)
    worker.vllm_config = split
    calls = []
    cache, result = object(), object()

    def initialize(self, config):
        calls.append((self, config))
        return result

    monkeypatch.setattr(Worker, "initialize_from_config", initialize)
    assert worker.initialize_from_config(cache) is result
    assert calls == [(worker, cache)]


def test_replay_admits_auto_official_deepgemm_and_pcp8_megamoe(split, monkeypatch):
    from compressed_tensors.quantization import QuantizationStrategy
    from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig, FusedMoEParallelConfig
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.fused_moe.config import RoutingMethodType
    from hcu_vllm_das.quantization.channel_fp8_moe import (
        create_channel_fp8_moe_method, HcuDSV41ChannelFP8MoEMethod)
    parallel = FusedMoEParallelConfig(tp_size=1, pcp_size=8, dp_size=1, ep_size=8,
        tp_rank=0, pcp_rank=0, dp_rank=0, ep_rank=0, sp_size=1,
        use_ep=True, all2all_backend='deepep_high_throughput', enable_eplb=False)
    moe = FusedMoEConfig(num_experts=384, experts_per_token=6, hidden_dim=5120,
        intermediate_size=2304, num_local_experts=48, num_logical_experts=384,
        activation=MoEActivation.SILU, device='cpu', routing_method=RoutingMethodType.Default,
        moe_parallel_config=parallel, in_dtype=torch.bfloat16, moe_backend='auto',
        max_num_tokens=32768)
    weights = NS(strategy=QuantizationStrategy.CHANNEL, num_bits=8,
                 type='float', dynamic=False, block_structure=None)
    inputs = NS(strategy=QuantizationStrategy.TOKEN, num_bits=8, type='float', dynamic=True)
    split.cache_config.swa_bounded_replay = True
    split.parallel_config.expert_placement_strategy = 'linear'
    monkeypatch.setattr('vllm.config.get_current_vllm_config', lambda: split)
    method = create_channel_fp8_moe_method(weights, inputs, moe)
    assert type(method) is HcuDSV41ChannelFP8MoEMethod
    assert method._backend_mode == 'ht' and method._config is split
    from hcu_vllm_das.moe import dsv41_megamoe
    monkeypatch.setattr(dsv41_megamoe, 'get_current_vllm_config', lambda: split)
    moe.moe_backend = 'deep_gemm'
    from hcu_vllm_das.moe.dsv41_deepgemm import HcuDSV41DeepGemmMethod
    assert type(create_channel_fp8_moe_method(weights, inputs, moe)) is HcuDSV41DeepGemmMethod
    moe.moe_backend = 'deep_gemm_mega_moe'
    method = create_channel_fp8_moe_method(weights, inputs, moe)
    assert type(method) is dsv41_megamoe.HcuDSV41MegaMoEMethod
    parallel.ep_size = 4
    with pytest.raises(ValueError, match='PCP8/EP8'):
        create_channel_fp8_moe_method(weights, inputs, moe)
