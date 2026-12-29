"""CPU ownership and failure ordering; communication/GEMM leaves are doubled."""

from copy import deepcopy
from types import SimpleNamespace as NS

import pytest
import torch

from hcu_vllm_das.models.hy_v4_flash import deepep_ht_runtime as runtime


def configuration(dp=4):
    return NS(model_config=NS(enforce_eager=True, quantization='compressed-tensors',
            hf_text_config=NS(model_type='hy_v4_flash', flash_deepep_ht=True,
                num_attention_heads=32, n_routed_experts=512),
            multimodal_config=NS(language_model_only=True)),
        parallel_config=NS(tensor_parallel_size=2, data_parallel_size=dp, data_parallel_size_local=dp,
            data_parallel_rank=0, enable_expert_parallel=True, all2all_backend='deepep_high_throughput',
            pipeline_parallel_size=1, prefill_context_parallel_size=1, decode_context_parallel_size=1,
            enable_dbo=False, enable_eplb=False, enable_elastic_ep=False, use_sequence_parallel_moe=False,
            enable_fault_tolerance=False, use_ubatching=False, eplb_config=NS(num_redundant_experts=0)),
        kernel_config=NS(moe_backend='deep_gemm'), use_v2_model_runner=True,
        speculative_config=None, kv_transfer_config=None, lora_config=None, offload_config=None,
        attention_config=NS(hisparse_config=None),
        scheduler_config=NS(max_num_batched_tokens=512, max_num_scheduled_tokens=512))


def expert_config(cfg, actual):
    return NS(moe_parallel_config=actual, moe_backend='deep_gemm', num_experts=512,
        num_logical_experts=512, num_local_experts=512 // actual.ep_size, hidden_dim=1536,
        intermediate_size=1536, experts_per_token=16, in_dtype=torch.bfloat16,
        activation=NS(value='silu'), is_act_and_mul=True, has_bias=False, is_lora_enabled=False,
        swiglu_limit=10, swiglu_alpha=None, swiglu_beta=None, apply_router_weight_on_input=False,
        max_num_tokens=cfg.scheduler_config.max_num_batched_tokens)


@pytest.mark.parametrize('dp', [2, 4])
def test_core_ep_partition_keeps_full_experts(monkeypatch, dp):
    from vllm.model_executor.layers.fused_moe import config as core

    cfg = configuration(dp)
    before = deepcopy(cfg)
    for rank in range(2 * dp):
        cfg.parallel_config.data_parallel_rank = rank // 2
        monkeypatch.setattr(core, 'get_dp_group', lambda: NS(rank_in_group=rank // 2))
        monkeypatch.setattr(core, 'get_tensor_model_parallel_rank', lambda: rank % 2)
        actual = core.FusedMoEParallelConfig.make(2, 1, dp, 1, cfg.parallel_config)
        assert (actual.tp_size, actual.dp_size, actual.ep_size, actual.ep_rank) == (1, dp, 2 * dp, rank)
        moe = expert_config(cfg, actual)
        runtime.validate_moe(cfg, moe)
        moe.intermediate_size //= 2
        with pytest.raises(ValueError, match='geometry'):
            runtime.validate_moe(cfg, moe)
    cfg.parallel_config.data_parallel_rank = 0
    assert cfg == before


@pytest.mark.parametrize('dp', [2, 4])
def test_real_core_hint_keeps_explicit_replicated_rows(monkeypatch, dp):
    from vllm.config.parallel import ParallelConfig
    from vllm.model_executor.layers.fused_moe import FusedMoEFactory, config as core

    cfg = configuration(dp)
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=2, data_parallel_size=dp,
        data_parallel_size_local=dp, enable_expert_parallel=True,
        all2all_backend='deepep_high_throughput')
    assert cfg.parallel_config.use_sequence_parallel_moe
    monkeypatch.setattr(core, 'get_dp_group', lambda: NS(rank_in_group=0))
    monkeypatch.setattr(core, 'get_tensor_model_parallel_rank', lambda: 0)
    factory = FusedMoEFactory.__globals__['make_parallel_config']
    actual = factory(tp_size=2, dp_size=dp, pcp_size=1,
                     is_sequence_parallel=False, parallel_config=cfg.parallel_config)
    runtime.validate_moe(cfg, expert_config(cfg, actual))
    assert not actual.is_sequence_parallel
    actual.sp_size = 2
    with pytest.raises(ValueError, match='geometry'):
        runtime.validate_moe(cfg, expert_config(cfg, actual))


@pytest.mark.parametrize('dp', [2, 4])
def test_actual_latent_constructor_admits_ht_before_owned_factory(monkeypatch, dp):
    from vllm.config.parallel import ParallelConfig
    from hcu_vllm_das.models.hy_v4_flash import core_moe

    cfg = configuration(dp)
    cfg.parallel_config = ParallelConfig(tensor_parallel_size=2, data_parallel_size=dp,
        data_parallel_size_local=dp, enable_expert_parallel=True,
        all2all_backend='deepep_high_throughput')
    assert cfg.parallel_config.use_sequence_parallel_moe
    monkeypatch.setattr(core_moe, 'get_current_vllm_config', lambda: cfg)
    monkeypatch.setattr(core_moe, '_check_quantization', lambda *a, **k: None)
    monkeypatch.setattr(core_moe, 'get_tensor_model_parallel_world_size', lambda: 2)
    monkeypatch.setattr(core_moe, 'get_ep_group', lambda: NS(
        device_group=NS(size=lambda: 2 * dp), rank_in_group=0))
    calls = []

    class Linear(torch.nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()

    class Experts(torch.nn.Module):
        def __init__(self, **kwargs):
            super().__init__()
            calls.append(kwargs)
            self.router = NS()

    monkeypatch.setattr(core_moe, 'GateLinear', Linear)
    monkeypatch.setattr(core_moe, 'ReplicatedLinear', Linear)
    monkeypatch.setattr(core_moe, 'FusedMoEFactory', Experts)
    model = NS(routed_expert_hidden_size=1536, hidden_size=3072,
        num_experts=512, num_experts_per_tok=16, num_shared_experts=0,
        expert_hidden_dim=1536, hidden_act='silu', route_norm=True,
        router_scaling_factor=1., swiglu_limit=10., sandwich_norm=False)
    result = core_moe.HYV4FlashMoE(model, None, 'language_model.model.layers.2.mlp')
    assert result.n_local_physical_experts == 512 // (2 * dp)
    assert len(calls) == 1 and calls[0]['hidden_size'] == calls[0]['intermediate_size'] == 1536
    assert calls[0]['reduce_results'] and not calls[0]['is_sequence_parallel']
    calls.clear()
    with pytest.raises(ValueError, match='EPLB'):
        core_moe.HYV4FlashMoE(model, None, enable_eplb=True)
    assert not calls


@pytest.mark.parametrize('section,field,value', [
    ('parallel_config', 'tensor_parallel_size', 3),
    ('parallel_config', 'data_parallel_size', 8),
    ('parallel_config', 'data_parallel_rank', 4),
    ('parallel_config', 'all2all_backend', 'deepep_low_latency'),
    ('parallel_config', 'enable_expert_parallel', False),
    ('parallel_config', 'pipeline_parallel_size', 2),
    ('parallel_config', 'prefill_context_parallel_size', 8),
    ('parallel_config', 'enable_dbo', True),
    ('parallel_config', 'use_ubatching', True),
    ('model_config', 'enforce_eager', False),
    ('kernel_config', 'moe_backend', 'aiter'),
    ('scheduler_config', 'max_num_batched_tokens', 8193),
    ('scheduler_config', 'max_num_scheduled_tokens', False),
    ('scheduler_config', 'max_num_scheduled_tokens', 0),
    ('scheduler_config', 'max_num_scheduled_tokens', -1),
    ('scheduler_config', 'max_num_scheduled_tokens', 512.0),
    ('scheduler_config', 'max_num_scheduled_tokens', 8193),
    ('attention_config', 'hisparse_config', object()),
])
def test_unowned_compositions_are_rejected(section, field, value):
    cfg = configuration()
    if field == 'enforce_eager':
        # Exercise graph admission with a non-producer config.
        cfg.compilation_config = None
        cfg.kernel_config.ir_op_priority = NS()
        cfg.parallel_config.data_parallel_size_local = cfg.parallel_config.data_parallel_size
    setattr(getattr(cfg, section), field, value)
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('field', ['speculative_config', 'kv_transfer_config', 'lora_config'])
def test_unqualified_features_rejected(field):
    cfg = configuration()
    setattr(cfg, field, NS(kv_connector='unsupported') if field == 'kv_transfer_config' else NS())
    with pytest.raises(ValueError):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('scheduled', [None, 1, 512])
def test_eager_accepts_default_or_explicit_schedule_without_mutation(scheduled):
    cfg = configuration()
    cfg.scheduler_config.max_num_scheduled_tokens = scheduled
    before = deepcopy(cfg.scheduler_config)
    runtime.validate_config(cfg)
    assert cfg.scheduler_config == before


def test_opt_in_is_exclusive():
    cfg = configuration()
    cfg.model_config.hf_text_config.flash_deepep_ht = 'true'
    with pytest.raises(ValueError, match='boolean'):
        runtime.requested(cfg.model_config)
    cfg.model_config.hf_text_config.flash_deepep_ht = True
    cfg.model_config.hf_text_config.flash_deepep_native1536 = True
    with pytest.raises(ValueError, match='exclusive'):
        runtime.validate_config(cfg)


@pytest.mark.parametrize('for_moe', [False, True])
def test_real_ct_selector_preserves_dense_recipe_and_local_ht_override(monkeypatch, for_moe):
    import vllm.config
    from vllm.model_executor.layers.fused_moe import RoutedExperts, config as core
    from hcu_vllm_das.models.hy_v4_flash import runtime as platform
    from hcu_vllm_das.models.hy_v4_flash.quantization import prepare_flash_quant_config
    from hcu_vllm_das.models.hy_v4_flash.deepep_ht_w4a8_moe import FlashDeepEPHTConfig, FlashDeepEPHTMethod
    from test_hyv4_flash_aiter_w4a8_selector import source

    cfg = configuration()
    monkeypatch.setattr(vllm.config, 'get_current_vllm_config', lambda: cfg)
    monkeypatch.setattr(platform, 'is_hcu_platform', lambda: True)
    # A CPU-only selector test must not initialize the vendor GPU runtime.
    import sys
    from hcu_vllm_das.moe import ct_w4a8_runtime
    monkeypatch.setitem(sys.modules, "lightop.fuse_silu_mul_quant",
                        NS(is_silu_clamp_product_rounding_available=lambda: True))
    ops = NS(pack=object, gemm_contiguous=object, clamp_quant=object)
    monkeypatch.setattr(ct_w4a8_runtime, 'get_ops', lambda: ops)
    original = source()
    serialized, targets = deepcopy(original.config), deepcopy(original.target_scheme_map)
    selected = prepare_flash_quant_config(NS(), original, for_moe=for_moe)
    assert original.config == serialized and original.target_scheme_map == targets
    if not for_moe:
        assert selected is original
        return
    assert type(selected) is FlashDeepEPHTConfig and selected is not original
    monkeypatch.setattr(core, 'get_dp_group', lambda: NS(rank_in_group=0))
    monkeypatch.setattr(core, 'get_tensor_model_parallel_rank', lambda: 0)
    actual = core.FusedMoEParallelConfig.make(2, 1, 4, 1, cfg.parallel_config)
    layer = RoutedExperts.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = expert_config(cfg, actual)
    layer.ckpt_gate_proj_name, layer.ckpt_up_proj_name, layer.ckpt_down_proj_name = 'gate_proj', 'up_proj', 'down_proj'
    method = selected.get_quant_method(layer, 'language_model.model.layers.2.mlp.experts')
    assert type(method) is FlashDeepEPHTMethod and not method.supports_eplb
    assert method.maybe_roundup_sizes(1536, 1536, torch.bfloat16, actual) == (1536, 1536)


def test_fp8_cannot_satisfy_explicit_ht_request(monkeypatch):
    import vllm.config
    from vllm.model_executor.layers.quantization.fp8 import Fp8Config
    from hcu_vllm_das.models.hy_v4_flash.quantization import prepare_flash_quant_config

    monkeypatch.setattr(vllm.config, 'get_current_vllm_config', configuration)
    with pytest.raises(ValueError, match='INT4/token INT8'):
        prepare_flash_quant_config(NS(), Fp8Config(is_checkpoint_fp8_serialized=True,
            activation_scheme='dynamic', weight_block_size=[128, 128]), for_moe=True)


def fixture(monkeypatch, *, failure=None):
    from hcu_vllm_das.models.hy_v4_flash import deepep_ht_w4a8_moe as module
    from hcu_vllm_das.moe import ct_w4a8_runtime as providers, ct_w4a8_prepare
    from vllm.model_executor.layers.fused_moe import config as core

    cfg = configuration()
    monkeypatch.setattr(core, 'get_dp_group', lambda: NS(rank_in_group=0))
    monkeypatch.setattr(core, 'get_tensor_model_parallel_rank', lambda: 0)
    actual = core.FusedMoEParallelConfig.make(2, 1, 4, 1, cfg.parallel_config)
    calls = []
    prepare = ct_w4a8_prepare.HcuCTHTPrepareAndFinalize.__new__(ct_w4a8_prepare.HcuCTHTPrepareAndFinalize)
    prepare.fixed_receive_tokens = None
    prepare.dp_size = 4
    prepare.num_dispatchers = lambda: 8
    prepare.buffer = NS(runtime=NS(get_num_rdma_ranks=lambda: 1))

    def make_prepare(moe, descriptor, routing, *, config):
        calls.append('prepare')
        assert config is cfg and routing == 'routing'
        assert descriptor.quant_dtype == torch.int8 and descriptor.per_act_token_quant
        if failure == 'prepare':
            raise RuntimeError('transport unavailable')
        return prepare

    def pack(provider):
        calls.append('pack')
        if failure == 'pack':
            raise RuntimeError('packing failed')
        method._packed.state = 'ready'

    def experts(*args):
        calls.append('experts')
        return 'experts'

    monkeypatch.setattr(providers, 'make_prepare', make_prepare)
    monkeypatch.setattr(providers, 'make_experts', experts)
    monkeypatch.setattr(module.mk, 'FusedMoEKernel', lambda p, e: (p, e))
    method = module.FlashDeepEPHTMethod.__new__(module.FlashDeepEPHTMethod)
    method.moe = expert_config(cfg, actual)
    method._config, method._backend, method._capacity = cfg, 'deepep_high_throughput', 512
    method._packed = NS(state='loaded', pack=pack, weights=('w13', 'w2'))
    method._ops, method._failed, method.moe_kernel = NS(pack=object()), False, None
    method._graph_output_capacity = 0
    method.moe_quant_config = NS()
    layer = NS(_expert_routing_tables=lambda: 'routing')
    return method, layer, prepare, calls


def test_transport_checked_before_destructive_pack_and_one_kernel(monkeypatch):
    method, layer, prepare, calls = fixture(monkeypatch)
    method.process_weights_after_loading(layer)
    assert calls == ['prepare', 'pack', 'experts']
    assert method.moe_kernel == (prepare, 'experts')
    owner = method.moe_kernel
    method.process_weights_after_loading(layer)
    assert calls == ['prepare', 'pack', 'experts', 'pack'] and method.moe_kernel is owner


@pytest.mark.parametrize('failure', ['prepare', 'pack'])
def test_failure_preserves_unpacked_transport_or_marks_failed(monkeypatch, failure):
    method, layer, prepare, calls = fixture(monkeypatch, failure=failure)
    with pytest.raises(RuntimeError):
        method.process_weights_after_loading(layer)
    assert calls == (['prepare'] if failure == 'prepare' else ['prepare', 'pack'])
    assert method._failed == (failure == 'pack') and method.moe_kernel is None


@pytest.mark.parametrize('field,value', [('dp_size', 8), ('num_dispatchers', lambda: 4), ('fixed_receive_tokens', 1024)])
def test_wrong_transport_rejected_before_packing(monkeypatch, field, value):
    method, layer, prepare, calls = fixture(monkeypatch)
    setattr(prepare, field, value)
    with pytest.raises(ValueError, match='transport'):
        method.process_weights_after_loading(layer)
    assert calls == ['prepare'] and method._packed.state == 'loaded'
