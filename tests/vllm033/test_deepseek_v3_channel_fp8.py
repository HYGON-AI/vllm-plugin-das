"""CPU scoped-dispatch, official CT parsing and compile-factor contracts."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from hcu_vllm_das.quantization import deepseek_v3_fp8 as owner
from hcu_vllm_das.quantization import deepseek_v3_fp8_policy as policy
from hcu_vllm_das.slimquant import SlimQuantMarlinConfig
from vllm.model_executor.layers.fused_moe import RoutedExperts
from vllm.model_executor.layers.fused_moe.activation import MoEActivation

METHOD = owner.DeepseekV3ChannelMethod


@pytest.fixture
def deployment(monkeypatch):
    parallel = SimpleNamespace(tp_size=8, dp_size=1, pcp_size=1, sp_size=1,
                               use_ep=False, enable_eplb=False)
    moe = SimpleNamespace(
        moe_backend='aiter', in_dtype=torch.bfloat16, activation=MoEActivation.SILU,
        moe_parallel_config=parallel, num_logical_experts=256, hidden_dim=7168,
        intermediate_size_per_partition=256, experts_per_token=8,
        has_bias=False, is_lora_enabled=False,
    )
    context = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=SimpleNamespace(
            model_type='deepseek_v3', hidden_size=7168, n_routed_experts=256,
            moe_intermediate_size=2048,
        )), kernel_config=SimpleNamespace(moe_backend='aiter'),
        parallel_config=SimpleNamespace(pipeline_parallel_size=1),
    )
    config = SlimQuantMarlinConfig.from_config({
        'format': 'float-quantized', 'quant_method': 'compressed-tensors',
        'ignore': ['lm_head'], 'config_groups': {'group_0': {
            'targets': ['Linear'],
            'weights': {'num_bits': 8, 'type': 'float', 'strategy': 'channel',
                        'symmetric': True, 'dynamic': False},
            'input_activations': {'num_bits': 8, 'type': 'float', 'strategy': 'token',
                                  'symmetric': True, 'dynamic': True},
        }},
    })
    layer = object.__new__(RoutedExperts)
    torch.nn.Module.__init__(layer)
    layer.moe_config = moe
    layer.ckpt_gate_proj_name = 'gate_proj'
    layer.ckpt_up_proj_name = 'up_proj'
    layer.ckpt_down_proj_name = 'down_proj'
    monkeypatch.setattr(owner, 'get_current_vllm_config_or_none', lambda: context)
    monkeypatch.setattr(owner, 'is_hcu_gfx938', lambda: True)
    monkeypatch.setattr(owner, 'adapter_module', lambda name: SimpleNamespace(
        op_disabled=lambda key: False,
    ))
    calls = []
    sentinel = object()
    monkeypatch.setattr(owner, 'DeepseekV3ChannelMethod',
                        lambda *args: calls.append(args) or sentinel)
    return context, config, layer, calls, sentinel


@pytest.mark.parametrize('family', ['deepseek_v3', 'deepseek_mtp'])
def test_main_and_draft_select_scoped_method_through_real_quantizer(deployment, family):
    context, config, layer, calls, sentinel = deployment
    context.model_config.hf_config.model_type = family
    assert config.get_quant_method(layer, 'model.layers.3.mlp.experts') is sentinel
    assert len(calls) == 1
    assert calls[0][0].strategy == 'channel' and calls[0][1].strategy == 'token'


@pytest.mark.parametrize('change', ['family', 'geometry', 'backend', 'format', 'disabled', 'device'])
def test_other_models_and_policies_leave_official_method_in_control(deployment, monkeypatch, change):
    context, config, layer, calls, sentinel = deployment
    if change == 'family':
        context.model_config.hf_config.model_type = 'glm_moe_dsa'
    elif change == 'geometry':
        context.model_config.hf_config.hidden_size = 6144
    elif change == 'backend':
        context.kernel_config.moe_backend = 'triton'
    elif change == 'format':
        config.quant_format = 'int-quantized'
    elif change == 'device':
        monkeypatch.setattr(owner, 'is_hcu_gfx938', lambda: False)
    else:
        monkeypatch.setattr(owner, 'adapter_module', lambda name: SimpleNamespace(
            op_disabled=lambda key: True,
        ))
    from vllm.model_executor.layers.quantization.compressed_tensors.compressed_tensors import CompressedTensorsConfig

    monkeypatch.setattr(CompressedTensorsConfig, 'get_quant_method',
                        lambda *args: sentinel)
    assert config.get_quant_method(layer, 'model.layers.3.mlp.experts') is sentinel
    assert calls == []


@pytest.mark.parametrize('name,value', [
    ('tp_size', 4), ('dp_size', 2), ('pcp_size', 2), ('sp_size', 2),
    ('use_ep', True), ('enable_eplb', True),
])
def test_unqualified_parallel_modes_fail_before_provider(deployment, name, value):
    context, config, layer, calls, sentinel = deployment
    setattr(layer.moe_config.moe_parallel_config, name, value)
    with pytest.raises(ValueError, match='requires TP8'):
        config.get_quant_method(layer, 'model.layers.3.mlp.experts')
    assert calls == []


@pytest.mark.parametrize('backend,active', [
    ('auto', False), ('auto', True), ('prefetch', True), ('uva', False), ('uva', True),
])
@pytest.mark.parametrize('selectors,offloaded', [
    (set(), True), ({'w13_weight'}, True), ({'w2_weight_scale'}, True),
    ({'experts'}, True), ({'gate_proj', 'w2_weight'}, True),
    ({'gate_proj', 'up_proj', 'down_proj'}, False),
])
def test_expert_offload_is_rejected_before_method_or_binding(
    deployment, monkeypatch, backend, selectors, offloaded, active,
):
    from vllm.config.offload import OffloadConfig, PrefetchOffloadConfig, UVAOffloadConfig

    context, config, layer, calls, sentinel = deployment
    prefetch_active = int(active and backend != 'uva')
    offload = OffloadConfig(
        offload_backend=backend,
        prefetch=PrefetchOffloadConfig(offload_group_size=prefetch_active,
                                      offload_params=selectors),
        uva=UVAOffloadConfig(cpu_offload_gb=float(active and backend == 'uva'),
                             cpu_offload_params=selectors))
    context.offload_config = offload
    if active and offloaded:
        with pytest.raises(ValueError, match='requires resident expert weights'):
            config.get_quant_method(layer, 'model.layers.3.mlp.experts')
        monkeypatch.setattr(owner.CompressedTensorsMoEMethod, '__init__',
                            lambda *args: pytest.fail('offload reached prepared method construction'))
        with pytest.raises(ValueError, match='requires resident expert weights'):
            METHOD(None, None, layer.moe_config)
        assert calls == []
    else:
        assert config.get_quant_method(layer, 'model.layers.3.mlp.experts') is sentinel
        assert len(calls) == 1


@pytest.mark.parametrize('missing', ['utils', 'inplace'])
def test_legacy_core_rejected_before_method_construction(deployment, monkeypatch, missing):
    from vllm.model_executor.model_loader.reload import inplace, utils

    monkeypatch.delattr({'utils': utils, 'inplace': inplace}[missing],
                        'validate_model_weight_update', raising=False)
    with pytest.raises(RuntimeError, match='weight update preflight'):
        METHOD(None, None, deployment[2].moe_config)


def test_partially_ignored_experts_are_not_silently_quantized(deployment):
    context, config, layer, calls, sentinel = deployment
    config.ignore = ['model.layers.3.mlp.experts.0.gate_proj']
    with pytest.raises(ValueError, match='identical non-ignored'):
        config.get_quant_method(layer, 'model.layers.3.mlp.experts')
    assert calls == []


def test_other_family_does_not_run_the_expert_offload_guard(deployment, monkeypatch):
    context, config, layer, calls, sentinel = deployment
    context.model_config.hf_config.model_type = 'qwen3_moe'
    monkeypatch.setattr(owner, 'require_resident_experts',
                        lambda: pytest.fail('non-target model reached the offload guard'))
    assert owner.get_quant_method(config, layer, 'model.layers.3.mlp.experts') is None
    assert calls == []


def test_incompatible_fp8_scheme_is_not_admitted(deployment):
    context, config, layer, calls, sentinel = deployment
    config.target_scheme_map = deepcopy(config.target_scheme_map)
    config.target_scheme_map['Linear']['weights'].strategy = 'tensor'
    with pytest.raises(ValueError, match='channel-FP8'):
        config.get_quant_method(layer, 'model.layers.3.mlp.experts')
    assert calls == []


@pytest.mark.parametrize('component', ['weights', 'input_activations'])
@pytest.mark.parametrize('missing', [False, True])
def test_incomplete_fp8_scheme_is_rejected_before_provider(deployment, component, missing):
    context, config, layer, calls, sentinel = deployment
    config.target_scheme_map = deepcopy(config.target_scheme_map)
    scheme = config.target_scheme_map['Linear']
    if missing:
        scheme.pop(component)
    else:
        scheme[component] = None
    with pytest.raises(ValueError, match='channel-FP8 weights and dynamic token-FP8 input'):
        config.get_quant_method(layer, 'model.layers.3.mlp.experts')
    assert calls == []


def test_weight_only_checkpoint_is_rejected_after_official_ct_parsing(deployment):
    context, config, layer, calls, sentinel = deployment
    config = SlimQuantMarlinConfig.from_config({
        'format': 'float-quantized', 'quant_method': 'compressed-tensors',
        'config_groups': {'group_0': {
            'targets': ['Linear'],
            'weights': {'num_bits': 8, 'type': 'float', 'strategy': 'channel',
                        'symmetric': True, 'dynamic': False},
        }},
    })
    assert config.target_scheme_map['Linear']['input_activations'] is None
    with pytest.raises(ValueError, match='channel-FP8 weights and dynamic token-FP8 input'):
        config.get_quant_method(layer, 'model.layers.3.mlp.experts')
    assert calls == []


def test_compile_factor_is_source_bound_and_changed_owner_is_fatal(monkeypatch):
    envs = SimpleNamespace(environment_variables={})
    monkeypatch.setattr(policy, 'import_module', lambda name: envs)
    monkeypatch.setattr(policy, 'adapter_module', lambda name: SimpleNamespace(
        op_disabled=lambda key: False,
    ))
    monkeypatch.setattr(policy, '_identity', None)
    monkeypatch.setattr(policy, '_published', False)
    monkeypatch.setattr(policy, '_failure', False)
    monkeypatch.setattr(policy, '_disabled', None)
    policy.prepare()
    assert not envs.environment_variables
    policy.publish()
    identity, disabled = policy.compile_factor()
    assert identity.startswith('deepseek-v3-channel-fp8-v1:') and not disabled
    envs.environment_variables[policy.FACTOR] = lambda: 'foreign'
    with pytest.raises(policy.ExtensionCommitError):
        policy.check_health()
    envs.environment_variables[policy.FACTOR] = policy.compile_factor
    with pytest.raises(policy.ExtensionCommitError):
        policy.prepare()


@pytest.mark.parametrize('initial', [False, True])
def test_compile_policy_latches_kill_switch_drift(monkeypatch, initial):
    envs = SimpleNamespace(environment_variables={})
    state = {'disabled': initial}
    monkeypatch.setattr(policy, 'import_module', lambda name: envs)
    monkeypatch.setattr(policy, 'adapter_module', lambda name: SimpleNamespace(
        op_disabled=lambda key: state['disabled'],
    ))
    for name, value in (('_identity', None), ('_published', False),
                        ('_failure', False), ('_disabled', None)):
        monkeypatch.setattr(policy, name, value)
    policy.publish()
    assert policy.compile_factor()[1] is initial
    state['disabled'] = not initial
    with pytest.raises(policy.ExtensionCommitError):
        policy.check_health()
    state['disabled'] = initial
    with pytest.raises(policy.ExtensionCommitError):
        policy.compile_factor()
    with pytest.raises(policy.ExtensionCommitError):
        policy.prepare()
