from types import SimpleNamespace
import sys

import pytest
import torch

from hcu_vllm_das import int8_activation, minimax_precision as precision
from vllm.model_executor import custom_op


@pytest.fixture
def scoped_config(monkeypatch):
    weights = dict(num_bits=8, type='int', strategy='channel', dynamic=False,
                   symmetric=True)
    activations = dict(num_bits=8, type='int', strategy='token', dynamic=True,
                       symmetric=True)
    hf_config = SimpleNamespace(
        model_type='minimax_m2', hidden_size=3072, intermediate_size=1536,
        num_local_experts=256, num_experts_per_tok=8, minimax_int8_fp32_reduce=True,
        quantization_config=dict(config_groups=dict(group_0=dict(
            weights=weights, input_activations=activations))),
    )
    config = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend='aiter'),
        model_config=SimpleNamespace(hf_config=hf_config,
            quantization='compressed-tensors', dtype=torch.bfloat16),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=8, data_parallel_size=1, pipeline_parallel_size=1,
            prefill_context_parallel_size=1, decode_context_parallel_size=1,
            enable_expert_parallel=True, expert_placement_strategy='linear',
            enable_eplb=False, enable_dbo=False, ubatch_size=0,
        ),
        speculative_config=None,
    )
    monkeypatch.setattr(precision, 'get_current_vllm_config_or_none', lambda: config)
    monkeypatch.setattr(int8_activation, 'require_published', lambda: 'gfx936')
    return config


def test_fp32_reduction_defaults_off(scoped_config):
    del scoped_config.model_config.hf_config.minimax_int8_fp32_reduce
    assert not precision.enabled()


@pytest.mark.parametrize("opt_in", (False, True))
def test_core_normalizes_compression_config(scoped_config, opt_in):
    from vllm.transformers_utils.model_arch_config_convertor import ModelArchConfigConvertorBase

    model = scoped_config.model_config
    hf = model.hf_config
    hf.compression_config = hf.quantization_config
    hf.compression_config["quant_method"] = "compressed-tensors"
    del hf.quantization_config
    hf.minimax_int8_fp32_reduce = opt_in
    model.model_arch_config = SimpleNamespace(
        quantization_config=ModelArchConfigConvertorBase(hf, hf).get_quantization_config()
    )
    assert precision.enabled() is opt_in


def test_core_quantization_precedence(scoped_config):
    model = scoped_config.model_config
    model.model_arch_config = SimpleNamespace(quantization_config={"config_groups": {}})
    assert not precision.enabled()


@pytest.mark.parametrize('backend', ('auto', 'triton', None))
def test_other_backends_skip_minimax_opt_in(scoped_config, monkeypatch, backend):
    scoped_config.kernel_config.moe_backend = backend
    monkeypatch.setattr(int8_activation, 'require_published',
                        lambda: pytest.fail('unexpected AITER dependency'))
    assert not precision.enabled()


@pytest.mark.parametrize('fallback', (False, True))
@pytest.mark.parametrize('opt_in', (False, True))
def test_fp32_reduction_independent_of_boltops(scoped_config, fallback, opt_in):
    hf_config = scoped_config.model_config.hf_config
    hf_config.minimax_int8_boltops_fallback = fallback
    hf_config.minimax_int8_fp32_reduce = opt_in
    assert precision.enabled() is opt_in


@pytest.mark.parametrize('value', ('false', 'true', 0, 1, None))
def test_fp32_reduction_rejects_non_boolean(scoped_config, value):
    scoped_config.model_config.hf_config.minimax_int8_fp32_reduce = value
    with pytest.raises(ValueError, match='minimax_int8_fp32_reduce must be a boolean'):
        precision.enabled()


@pytest.mark.parametrize('ubatch_size', (0, 1))
def test_enables_only_qualified_minimax_int8_ep8(scoped_config, ubatch_size):
    scoped_config.parallel_config.ubatch_size = ubatch_size
    assert precision.enabled()


@pytest.mark.parametrize('section,field,value', (
    ('hf', 'model_type', 'minimax_m3'),
    ('hf', 'hidden_size', 6144),
    ('hf', 'num_local_experts', 128),
    ('model', 'dtype', torch.float16),
    ('model', 'quantization', None),
    ('parallel', 'tensor_parallel_size', 4),
    ('parallel', 'data_parallel_size', 2),
    ('parallel', 'pipeline_parallel_size', 2),
    ('parallel', 'prefill_context_parallel_size', 2),
    ('parallel', 'decode_context_parallel_size', 2),
    ('parallel', 'enable_expert_parallel', False),
    ('parallel', 'expert_placement_strategy', 'round_robin'),
    ('parallel', 'enable_eplb', True),
    ('parallel', 'enable_dbo', True),
    ('parallel', 'ubatch_size', 2),
))
def test_non_target_models_and_topologies_delegate(scoped_config, section, field, value):
    target = dict(hf=scoped_config.model_config.hf_config,
                  model=scoped_config.model_config,
                  parallel=scoped_config.parallel_config)[section]
    setattr(target, field, value)
    assert not precision.enabled()


@pytest.mark.parametrize('scheme,field,value', (
    ('weights', 'num_bits', 4), ('weights', 'symmetric', False),
    ('weights', 'strategy', 'group'), ('input_activations', 'dynamic', False),
    ('input_activations', 'type', 'float'),
))
def test_other_quantization_contracts_delegate(scoped_config, scheme, field, value):
    groups = scoped_config.model_config.hf_config.quantization_config['config_groups']
    groups['group_0'][scheme][field] = value
    assert not precision.enabled()


def test_other_architecture_delegates(scoped_config, monkeypatch):
    monkeypatch.setattr(int8_activation, 'require_published', lambda: 'gfx938')
    assert not precision.enabled()


@pytest.mark.parametrize('field,value,expected', (
    ('prefix', 'model.layers.0.self_attn.o_proj', True),
    ('prefix', 'model.layers.0.mlp.down_proj', False),
    ('input_size', 3072, False), ('output_size', 6144, False),
    ('tp_size', 4, False), ('reduce_results', False, False),
    ('input_is_parallel', False, False), ('bias', torch.zeros(1), False),
))
def test_attention_constructor_gates(scoped_config, monkeypatch, field, value, expected):
    def initialize(self, *args, **kwargs):
        torch.nn.Module.__init__(self)
        self.tp_size = 8
        self.reduce_results = True
        self.input_is_parallel = True
        self.bias = None
        self.input_size = 6144
        self.output_size = 3072
        self.prefix = 'model.layers.0.self_attn.o_proj'
        setattr(self, field, value)

    monkeypatch.setattr(precision.RowParallelLinear, '__init__', initialize)
    layer = object.__new__(precision.HcuMiniMaxRowParallelLinear)
    layer.__init__()
    assert layer._minimax_fp32_reduce is expected


@pytest.mark.parametrize('return_bias', (False, True))
def test_attention_reduces_fp32_and_returns_original_dtype(monkeypatch, return_bias):
    layer = object.__new__(precision.HcuMiniMaxRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer._minimax_fp32_reduce = True
    layer.return_bias = return_bias
    partial = torch.tensor([[256, 1, -256, 1]], dtype=torch.bfloat16)
    inputs = torch.zeros((1, 4), dtype=torch.bfloat16)
    layer.quant_method = SimpleNamespace(apply=lambda owner, value, bias: partial)
    calls = []

    def reduce(value):
        calls.append(value.dtype)
        return value * 8

    monkeypatch.setattr(precision, 'tensor_model_parallel_all_reduce', reduce)
    result = layer(inputs)
    if return_bias:
        result, bias = result
        assert bias is None
    assert calls == [torch.float32]
    assert result.dtype == torch.bfloat16
    assert torch.equal(result, partial * 8)


def test_non_target_attention_uses_original_forward(monkeypatch):
    layer = object.__new__(precision.HcuMiniMaxRowParallelLinear)
    torch.nn.Module.__init__(layer)
    layer._minimax_fp32_reduce = False
    marker = object()
    monkeypatch.setattr(precision.RowParallelLinear, 'forward', lambda self, value: marker)
    assert layer(torch.zeros(1)) is marker


@pytest.mark.parametrize('enabled,reduced,sequence_parallel,skip_reduce,expected_dtype', (
    (True, False, False, False, torch.float32),
    (False, False, False, False, torch.bfloat16),
    (True, True, False, False, None),
    (True, False, True, False, None),
    (True, False, False, True, None),
))
def test_moe_preserves_core_reduction_and_truncation_contract(
    monkeypatch, enabled, reduced, sequence_parallel, skip_reduce, expected_dtype,
):
    layer = object.__new__(precision.HcuMiniMaxMoERunner)
    torch.nn.Module.__init__(layer)
    layer._minimax_fp32_reduce = enabled
    layer.moe_config = SimpleNamespace(is_sequence_parallel=sequence_parallel,
        skip_final_all_reduce=skip_reduce, tp_size=1, ep_size=8)
    monkeypatch.setattr(precision.MoERunner, '_fused_output_is_reduced',
                        property(lambda self: reduced))
    calls = []

    def reduce(value):
        calls.append(value.dtype)
        return value * 8

    module = sys.modules[precision.MoERunner.__module__]
    monkeypatch.setattr(module, 'tensor_model_parallel_all_reduce', reduce)
    states = torch.ones((2, 4), dtype=torch.bfloat16)
    result = layer._maybe_reduce_final_output(states, 3)
    assert calls == ([] if expected_dtype is None else [expected_dtype])
    assert result.shape == (2, 3)
    assert result.dtype == states.dtype
    assert torch.equal(result, states[:, :3] * (8 if calls else 1))


@pytest.mark.parametrize('already_reduced,override', ((False, True), (True, False)))
def test_moe_honors_explicit_reduction_state(monkeypatch, already_reduced, override):
    layer = object.__new__(precision.HcuMiniMaxMoERunner)
    torch.nn.Module.__init__(layer)
    layer._minimax_fp32_reduce = True
    layer.moe_config = SimpleNamespace(is_sequence_parallel=False,
        skip_final_all_reduce=False, tp_size=1, ep_size=8)
    monkeypatch.setattr(precision.MoERunner, '_fused_output_is_reduced',
                        property(lambda self: already_reduced))
    calls = []

    def reduce(value):
        calls.append(value.dtype)
        return value * 8

    module = sys.modules[precision.MoERunner.__module__]
    monkeypatch.setattr(module, 'tensor_model_parallel_all_reduce', reduce)
    states = torch.ones((2, 4), dtype=torch.bfloat16)
    result = layer._maybe_reduce_final_output(states, None, override)
    assert calls == ([] if override else [torch.float32])
    assert torch.equal(result, states * (1 if override else 8))
    assert result.dtype == states.dtype


def test_installs_through_public_layer_constructors(monkeypatch):
    registry = {}
    monkeypatch.setattr(custom_op, 'op_registry_oot', registry)
    monkeypatch.setattr(precision, 'enabled', lambda: False)

    def initialize(self, *args, **kwargs):
        torch.nn.Module.__init__(self)

    monkeypatch.setattr(precision.RowParallelLinear, '__init__', initialize)
    monkeypatch.setattr(precision.MoERunner, '__init__', initialize)
    precision.install()
    precision.install()
    assert isinstance(precision.RowParallelLinear(), precision.HcuMiniMaxRowParallelLinear)
    assert isinstance(precision.MoERunner(), precision.HcuMiniMaxMoERunner)


def test_refuses_another_layer_owner_without_partial_registration(monkeypatch):
    registry = {'MoERunner': object()}
    monkeypatch.setattr(custom_op, 'op_registry_oot', registry)
    with pytest.raises(RuntimeError, match='already owned'):
        precision.install()
    assert set(registry) == {'MoERunner'}


def test_health_detects_replaced_layer_owner(monkeypatch):
    monkeypatch.setattr(custom_op, 'op_registry_oot', {})
    precision.install()
    custom_op.op_registry_oot['RowParallelLinear'] = object()
    with pytest.raises(RuntimeError, match='owner changed'):
        precision.check_health()
