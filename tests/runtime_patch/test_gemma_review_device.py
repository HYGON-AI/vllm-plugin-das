"""Opt-in model-free real HCU norm -> INT8 projection review regressions.

Run in a fresh worker with the compiled Gemma binding enabled before import.
See docs/validation/qwen36-gfx936.md for the device test environment.
The fixture uses the production normalization and INT8 kernels with Dynamo.
"""
import os

import pytest

pytestmark = pytest.mark.skipif(
    os.environ.get('VLLM_HCU_RUN_REVIEW_DEVICE_TESTS') != '1',
    reason='explicit physical-card owner authorization required')


def pair(*, custom_attention=False):
    import torch
    from types import SimpleNamespace
    from unittest.mock import patch
    from vllm_hcu.ops import gemma_norm_quant as quant
    from vllm_hcu.ops.gemma_rms_norm import HcuGemmaRMSNorm
    from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear

    assert quant.fusion_enabled(compiled=True) and quant.BOUND_ONLY
    assert torch.cuda.get_device_properties(0).gcnArchName.split(':')[0] == 'gfx936'

    class Norm(torch.nn.Module):
        def forward(self, x):
            return HcuGemmaRMSNorm.forward_hip(self, x)

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.randn(2048, device='cuda', dtype=torch.bfloat16) * .05,
                                             requires_grad=False)
            self.variance_epsilon = 1e-6

    class Projection(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(64, 2048, dtype=torch.int8, device='cuda'),
                                             requires_grad=False)
            self.register_buffer('weight_scale', torch.full((64, 1), .01, device='cuda'))
            self.tp_size = 1
            self.quant_method = SimpleNamespace(supports_quanted_inputs=lambda: True)
        def forward(self, x):
            operand = quant.take(self, x)
            result = apply_int8_linear(x, self.weight, self.weight_scale, x.dtype,
                                       x_and_scale_quanted=operand)
            return x, result

    class Attention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qkv_proj = Projection()
        def forward(self, x):
            return self.qkv_proj(x)

    class DecoratedAttention(Attention):
        def forward(self, x):
            return super().forward(x.neg_())

    class Pipeline(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_layernorm = Norm()
            self.self_attn = DecoratedAttention() if custom_attention else Attention()
        def forward(self, x):
            return self.self_attn(self.input_layernorm(x))

    model = Pipeline()
    stock = {cls.__name__: cls for cls in (Pipeline, Norm, Attention, Projection)}
    with patch.object(quant, '_stock_type', stock.get):
        quant.bind_model(SimpleNamespace(language_model=SimpleNamespace(model=SimpleNamespace(layers=[model]))))
    assert getattr(model.input_layernorm, '_hcu_gemma_bound', False) is not custom_attention
    return model


def check_projection(model, normalized, projected):
    import torch
    from vllm_hcu.model_executor.layers.quantization.int8_runtime import apply_int8_linear
    layer = model.self_attn.qkv_proj
    # Requantize the returned BF16 carrier: checks actual consumer mathematics,
    # independently of whether a cached operand was taken.
    expected = apply_int8_linear(normalized, layer.weight, layer.weight_scale, normalized.dtype)
    assert torch.isfinite(projected).all()
    assert torch.equal(projected, expected)


@pytest.mark.parametrize('compiled', [False, True])
@pytest.mark.parametrize('rows', [32, 129])
def test_bound_real_norm_int8_pipeline_changed_input(compiled, rows):
    import torch
    from lightop.norm import gemma_rmsnorm
    torch.manual_seed(68020261218)
    model = pair()
    call = torch.compile(model, fullgraph=True) if compiled else model
    with torch.inference_mode():
        for sign in (1., -1.):
            x = torch.randn(rows, 2048, device='cuda', dtype=torch.bfloat16) * sign
            reference = torch.empty_like(x)
            gemma_rmsnorm(x, model.input_layernorm.weight, 1e-6, out=reference)
            normalized, projected = call(x)
            torch.cuda.synchronize()
            ulp = (normalized.view(torch.int16).int() - reference.view(torch.int16).int()).abs().max()
            assert ulp <= 1 and torch.isfinite(normalized).all()
            check_projection(model, normalized, projected)


@pytest.mark.parametrize('location', ['norm_post', 'projection_pre', 'attention_pre'])
def test_late_inference_hooks_requantize_current_carrier(location):
    import torch
    model = pair()
    if location == 'norm_post':
        model.input_layernorm.register_forward_hook(lambda module, args, result: result.neg_())
    else:
        target = model.self_attn if location == 'attention_pre' else model.self_attn.qkv_proj
        target.register_forward_pre_hook(lambda module, args: (args[0].neg_(),))
    with torch.inference_mode():
        normalized, projected = model(torch.ones(32, 2048, dtype=torch.bfloat16, device='cuda'))
        torch.cuda.synchronize()
        assert (normalized < 0).all() and (projected < 0).all()
        assert model.input_layernorm._hcu_gemma_packed is None
        check_projection(model, normalized, projected)


def test_prebound_attention_subclass_requantizes_current_carrier():
    import torch
    model = pair(custom_attention=True)
    with torch.inference_mode():
        x = torch.ones(32, 2048, dtype=torch.bfloat16, device='cuda')
        for run in (model, torch.compile(model, fullgraph=True)):
            current, projected = run(x)
            assert (current < 0).all() and (projected < 0).all()
            check_projection(model, current, projected)


def test_compiled_attention_wrapper_requantizes_current_carrier(monkeypatch):
    import functools
    import torch

    model = pair()
    attention = model.self_attn
    original = attention.forward

    @functools.wraps(original)
    def negate(x):
        return original(x.neg_())

    with torch.inference_mode():
        x = torch.ones(32, 2048, dtype=torch.bfloat16, device="cuda")
        compiled = torch.compile(model, fullgraph=True)
        reference = compiled(x)
        with monkeypatch.context() as changes:
            changes.setattr(attention, "forward", negate)
            current, projected = compiled(x)
            assert (current < 0).all() and (projected < 0).all()
            check_projection(model, current, projected)
        assert all(torch.equal(a, b) for a, b in zip(compiled(x), reference))


def test_compile_flag_eager_direct_write_requantizes_current_carrier():
    import torch
    model = pair()
    producer = model.input_layernorm
    consumer = model.self_attn.qkv_proj
    assert not producer._forward_hooks and not consumer._forward_pre_hooks
    with torch.inference_mode():
        normalized = producer(torch.ones(32, 2048, dtype=torch.bfloat16, device='cuda'))
        normalized.neg_()
        current, projected = consumer(normalized)
        torch.cuda.synchronize()
        assert current is normalized and (current < 0).all()
        assert producer._hcu_gemma_packed is None
        check_projection(model, current, projected)
