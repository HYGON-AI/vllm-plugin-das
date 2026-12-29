"""All three public vision callbacks coexist; no native math is substituted as proof."""
import functools
from types import ModuleType, SimpleNamespace
import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_bias_residual as residual
from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_gelu_quant as gelu
from vllm_hcu.patch.worker.op_opt import patch_qwen_vision_strided_rope as rope


@pytest.mark.parametrize("order", ["before", "between"])
@pytest.mark.parametrize("decorated", [False, True])
def test_existing_mlp_wrapper_keeps_control(monkeypatch, order, decorated):
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_RESIDUAL", "1")
    monkeypatch.setattr(residual, "_supports", lambda *_: True)
    calls = []

    class MLP(torch.nn.Module):
        def forward(self, x):
            return x

    class Block(torch.nn.Module):
        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            return x + self.mlp(x)

    qwen = ModuleType(gelu.TARGET_MODULE)
    qwen.Qwen3_VisionMLP, qwen.Qwen3_VisionBlock = MLP, Block
    if order == "between":
        assert residual.apply_to_module(qwen)
    original = MLP.forward

    def wrapped(self, x):
        calls.append("wrapper")
        return original(self, x) + 7

    MLP.forward = functools.wraps(original)(wrapped) if decorated else wrapped
    assert gelu.apply_to_module(qwen)
    if order == "before":
        assert residual.apply_to_module(qwen)
    block = Block()
    block.mlp = MLP()
    x = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    assert torch.equal(block(x, None, None, None, None, None), x + x + 7)
    assert calls == ["wrapper"]


@pytest.mark.parametrize('split', [False, True])
def test_untracked_fc2_required_only_for_actual_split_padding(monkeypatch, split):
    class CUDAAdmission(torch.Tensor):
        @property
        def is_cuda(self):
            return True
    method = type('SlimQuantW4A8Int8LinearMethod', (), {
        '__module__': 'vllm_hcu.model_executor.layers.quantization.slimquant_w4a8'})()
    fc2 = SimpleNamespace(weight=torch.ones(1152, 4304, dtype=torch.int8).as_subclass(CUDAAdmission),
        weight_scale=torch.ones(1152), bias=torch.ones(1152, dtype=torch.bfloat16),
        params_dtype=torch.bfloat16, return_bias=False, skip_bias_add=False,
        quant_method=method, input_zero_point=None, azp_adj=None,
        _forward_hooks={}, _forward_pre_hooks={})
    mlp = SimpleNamespace(linear_fc2=fc2, act_fn=torch.nn.GELU(),
                          _forward_hooks={}, _forward_pre_hooks={})
    x = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    for name in ('VLLM_HCU_VISION_GELU_QUANT', 'VLLM_HCU_VISION_BIAS_GELU_QUANT'):
        monkeypatch.setenv(name, '1')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_PADDING', '0')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_SPLIT_PADDING', str(int(split)))
    monkeypatch.setattr(gelu, '_supports_bias_projection', lambda *_: True)
    assert residual._supports(mlp, x) is (not split)
    assert not gelu._supports_padded_fc2(mlp)  # Both actual padding APIs stay strict.


@pytest.mark.parametrize('residual_enabled', [False, True])
@pytest.mark.parametrize('reverse_install', [False, True])
@pytest.mark.parametrize('override_mlp', [None, 'instance', 'class'])
def test_three_callbacks_keep_installed_routes(monkeypatch, residual_enabled, reverse_install, override_mlp):
    from vllm_hcu.ops import gelu_quant, vision_bias_residual, vision_strided_rotary
    # Each case creates new classes but shares the same forward code object.
    torch.compiler.reset()
    calls = []
    for key in ('VLLM_HCU_VISION_GELU_QUANT', 'VLLM_HCU_VISION_BIAS_GELU_QUANT',
                'VLLM_HCU_VISION_STRIDED_ROPE'):
        monkeypatch.setenv(key, '1')
    for key in ('VLLM_HCU_VISION_FC2_PADDING', 'VLLM_HCU_VISION_FC2_SPLIT_PADDING',
                'VLLM_HCU_VISION_BIAS_ROTARY', 'VLLM_HCU_VISION_NORM_QUANT',
                'VLLM_HCU_VISION_ATTN_BIAS_RESIDUAL', 'VLLM_HCU_VISION_BIAS_RESIDUAL_AUDIT'):
        monkeypatch.setenv(key, '0')
    monkeypatch.setenv('VLLM_HCU_VISION_BIAS_RESIDUAL', str(int(residual_enabled)))
    monkeypatch.setattr(rope, '_supports', lambda *_: True)
    monkeypatch.setattr(gelu, '_supports_fusion', lambda *_: True)
    monkeypatch.setattr(gelu, '_supports_bias_projection', lambda *_: True)
    # Native operand metadata is covered above and by the original guard suite.
    monkeypatch.setattr(gelu, '_supports_padded_fc2', lambda *_, **kw: not kw.get('require_loader_tracking', True))

    def quant(x, bias=None):
        calls.append('gelu')
        return torch.zeros_like(x, dtype=torch.int8), torch.ones((*x.shape[:-1], 1))
    monkeypatch.setattr(gelu_quant, 'gelu_quant_int8', quant)
    def add(raw, bias, skip):
        calls.append('residual')
        return (skip + (raw + bias).bfloat16()).bfloat16()
    monkeypatch.setattr(vision_bias_residual, 'vision_bias_residual', add)
    def rotate(packed, cos, sin):
        calls.append('rope')
        return packed.view(2, 3, 16, 72)[:, :2].permute(1, 0, 2, 3).contiguous()
    monkeypatch.setattr(vision_strided_rotary, 'vision_strided_rotary', rotate)

    class FC1:
        bias = torch.zeros(4304, dtype=torch.bfloat16)
        quant_method = SimpleNamespace(apply=lambda layer, x, **kw: x[..., :1].expand(2, 1, 4304).contiguous())
    class FC2:
        bias = torch.zeros(1152, dtype=torch.bfloat16)
        quant_method = SimpleNamespace(apply=lambda layer, x, **kw: x[..., :1152].contiguous())
        def _forward_with_hcu_quanted(self, x, pair):
            return x[..., :1152].contiguous()
    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_fc1, self.linear_fc2, self.act_fn = FC1(), FC2(), torch.nn.GELU()
        def forward(self, x):
            calls.append('native_mlp')
            return x
    class Attention(torch.nn.Module):
        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            calls.append('native_attention')
            return x
        def qkv(self, x):
            return x[..., :1].expand(2, 1, 3456).contiguous(), None
        def attn(self, **kw):
            return kw['query']
        def proj(self, x):
            return x, None
    class Block(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn, self.mlp = Attention(), MLP()
            self.norm1, self.norm2 = torch.nn.Identity(), torch.nn.Identity()
        def forward(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            x = x + self.attn(x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                              max_seqlen, sequence_lengths)
            return x + self.mlp(x)
    qwen = ModuleType(gelu.TARGET_MODULE)
    qwen.Qwen3_VisionMLP, qwen.Qwen3_VisionBlock = MLP, Block
    qwen2 = ModuleType(rope.TARGET_MODULE)
    qwen2.Qwen2_5_VisionAttention = Attention
    installations = [(gelu, qwen), (residual, qwen), (rope, qwen2)]
    if reverse_install:
        installations.reverse()
    for patch, target in installations:
        assert patch.apply_to_module(target)
    for patch, target in installations:
        assert not patch.apply_to_module(target)
    block = Block()
    args = (torch.ones(2, 1, 1152, dtype=torch.bfloat16), None, None, None, None, None)
    expected = block(*args)
    assert calls.count('rope') == calls.count('gelu') == 1
    assert calls.count('residual') == int(residual_enabled)
    assert 'native_attention' not in calls and 'native_mlp' not in calls
    eager_calls = calls.copy()
    calls.clear()
    if override_mlp:
        # Install before capture. The normalized input must reach the
        # replacement exactly once, regardless of callback order.
        installed = MLP.forward
        if override_mlp == 'instance':
            def custom_mlp(x):
                calls.append('custom_mlp')
                return x + 7

            block.mlp.forward = custom_mlp
            expected_calls = ['rope', 'custom_mlp']
        else:
            # wraps copies the installed callback's marker to the new function.
            @functools.wraps(installed)
            def wrapped(self, x):
                calls.append('custom_mlp')
                return installed(self, x) + 7

            MLP.forward = wrapped
            expected_calls = ['rope', 'custom_mlp', 'gelu']
        compiled = torch.compile(block, backend="eager", fullgraph=True)
        for run in (block, compiled):
            calls.clear()
            torch.testing.assert_close(run(*args), torch.full_like(expected, 11))
            assert calls == expected_calls
        if override_mlp == 'instance':
            del block.mlp.forward
        else:
            MLP.forward = installed
        calls.clear()
        torch.testing.assert_close(block(*args), expected)
        assert calls == eager_calls
        if residual_enabled:
            # In eager mode a custom norm can rebind forward without hooks.
            def normalize(x):
                calls.append('norm')
                if override_mlp == 'instance':
                    block.mlp.forward = custom_mlp
                else:
                    MLP.forward = wrapped
                return x + 1

            block.norm2.forward = normalize
            for quant in ('0', '1'):
                monkeypatch.setenv('VLLM_HCU_VISION_NORM_QUANT', quant)
                calls.clear()
                torch.testing.assert_close(block(*args), torch.full_like(expected, 12))
                assert calls == ['rope', 'norm', *expected_calls[1:]]
                if override_mlp == 'instance':
                    del block.mlp.forward
                else:
                    MLP.forward = installed
        return
    compiled = torch.compile(block, backend="eager", fullgraph=True)
    torch.testing.assert_close(compiled(*args), expected)
    assert calls == eager_calls
    # Residual success bypasses MLP.forward intentionally. Its independently
    # installed callback must still remain reachable for other callers.
    calls.clear()
    block.mlp(torch.ones(2, 1, 1152, dtype=torch.bfloat16))
    assert calls == ['gelu']
