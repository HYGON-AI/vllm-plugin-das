import functools
from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_bias_residual as patch


@pytest.mark.parametrize(
    "unqualified",
    [
        None,
        "gelu_off",
        "bias_off",
        "padding_on",
        "hook",
        "activation",
        "act_fn",
        "linear_fc2",
        "shape",
        "projection",
    ],
)
def test_strict_mlp_guard(monkeypatch, unqualified):
    monkeypatch.setenv(
        "VLLM_HCU_VISION_GELU_QUANT", "0" if unqualified == "gelu_off" else "1"
    )
    monkeypatch.setenv(
        "VLLM_HCU_VISION_BIAS_GELU_QUANT", "0" if unqualified == "bias_off" else "1"
    )
    monkeypatch.setenv(
        "VLLM_HCU_VISION_FC2_PADDING", "1" if unqualified == "padding_on" else "0"
    )
    monkeypatch.setattr(
        patch.mlp_patch,
        "_supports_bias_projection",
        lambda *args: unqualified != "projection",
    )
    monkeypatch.setattr(patch.mlp_patch, "_supports_padded_fc2", lambda *args, **kwargs: True)
    mlp = SimpleNamespace(
        _forward_hooks={1: object()} if unqualified == "hook" else {},
        _forward_pre_hooks={},
        act_fn=torch.nn.ReLU() if unqualified == "activation" else torch.nn.GELU(),
        linear_fc2=SimpleNamespace(bias=torch.ones(1152)),
    )
    if unqualified in ("act_fn", "linear_fc2"):
        getattr(mlp, unqualified).forward = lambda value: value + 7
    x = torch.ones(2, 2 if unqualified == "shape" else 1, 1152)
    assert patch._supports(mlp, x) is (unqualified is None)


def test_slots_fc2_falls_back_before_projection(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "0")
    calls = []

    class FC2:
        __slots__ = ()

        def __call__(self, value):
            calls.append("fc2")
            return value + 7

    class MLP(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear_fc1 = torch.nn.Identity()
            self.act_fn = torch.nn.GELU()
            self.linear_fc2 = FC2()

        def forward(self, value):
            return self.linear_fc2(self.act_fn(self.linear_fc1(value)))

    x = torch.zeros(2, 1, 1152, dtype=torch.bfloat16)
    out = patch._forward_mlp_residual(MLP(), x, x)
    assert torch.equal(out, x + 7)
    assert calls == ["fc2"]


def test_mlp_uses_original_gemms_and_shared_quantized_operands(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "0")
    from vllm_hcu.ops import gelu_quant, vision_bias_residual

    calls = []
    projected = torch.zeros(2, 1, 4304, dtype=torch.bfloat16)
    raw = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    quanted = (torch.zeros_like(projected, dtype=torch.int8), torch.ones(2, 1, 1))
    fc1_bias, fc2_bias = (
        torch.ones(4304, dtype=torch.bfloat16),
        torch.ones(1152, dtype=torch.bfloat16),
    )

    def first(layer, x, bias):
        assert bias is None
        calls.append("fc1")
        return projected

    def quant(x, bias):
        assert x is projected and bias is fc1_bias
        calls.append("gelu_quant")
        return quanted

    def second(layer, x, bias, x_and_scale_quanted):
        assert x is projected and bias is None and x_and_scale_quanted is quanted
        calls.append("fc2")
        return raw

    def fused(x, bias, residual):
        assert x is raw and bias is fc2_bias
        calls.append("bias_residual")
        return residual + (x + bias)

    monkeypatch.setattr(patch, "_supports", lambda *args: True)
    monkeypatch.setattr(patch.mlp_patch, "_supports_fusion", lambda *args: True)
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8", quant)
    monkeypatch.setattr(vision_bias_residual, "vision_bias_residual", fused)
    mlp = SimpleNamespace(
        linear_fc1=SimpleNamespace(
            bias=fc1_bias, quant_method=SimpleNamespace(apply=first)
        ),
        linear_fc2=SimpleNamespace(
            bias=fc2_bias, quant_method=SimpleNamespace(apply=second)
        ),
    )
    x = torch.zeros(2, 1, 1152, dtype=torch.bfloat16)
    output = patch._forward_mlp_residual(mlp, x, x)
    assert torch.equal(output, x + (raw + fc2_bias))
    assert calls == ["fc1", "gelu_quant", "fc2", "bias_residual"]


def test_deferred_projection_is_not_repeated_on_fallback(monkeypatch):
    calls = []
    x = torch.zeros(2, 1, 1152, dtype=torch.bfloat16)

    def project(layer, value, bias):
        calls.append(bias)
        return value + len(calls)

    class MLP:
        linear_fc1 = SimpleNamespace(bias=x + 3, quant_method=SimpleNamespace(apply=project))
        linear_fc2 = torch.nn.Identity()
        act_fn = torch.nn.Identity()

        def __call__(self, value):
            return project(self.linear_fc1, value, None) + self.linear_fc1.bias

    monkeypatch.setattr(patch, "_supports", lambda *args: True)
    monkeypatch.setattr(patch.mlp_patch, "_supports_fusion", lambda *args: False)
    assert torch.equal(patch._forward_mlp_residual(MLP(), x, x + 2), x + 6)
    assert calls == [None]


def test_padded_mlp_releases_bf16_projection_before_fc2(monkeypatch):
    import weakref
    from vllm_hcu.ops import gelu_quant, vision_padded_linear

    references = []
    q = torch.zeros(2, 1, 4352, dtype=torch.int8)
    scale = torch.ones(2, 1, 1)

    def first(layer, x, bias):
        projection = torch.ones(2, 1, 4304, dtype=torch.bfloat16)
        references.append(weakref.ref(projection))
        return projection

    def quant(projection, bias):
        assert references[0]() is projection
        return q, scale

    def padded(actual_q, actual_scale, weight, weight_scale, bias):
        assert references[0]() is None
        assert actual_q is q and actual_scale is scale and bias is None
        return torch.ones(2, 1, 1152, dtype=torch.bfloat16)

    monkeypatch.setenv("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "1")
    monkeypatch.setattr(patch, "_supports", lambda *args: True)
    monkeypatch.setattr(patch.mlp_patch, "_supports_fusion", lambda *args: True)
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8_padded", quant)
    monkeypatch.setattr(vision_padded_linear, "vision_padded_linear", padded)
    from vllm_hcu.ops import vision_bias_residual
    monkeypatch.setattr(vision_bias_residual, "vision_bias_residual", lambda x, bias, residual: residual + (x + bias))
    mlp = SimpleNamespace(
        linear_fc1=SimpleNamespace(bias=torch.zeros(4304), quant_method=SimpleNamespace(apply=first)),
        linear_fc2=SimpleNamespace(weight=object(), weight_scale=object(), bias=torch.zeros(1152)),
    )
    x = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    assert torch.equal(patch._forward_mlp_residual(mlp, x, x), x * 2)


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("wrapper", [None, "before", "plain", "proxy", "after", "during_attention", "norm_hook"])
def test_block_keeps_attention_and_norm_order(monkeypatch, enabled, wrapper):
    monkeypatch.setenv("VLLM_HCU_VISION_NORM_QUANT", "0")
    monkeypatch.setenv("VLLM_HCU_VISION_ATTN_BIAS_RESIDUAL", "0")
    calls = []
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_RESIDUAL", "1" if enabled else "0")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_RESIDUAL_AUDIT", "0")
    monkeypatch.setattr(patch, "_supports", lambda *args: True)

    class Mlp(torch.nn.Module):
        def forward(self, x):
            calls.append("original_mlp")
            return x

    def proxy(value):
        calls.append("proxy")
        return value + 7

    class Block:
        def __init__(self):
            self.mlp = Mlp()
            if wrapper == "norm_hook":
                self.norm2 = torch.nn.Identity()
                self.norm2.register_forward_hook(self.replace_forward)

        def replace_forward(self, *args):
            calls.append("norm2")
            self.mlp.forward = proxy

        def norm1(self, x):
            calls.append("norm1")
            return x

        def norm2(self, x):
            calls.append("norm2")
            return x

        def attn(self, x, **kwargs):
            calls.append("attention")
            if wrapper == "during_attention":
                self.mlp = proxy
            return x

        def forward(
            self,
            x,
            cu_seqlens,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            max_seqlen,
            sequence_lengths,
        ):
            calls.append("original")
            return x * 4

    def fused(mlp, x, residual):
        calls.append("fused_mlp")
        return residual + x

    def decorate():
        original = Block.forward

        def wrapped(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                    max_seqlen, sequence_lengths):
            calls.append("wrapper")
            return original(self, x, cu_seqlens, rotary_pos_emb_cos, rotary_pos_emb_sin,
                            max_seqlen, sequence_lengths) + 7

        def proxy(self, x, **kwargs):
            calls.append("wrapper")
            return original(self, x, **kwargs) + 7

        if wrapper == "plain":
            Block.forward = wrapped
        elif wrapper == "proxy":
            Block.forward = proxy
        else:
            Block.forward = functools.wraps(original)(proxy)

    monkeypatch.setattr(patch, "_forward_mlp_residual", fused)
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen3_VisionBlock, module.Qwen3_VisionMLP = Block, Mlp
    if wrapper in ("before", "plain", "proxy"):
        decorate()
    original = Block.forward
    assert patch.apply_to_module(module)
    assert Block._vllm_hcu_original_vision_block_forward is original
    assert Block._vllm_hcu_vision_block_entry is Block.forward
    if wrapper == "after":
        decorate()
    assert not patch.apply_to_module(module)
    x = torch.ones(2, 1, 1152)
    result = Block().forward(x, cu_seqlens=None, rotary_pos_emb_cos=None,
                             rotary_pos_emb_sin=None, max_seqlen=None, sequence_lengths=None)
    if wrapper in ("during_attention", "norm_hook"):
        assert torch.equal(result, x * 4 + (7 if enabled else 0))
        assert calls == (["norm1", "attention", "norm2", "proxy"] if enabled else ["original"])
        return
    assert torch.equal(result, x * 4 + (7 if wrapper else 0))
    expected = ["norm1", "attention", "norm2", "fused_mlp"]
    if not enabled or wrapper in ("before", "plain", "proxy"):
        expected = ["original"]
    assert calls == (["wrapper"] if wrapper else []) + expected
