from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.ops import vision_bias_rotary as bias_op
from vllm_hcu.patch.worker.op_opt import patch_qwen_vision_strided_rope as patch


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "master",
        "fusion",
        "return_bias",
        "skip",
        "gather",
        "method",
        "bias_none",
        "bias_shape",
        "bias_dtype",
    ],
)
def test_bias_guard_keeps_original_projection(monkeypatch, unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode

    from vllm_hcu.platforms import envs as henvs

    monkeypatch.setattr(
        henvs, "custom_quantization_gemm_enabled", lambda: unsupported != "master"
    )
    monkeypatch.setattr(
        henvs, "VLLM_HCU_USE_FUSED_SILU_MUL_QUANT", unsupported != "fusion"
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_RMS_QUANT", False)
    method = type(
        "Other" if unsupported == "method" else "SlimQuantW4A8Int8LinearMethod", (), {}
    )
    method.__module__ = "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
    with FakeTensorMode():
        x = torch.empty(8, 1, 1152, device="cuda", dtype=torch.bfloat16)
        bias = (
            None
            if unsupported == "bias_none"
            else torch.empty(
                1152 if unsupported == "bias_shape" else 3456,
                device="cuda",
                dtype=torch.float32 if unsupported == "bias_dtype" else torch.bfloat16,
            )
        )
        qkv = SimpleNamespace(
            return_bias=unsupported != "return_bias",
            skip_bias_add=unsupported == "skip",
            gather_output=unsupported == "gather",
            quant_method=method(),
            bias=bias,
        )
        assert patch._supports_bias_projection(SimpleNamespace(qkv=qkv), x) is (
            unsupported is None
        )


@pytest.mark.parametrize("supported", [False, True])
def test_bias_forward_defers_only_qualified_bias(monkeypatch, supported):
    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT", "0")
    monkeypatch.setattr(patch, "_supports", lambda *args: True)
    monkeypatch.setattr(patch, "_supports_bias_projection", lambda *args: supported)
    from vllm_hcu.ops import vision_strided_rotary as rotary_op

    calls = []
    raw = torch.arange(2 * 3456).reshape(2, 1, 3456).to(torch.bfloat16)
    bias = torch.ones(3456, dtype=torch.bfloat16)

    def rotate(x, cos, sin):
        calls.append("rotary")
        return x.view(2, 3, 16, 72)[:, :2].permute(1, 0, 2, 3).contiguous()

    def fused(x, b, cos, sin):
        assert x is raw and b is bias
        calls.append("fused")
        biased = x + b
        return rotate(biased, cos, sin), biased.view(2, 3, 16, 72)[:, 2].unsqueeze(
            0
        ).contiguous()

    class Qkv:
        def __init__(self):
            self.bias = bias
            self.quant_method = SimpleNamespace(apply=self.apply)

        def apply(self, layer, x, bias=None):
            assert layer is self and bias is None
            calls.append("native_no_bias")
            return raw

        def __call__(self, x):
            calls.append("native_with_bias")
            return raw + self.bias, None

    class Attention:
        def __init__(self):
            self.qkv = Qkv()

        def forward(
            self,
            x,
            cu_seqlens,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            max_seqlen,
            sequence_lengths,
        ):
            raise AssertionError("qualified wrapper should run")

        def attn(self, **kwargs):
            assert torch.equal(
                kwargs["value"], (raw + bias).view(2, 3, 16, 72)[:, 2].unsqueeze(0)
            )
            return kwargs["query"]

        def proj(self, x):
            return x, None

    monkeypatch.setattr(bias_op, "vision_bias_rotary", fused)
    monkeypatch.setattr(rotary_op, "vision_strided_rotary", rotate)
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    assert patch.apply_to_module(module)
    Attention().forward(
        torch.zeros(2, 1, 1152, dtype=torch.bfloat16), None, None, None, None, None
    )
    assert calls == (
        ["native_no_bias", "fused", "rotary"]
        if supported
        else ["native_with_bias", "rotary"]
    )


def test_unbiased_qkv_is_released_before_attention(monkeypatch):
    import weakref

    monkeypatch.setenv("VLLM_HCU_VISION_STRIDED_ROPE", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_ROTARY_AUDIT", "0")
    monkeypatch.setattr(patch, "_supports", lambda *args: True)
    monkeypatch.setattr(patch, "_supports_bias_projection", lambda *args: True)
    raw_refs = []

    def project(layer, x, bias):
        assert bias is None
        raw = torch.zeros(2, 1, 3456, dtype=torch.bfloat16)
        raw_refs.append(weakref.ref(raw))
        return raw

    def fuse(raw, bias, cos, sin):
        return (
            raw.view(2, 3, 16, 72)[:, :2].permute(1, 0, 2, 3).clone(),
            raw.view(2, 3, 16, 72)[:, 2].unsqueeze(0).clone(),
        )

    class Attention:
        def __init__(self):
            self.qkv = SimpleNamespace(
                bias=torch.zeros(3456), quant_method=SimpleNamespace(apply=project)
            )

        def forward(
            self,
            x,
            cu_seqlens,
            rotary_pos_emb_cos,
            rotary_pos_emb_sin,
            max_seqlen,
            sequence_lengths,
        ):
            raise AssertionError("qualified wrapper should run")

        def attn(self, **kwargs):
            assert raw_refs and raw_refs[0]() is None
            return kwargs["query"]

        def proj(self, x):
            return x, None

    monkeypatch.setattr(bias_op, "vision_bias_rotary", fuse)
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen2_5_VisionAttention = Attention
    patch.apply_to_module(module)
    Attention().forward(
        torch.zeros(2, 1, 1152, dtype=torch.bfloat16), None, None, None, None, None
    )
