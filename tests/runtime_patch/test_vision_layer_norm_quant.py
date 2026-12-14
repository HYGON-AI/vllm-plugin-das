from types import SimpleNamespace
import weakref

import pytest
import torch

from vllm_hcu.ops import vision_layer_norm_quant as op


@pytest.mark.parametrize("unsupported", [None, "disabled", "eps", "hook", "dtype", "master", "consumer", "scheme", "tp", "arch"])
def test_qualification_guard(monkeypatch, unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from vllm_hcu.platforms import envs as henvs
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8

    monkeypatch.setenv("VLLM_HCU_VISION_NORM_QUANT", "0" if unsupported == "disabled" else "1")
    monkeypatch.setattr(henvs, "custom_quantization_gemm_enabled", lambda: unsupported != "master")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_RMS_QUANT", unsupported != "consumer")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_SILU_MUL_QUANT", False)
    monkeypatch.setattr(op, "_gfx936", lambda _: unsupported != "arch")
    monkeypatch.setattr(CompressedTensorsW8A8Int8, "supports_quanted_inputs", lambda _: True, raising=False)
    method = type("SlimQuantW4A8Int8LinearMethod", (), {
        "__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8",
        "supports_quanted_inputs": lambda _: True})()
    scheme = object.__new__(CompressedTensorsW8A8Int8)
    scheme.input_symmetric, scheme.is_static_input_scheme = True, False
    proj = SimpleNamespace(quant_method=method, scheme=object() if unsupported == "scheme" else scheme,
        tp_size=2 if unsupported == "tp" else 1, _forward_hooks={}, _forward_pre_hooks={})
    with torch.no_grad(), FakeTensorMode():
        norm = torch.nn.LayerNorm(1152, eps=1e-5 if unsupported == "eps" else 1e-6, device="cuda", dtype=torch.bfloat16)
        if unsupported == "hook": norm._forward_hooks[1] = object()
        x = torch.empty(17, 1, 1152, device="cuda", dtype=torch.float32 if unsupported == "dtype" else torch.bfloat16)
        assert op.supports(norm, x, proj) is (unsupported is None)


def test_prequant_and_normalized_storage_released_after_fc1(monkeypatch):
    from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_bias_residual as patch
    from vllm_hcu.ops import gelu_quant, vision_bias_residual

    refs = []
    def producer(norm, x, proj):
        normalized = torch.ones_like(x)
        quanted = torch.ones_like(x, dtype=torch.int8)
        scale = torch.ones(*x.shape[:-1], 1)
        refs.extend(weakref.ref(t) for t in [normalized, quanted, scale])
        return normalized, (quanted, scale)
    projected = torch.zeros(2, 1, 4304, dtype=torch.bfloat16)
    raw = torch.zeros(2, 1, 1152, dtype=torch.bfloat16)
    def first(layer, x, bias, x_and_scale_quanted):
        assert x is refs[0]() and x_and_scale_quanted[0] is refs[1]() and x_and_scale_quanted[1] is refs[2]()
        assert bias is None
        return projected
    gelu_operands = (torch.zeros_like(projected, dtype=torch.int8), torch.ones(2, 1, 1))
    def quant(x, bias):
        assert all(ref() is None for ref in refs)
        return gelu_operands
    def second(layer, x, bias, x_and_scale_quanted):
        assert x_and_scale_quanted is gelu_operands and bias is None
        return raw
    mlp = SimpleNamespace(
        linear_fc1=SimpleNamespace(quant_method=SimpleNamespace(apply=first), bias=torch.zeros(4304, dtype=torch.bfloat16)),
        linear_fc2=SimpleNamespace(quant_method=SimpleNamespace(apply=second), bias=torch.zeros(1152, dtype=torch.bfloat16)))
    monkeypatch.setattr(patch, "_norm_with_quants", producer)
    monkeypatch.setattr(patch, "_supports", lambda *_: True)
    monkeypatch.setattr(patch.mlp_patch, "_supports_fusion", lambda *_: True)
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8", quant)
    monkeypatch.setattr(vision_bias_residual, "vision_bias_residual", lambda x,b,r: x+b+r)
    x = torch.ones(2, 1, 1152, dtype=torch.bfloat16)
    assert torch.equal(patch._forward_mlp_residual(mlp, x, x, input_norm=object()), x)
