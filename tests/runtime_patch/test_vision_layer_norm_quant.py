from types import SimpleNamespace
from unittest.mock import patch as mock_patch
import weakref

import pytest
import torch

from vllm_hcu.ops import vision_layer_norm_quant as op


def _projection(monkeypatch, unsupported=None):
    from vllm_hcu.platforms import envs as henvs
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8

    monkeypatch.setenv("VLLM_HCU_VISION_NORM_QUANT", "0" if unsupported == "disabled" else "1")
    monkeypatch.setattr(henvs, "custom_quantization_gemm_enabled", lambda: unsupported != "master")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_RMS_QUANT", unsupported != "consumer")
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_SILU_MUL_QUANT", False)
    monkeypatch.setattr(op, "_gfx936", lambda _: unsupported != "arch")
    monkeypatch.setattr(op, "_library_available", lambda: True)
    monkeypatch.setattr(CompressedTensorsW8A8Int8, "supports_quanted_inputs", lambda _: True, raising=False)
    method = type("SlimQuantW4A8Int8LinearMethod", (), {
        "__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8",
        "supports_quanted_inputs": lambda _: True})()
    scheme = object.__new__(CompressedTensorsW8A8Int8)
    scheme.input_symmetric, scheme.is_static_input_scheme = True, False
    return SimpleNamespace(
        quant_method=method,
        scheme=object() if unsupported == "scheme" else scheme,
        tp_size=2 if unsupported == "tp" else 1,
        _forward_hooks={},
        _forward_pre_hooks={},
    )


@pytest.mark.parametrize("unsupported", [None, "disabled", "eps", "hook", "dtype", "master", "consumer", "scheme", "tp", "arch"])
def test_qualification_guard(monkeypatch, unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode

    proj = _projection(monkeypatch, unsupported)
    with torch.no_grad(), FakeTensorMode():
        norm = torch.nn.LayerNorm(1152, eps=1e-5 if unsupported == "eps" else 1e-6, device="cuda", dtype=torch.bfloat16)
        if unsupported == "hook": norm._forward_hooks[1] = object()
        x = torch.empty(17, 1, 1152, device="cuda", dtype=torch.float32 if unsupported == "dtype" else torch.bfloat16)
        assert op.supports(norm, x, proj) is (unsupported is None)


def test_prequant_and_normalized_storage_released_after_fc1(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_SPLIT_PADDING", "0")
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


@pytest.mark.parametrize("error", [OSError("missing optional .so"), RuntimeError("not installed"), AttributeError("missing export")])
def test_optional_library_failure_declines_once_and_original_norm_runs(monkeypatch, error):
    calls = []
    def missing():
        calls.append("load")
        raise error
    monkeypatch.setattr(op, "_library", missing)
    monkeypatch.setattr(op.logger, "warning_once", lambda *a, **k: calls.append("warning"))
    op._library_available.cache_clear()
    try:
        assert not op._library_available() and not op._library_available()
        assert calls == ["load", "warning"]
        x = torch.randn(2, 1152)
        norm = torch.nn.LayerNorm(1152)
        monkeypatch.setattr(op, "supports", lambda *_: op._library_available())
        y, pair = op.apply_or_original(norm, x, object())
        torch.testing.assert_close(y, norm(x))
        assert pair is None
    finally:
        op._library_available.cache_clear()


@pytest.fixture
def norm_inputs(monkeypatch):
    class CPUWithCudaAdmission(torch.Tensor):
        @property
        def is_cuda(self):
            return True

    norm = torch.nn.LayerNorm(1152, eps=1e-6, dtype=torch.bfloat16)
    x = torch.randn(2, 1152, dtype=torch.bfloat16).as_subclass(CPUWithCudaAdmission)
    return norm, x, _projection(monkeypatch)


@pytest.mark.parametrize("name", ["norm1", "norm2"])
@pytest.mark.parametrize("scope", ["instance", "class"])
@torch.no_grad()
def test_norm_forward_preserved_until_removed(monkeypatch, norm_inputs, name, scope):
    from vllm_hcu.patch.worker.op_opt.patch_qwen3_vision_bias_residual import _norm_with_quants

    norm, x, proj = norm_inputs
    x = x.unsqueeze(1)
    apply = op.apply_or_original if name == "norm1" else _norm_with_quants
    owner = type(norm) if scope == "class" else norm
    original = owner.forward
    expected = norm(x)
    calls = []

    def fused(value, weight, bias):
        calls.append("fused")
        scale = torch.ones_like(value[..., :1], dtype=torch.float32)
        return expected, torch.zeros_like(value, dtype=torch.int8), scale

    def customized(*args):
        calls.append(name)
        return original(*args) + 7

    monkeypatch.setattr(op, "vision_layer_norm_quant", fused)
    assert op.supports(norm, x, proj)
    with mock_patch.object(owner, "forward", customized):
        output, pair = apply(norm, x, proj)
        assert calls == [name] and pair is None
        assert torch.equal(output, expected + 7)
        assert not op.supports(norm, x, proj)
    output, pair = apply(norm, x, proj)
    assert calls == [name, "fused"] and pair is not None
    assert torch.equal(output, expected)


def test_global_norm_hook_keeps_original_call_and_modified_output(norm_inputs):
    norm, x, proj = norm_inputs
    with torch.no_grad():
        assert op.supports(norm,x,proj)
        expected=torch.nn.functional.layer_norm(x,[1152],norm.weight,norm.bias,1e-6)+1
        calls=[]
        def observer(module,args,y):
            if module is norm:calls.append('norm');return y+1
        handle=torch.nn.modules.module.register_module_forward_hook(observer)
        try:
            assert not op.supports(norm,x,proj)
            y,pair=op.apply_or_original(norm,x,proj)
            assert pair is None and calls==['norm']
            torch.testing.assert_close(y,expected)
        finally:handle.remove()


def _load_kernel_suite():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "kernels/test_vision_layer_norm_quant_kernel.py"
    spec = importlib.util.spec_from_file_location("vision_norm_kernel_availability_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("current,expected", [(0, False), (1, True)])
def test_kernel_suite_uses_active_hcu(monkeypatch, current, expected):
    devices = ("gfx938", "gfx936:sramecc+")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "current_device", lambda: current)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties",
        lambda index: SimpleNamespace(gcnArchName=devices[index]),
    )
    assert _load_kernel_suite()._supported_device() is expected


@pytest.mark.parametrize("available", [False, True])
def test_kernel_suite_gates_optional_native_library(monkeypatch, available):
    module = _load_kernel_suite()
    calls = []

    def library_available():
        calls.append("native capability")
        return available

    monkeypatch.setattr(op, "_library_available", library_available)
    if available:
        assert module._require_native_library.__wrapped__() is None
    else:
        with pytest.raises(pytest.skip.Exception, match="optional qualified gfx936"):
            module._require_native_library.__wrapped__()
    assert calls == ["native capability"]
