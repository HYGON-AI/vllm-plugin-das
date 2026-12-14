from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.ops import gelu_quant, vision_padded_linear
from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_gelu_quant as patch


@pytest.mark.parametrize("shape", [(8, 4304), (8, 1, 4304)])
def test_padded_fake_retains_leading_dimensions(shape):
    x = torch.empty(shape, device="meta", dtype=torch.bfloat16)
    q, s = gelu_quant._gelu_quant_padded_fake(x)
    assert q.shape == (*shape[:-1], 4352) and s.shape == (*shape[:-1], 1)
    out = vision_padded_linear._fake(q, s, None, None)
    assert out.shape == (*shape[:-1], 1152) and out.dtype == torch.bfloat16


def test_padding_cache_tracks_weight_version_and_pointer():
    fn = vision_padded_linear._padded_weight
    fn.cache_clear()
    weight = torch.ones(2, 7, dtype=torch.int8)
    first = fn(weight, weight.data_ptr(), weight._version)
    assert fn(weight, weight.data_ptr(), weight._version) is first
    weight.add_(1)
    second = fn(weight, weight.data_ptr(), weight._version)
    assert (
        second is not first and first[:, :7].eq(1).all() and second[:, :7].eq(2).all()
    )
    weight.data = weight.clone()
    third = fn(weight, weight.data_ptr(), weight._version)
    assert third is not second and third[:, 7:].eq(0).all()
    fn.cache_clear()


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "return_bias",
        "skip_bias",
        "dtype",
        "method",
        "weight_shape",
        "weight_dtype",
        "weight_stride",
        "scale_shape",
        "scale_dtype",
        "bias_dtype",
        "zp",
        "azp",
        "hooks",
    ],
)
def test_fc2_guard_rejects_non_equivalent_routes(unsupported):
    from torch._subclasses.fake_tensor import FakeTensorMode

    with FakeTensorMode():
        weight = torch.empty(1152, 4304, device="cuda", dtype=torch.int8)
        if unsupported == "weight_shape":
            weight = torch.empty(1024, 4304, device="cuda", dtype=torch.int8)
        if unsupported == "weight_dtype":
            weight = weight.to(torch.float32)
        if unsupported == "weight_stride":
            weight = torch.empty(1152, 8608, device="cuda", dtype=torch.int8)[:, ::2]
        scale = torch.empty(
            1 if unsupported == "scale_shape" else 1152,
            device="cuda",
            dtype=torch.bfloat16 if unsupported == "scale_dtype" else torch.float32,
        )
        bias = torch.empty(
            1152,
            device="cuda",
            dtype=torch.float32 if unsupported == "bias_dtype" else torch.bfloat16,
        )
        method = type(
            "SlimQuantW4A8Int8LinearMethod",
            (),
            {
                "__module__": "vllm_hcu.model_executor.layers.quantization.slimquant_w4a8"
            },
        )()
        fc2 = SimpleNamespace(
            weight=weight,
            weight_scale=scale,
            bias=bias,
            return_bias=unsupported == "return_bias",
            skip_bias_add=unsupported == "skip_bias",
            params_dtype=torch.float32 if unsupported == "dtype" else torch.bfloat16,
            quant_method=object() if unsupported == "method" else method,
            input_zero_point=1 if unsupported == "zp" else None,
            azp_adj=1 if unsupported == "azp" else None,
            _forward_hooks={1: 1} if unsupported == "hooks" else {},
            _forward_pre_hooks={},
        )
        assert patch._supports_padded_fc2(SimpleNamespace(linear_fc2=fc2)) is (
            unsupported is None
        )


@pytest.mark.parametrize("audit", [False, True])
def test_mlp_passes_padded_operands_and_fails_on_audit_mismatch(monkeypatch, audit):
    x = torch.tensor(1)
    projected = x + 1
    q, s = torch.tensor(3), torch.tensor(4)
    calls = []
    fc2 = SimpleNamespace(
        weight=torch.tensor(5),
        weight_scale=torch.tensor(6),
        bias=torch.tensor(7),
        _forward_with_hcu_quanted=lambda *_: torch.tensor(999),
    )

    class MLP:
        linear_fc2 = fc2

        def forward(self, x):
            return x

        def linear_fc1(self, x):
            return projected

    target = ModuleType(patch.TARGET_MODULE)
    target.Qwen3_VisionMLP = MLP
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_GELU_QUANT", "0")
    monkeypatch.setenv("VLLM_HCU_VISION_FC2_PADDING_AUDIT", str(int(audit)))
    monkeypatch.setattr(patch, "_supports_fusion", lambda *_: True)
    monkeypatch.setattr(patch, "_supports_padded_fc2", lambda *_: True)
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8_padded", lambda *_: (q, s))
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8", lambda *_: (q, s))

    def native(q_in, s_in, w, ws, b):
        assert (
            q_in is q
            and s_in is s
            and w is fc2.weight
            and ws is fc2.weight_scale
            and b is fc2.bias
        )
        calls.append("padded")
        return torch.tensor(42)

    monkeypatch.setattr(vision_padded_linear, "vision_padded_linear", native)
    patch.apply_to_module(target)
    if audit:
        with pytest.raises(RuntimeError, match="changed"):
            MLP().forward(x)
    else:
        assert MLP().forward(x).item() == 42
    assert calls == ["padded"]


def test_bias_guard_respects_quantization_master(monkeypatch):
    from vllm_hcu.platforms import envs as henvs

    monkeypatch.setattr(henvs, "custom_quantization_gemm_enabled", lambda: False)
    assert not patch._supports_bias_projection(None, None)
