# SPDX-License-Identifier: Apache-2.0
"""Check dispatch and fallback behavior independently of HCU arithmetic."""

from types import ModuleType, SimpleNamespace

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_gelu_quant as patch


@pytest.mark.parametrize("enabled", [False, True])
def test_patch_is_idempotent_and_preserves_fallback(monkeypatch, enabled):
    from vllm_hcu.ops import gelu_quant

    calls = []

    class MLP:
        def forward(self, x):
            calls.append("original")
            return x + 10

        def linear_fc1(self, x):
            calls.append("fc1")
            return x + 1

        def act_fn(self, x):
            calls.append("activation")
            return x + 2

        def linear_fc2(self, x):
            calls.append("fc2")
            return x + 3

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen3_VisionMLP = MLP
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", str(int(enabled)))
    monkeypatch.setattr(patch, "_supports_fusion", lambda *_: False)
    monkeypatch.setattr(
        gelu_quant, "gelu_quant_int8", lambda *_: pytest.fail("unexpected fusion")
    )
    assert patch.apply_to_module(module)
    assert not patch.apply_to_module(module)
    assert MLP().forward(torch.tensor(1)).item() == (7 if enabled else 11)
    assert calls == (["fc1", "activation", "fc2"] if enabled else ["original"])


def test_supported_path_passes_prequantized_operand_once(monkeypatch):
    from vllm_hcu.ops import gelu_quant

    x = torch.tensor(3)
    projected = x + 1
    quanted = (torch.tensor(5), torch.tensor(6))
    calls = []

    class MLP:
        def forward(self, x):
            pytest.fail("original unexpectedly used")

        def linear_fc1(self, x):
            calls.append("fc1")
            return projected

        linear_fc2 = SimpleNamespace(
            _forward_with_hcu_quanted=lambda value, pair: (value, pair)
        )

    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen3_VisionMLP = MLP
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setattr(patch, "_supports_fusion", lambda *_: True)
    monkeypatch.setattr(gelu_quant, "gelu_quant_int8", lambda value: quanted)
    patch.apply_to_module(module)
    value, pair = MLP().forward(x)
    assert value is projected and pair is quanted and calls == ["fc1"]


@pytest.mark.parametrize("shape", [(17, 4304), (17, 1, 4304), (3, 17, 4304)])
def test_fake_preserves_quantized_operand_and_scale_shapes(shape):
    from vllm_hcu.ops.gelu_quant import _gelu_quant_fake

    q, s = _gelu_quant_fake(torch.empty(shape, device="meta", dtype=torch.bfloat16))
    assert q.shape == shape and q.dtype == torch.int8
    assert s.shape == (*shape[:-1], 1) and s.dtype == torch.float32


@pytest.mark.parametrize(
    "shape,dtype", [((2, 4304), torch.float32), ((4304,), torch.bfloat16)]
)
def test_kernel_rejects_unsupported_cpu_input(shape, dtype):
    from vllm_hcu.ops.gelu_quant import gelu_quant_int8

    with pytest.raises(ValueError, match="contiguous 2D/3D HCU BF16"):
        gelu_quant_int8(torch.empty(shape, dtype=dtype))


@pytest.mark.parametrize(
    "unsupported",
    [
        None,
        "master",
        "consumer",
        "static",
        "asymmetric",
        "tp",
        "width",
        "dtype",
        "cpu",
        "strided",
        "tanh",
        "scheme",
        "wrapper",
        "rank3",
        "fc2_hook",
        "fc2_pre_hook",
        "act_hook",
        "act_pre_hook",
    ],
)
def test_fusion_guard_rejects_non_equivalent_routes(monkeypatch, unsupported):
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import (
        CompressedTensorsW8A8Int8,
    )
    from vllm_hcu.platforms import envs as henvs
    from vllm.model_executor.layers.linear import RowParallelLinear

    monkeypatch.setattr(
        henvs, "custom_quantization_gemm_enabled", lambda: unsupported != "master"
    )
    monkeypatch.setattr(
        henvs, "VLLM_HCU_USE_FUSED_SILU_MUL_QUANT", unsupported != "consumer"
    )
    monkeypatch.setattr(henvs, "VLLM_HCU_USE_FUSED_RMS_QUANT", False)
    scheme = object.__new__(CompressedTensorsW8A8Int8)
    scheme.is_static_input_scheme = unsupported == "static"
    scheme.input_symmetric = unsupported != "asymmetric"
    monkeypatch.setattr(
        CompressedTensorsW8A8Int8,
        "supports_quanted_inputs",
        lambda _: True,
        raising=False,
    )

    class WrappedLinear(RowParallelLinear):
        pass

    cls = WrappedLinear if unsupported == "wrapper" else RowParallelLinear
    fc2 = object.__new__(cls)
    torch.nn.Module.__init__(fc2)
    fc2.scheme = object() if unsupported == "scheme" else scheme
    fc2.tp_size = 2 if unsupported == "tp" else 1
    fc2._forward_with_hcu_quanted = lambda *_: None
    mlp = SimpleNamespace(
        linear_fc2=fc2,
        act_fn=torch.nn.GELU(approximate="tanh" if unsupported == "tanh" else "none"),
    )
    if unsupported == "fc2_hook": fc2._forward_hooks[1] = object()
    if unsupported == "fc2_pre_hook": fc2._forward_pre_hooks[1] = object()
    if unsupported == "act_hook": mlp.act_fn._forward_hooks[1] = object()
    if unsupported == "act_pre_hook": mlp.act_fn._forward_pre_hooks[1] = object()
    x = SimpleNamespace(
        ndim=3 if unsupported == "rank3" else 2,
        shape=(32, 1, 4304)
        if unsupported == "rank3"
        else (32, 4096 if unsupported == "width" else 4304),
        dtype=torch.float16 if unsupported == "dtype" else torch.bfloat16,
        is_cuda=unsupported != "cpu",
        is_contiguous=lambda: unsupported != "strided",
    )
    assert patch._supports_fusion(mlp, x) is (unsupported in (None, "rank3"))


def test_real_module_hooks_modify_fallback_outputs(monkeypatch):
    from vllm_hcu.ops import gelu_quant
    from vllm_hcu.platforms import envs as henvs
    from vllm.model_executor.layers.linear import RowParallelLinear
    from vllm.model_executor.layers.quantization.compressed_tensors.schemes.compressed_tensors_w8a8_int8 import CompressedTensorsW8A8Int8
    from types import MethodType
    class CPUWithCudaAdmission(torch.Tensor):
        @property
        def is_cuda(self):return True
    scheme = object.__new__(CompressedTensorsW8A8Int8)
    scheme.is_static_input_scheme, scheme.input_symmetric = False, True
    monkeypatch.setattr(CompressedTensorsW8A8Int8, 'supports_quanted_inputs', lambda _: True, raising=False)
    monkeypatch.setattr(henvs, 'custom_quantization_gemm_enabled', lambda: True)
    monkeypatch.setattr(henvs, 'VLLM_HCU_USE_FUSED_SILU_MUL_QUANT', True)
    monkeypatch.setattr(henvs, 'VLLM_HCU_USE_FUSED_RMS_QUANT', False)
    fc2 = object.__new__(RowParallelLinear);torch.nn.Module.__init__(fc2)
    fc2.scheme, fc2.tp_size = scheme, 1
    fc2.forward = MethodType(lambda self, x: x + 3, fc2)
    fc2._forward_with_hcu_quanted = lambda *_: pytest.fail('hooks bypassed')
    class MLP:
        def __init__(self):
            self.linear_fc1=torch.nn.Identity();self.act_fn=torch.nn.GELU();self.linear_fc2=fc2
        def forward(self,x):return self.linear_fc2(self.act_fn(self.linear_fc1(x)))
    mlp=MLP();x=torch.ones(2,4304,dtype=torch.bfloat16).as_subclass(CPUWithCudaAdmission)
    assert patch._supports_fusion(mlp,x)  # all non-hook admission is genuinely satisfied
    calls=[]
    mlp.act_fn.register_forward_pre_hook(lambda m,a:(calls.append('act_pre') or torch.zeros_like(a[0]),))
    fc2.register_forward_hook(lambda m,a,y:(calls.append('fc2_post') or y+7))
    monkeypatch.setenv('VLLM_HCU_VISION_GELU_QUANT','1')
    monkeypatch.setenv('VLLM_HCU_VISION_BIAS_GELU_QUANT','0')
    monkeypatch.setenv('VLLM_HCU_VISION_FC2_PADDING','0')
    monkeypatch.setattr(gelu_quant,'gelu_quant_int8',lambda *_:pytest.fail('hooks bypassed'))
    target=ModuleType(patch.TARGET_MODULE);target.Qwen3_VisionMLP=MLP
    patch.apply_to_module(target)
    torch.testing.assert_close(mlp.forward(x),torch.full_like(x,10))
    assert calls==['act_pre','fc2_post']
