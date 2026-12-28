# SPDX-License-Identifier: Apache-2.0
"""CPU ABI checks for the direct-to-gate-buffer INT8 gate path."""
from types import SimpleNamespace as NS

import torch

from hcu_vllm_das.models.hy_v4_flash import attention
from hcu_vllm_das.quantization.minimax31_w8a8 import MiniMax31HipBlasLtInt8Kernel


class DummyKernel(MiniMax31HipBlasLtInt8Kernel):
    def __init__(self, result=False):
        self.result = result
        self.calls = []
        self._logged = set()

    def _get_layer_params(self, layer):
        return self.params

    def apply_weights_into(self, layer, x, out, bias=None):
        self.calls.append((layer, x, out, bias))
        return self.result


class ABIKernel(MiniMax31HipBlasLtInt8Kernel):
    def __init__(self):
        self._logged = set()

    def _get_layer_params(self, layer):
        return self.params


def test_write_linear_gate_prefers_direct_out_buffer():
    kernel = DummyKernel(result=True)
    layer = NS(scheme=NS(kernel=kernel))

    def linear_gate(x):
        raise AssertionError("fallback linear_gate should not run")

    layer.__call__ = linear_gate
    owner = NS(linear_gate=layer)
    hidden = torch.zeros((2, 4), dtype=torch.bfloat16)
    gate = torch.zeros((2, 4), dtype=torch.bfloat16)
    attention._write_linear_gate(owner, hidden, gate)
    assert kernel.calls == [(layer, hidden, gate, None)]


def test_write_linear_gate_falls_back_to_copy():
    kernel = DummyKernel(result=False)
    produced = torch.full((2, 4), 3.0, dtype=torch.bfloat16)

    class LinearGate:
        scheme = NS(kernel=kernel)

        def __call__(self, x):
            return produced, None

    owner = NS(linear_gate=LinearGate())
    hidden = torch.zeros((2, 4), dtype=torch.bfloat16)
    gate = torch.zeros((2, 4), dtype=torch.bfloat16)
    attention._write_linear_gate(owner, hidden, gate)
    assert torch.equal(gate, produced)
    assert kernel.calls == [(owner.linear_gate, hidden, gate, None)]


def test_triton_gate_helper_rejects_cpu_and_bad_config():
    config = NS(is_static_input_scheme=False, input_symmetric=True,
                is_channelwise=True)
    bad_config = NS(is_static_input_scheme=False, input_symmetric=False,
                    is_channelwise=True)

    class _QuantOps:
        pass

    def _apply(self, layer, x, bias=None):
        raise AssertionError("fallback should not run")

    import sys
    import types
    from types import MethodType

    mod = types.ModuleType("_fake_gate_triton")
    mod.triton_scaled_mm = object()
    mod._hcu_lightop_scaled_mm = (mod.triton_scaled_mm, ("auto", False))
    sys.modules[mod.__name__] = mod
    try:
        namespace = {"ops": _QuantOps()}
        bound = types.FunctionType(_apply.__code__, namespace, "_apply")
        kernel_cls = type("TritonInt8ScaledMMLinearKernel", (), {
            "__module__": mod.__name__,
            "_get_layer_params": lambda self, layer: (None,) * 5,
        })
        kernel = kernel_cls()
        kernel.apply_weights = MethodType(bound, kernel)
        kernel.config = config
        hidden = torch.zeros((4, 32), dtype=torch.bfloat16)
        gate = torch.zeros((4, 32), dtype=torch.bfloat16)
        layer = NS()
        # CPU tensors must be rejected before any LightOp call.
        assert attention._try_triton_lightop_gate_into(
            layer, kernel, hidden, gate) is False
        kernel.config = bad_config
        assert attention._try_triton_lightop_gate_into(
            layer, kernel, hidden, gate) is False
        # A kernel outside the qualified Triton path must fall back to copy.
        produced = torch.full((4, 32), 5.0, dtype=torch.bfloat16)

        class LinearGate:
            scheme = NS(kernel=kernel)

            def __call__(self, x):
                return produced, None

        owner = NS(linear_gate=LinearGate())
        attention._write_linear_gate(owner, hidden, gate)
        assert torch.equal(gate, produced)
    finally:
        sys.modules.pop(mod.__name__, None)


def test_triton_gate_helper_accepts_vllm_quantizer_binding_guard():
    """HY4-Flash keeps the stock Triton apply_weights and vLLM quantizer."""
    config = NS(is_static_input_scheme=False, input_symmetric=True,
                is_channelwise=True)

    def _apply(self, layer, x, bias=None):
        raise AssertionError("fallback should not run")

    import sys
    import types
    from types import MethodType

    mod = types.ModuleType("_fake_gate_triton_vllm")
    mod.triton_scaled_mm = object()
    mod._hcu_lightop_scaled_mm = (mod.triton_scaled_mm, ("auto", False))
    sys.modules[mod.__name__] = mod
    try:
        def scaled_int8_quant(x, scale=None, azp=None, symmetric=True):
            raise AssertionError("CPU tensors must be rejected before quantize")

        namespace = {"ops": NS(scaled_int8_quant=scaled_int8_quant)}
        bound = types.FunctionType(_apply.__code__, namespace, "_apply")
        kernel_cls = type("TritonInt8ScaledMMLinearKernel", (), {
            "__module__": mod.__name__,
            "_get_layer_params": lambda self, layer: (None,) * 5,
        })
        kernel = kernel_cls()
        kernel.apply_weights = MethodType(bound, kernel)
        kernel.config = config
        hidden = torch.zeros((4, 32), dtype=torch.bfloat16)
        gate = torch.zeros((4, 32), dtype=torch.bfloat16)
        assert attention._try_triton_lightop_gate_into(
            NS(), kernel, hidden, gate) is False
    finally:
        sys.modules.pop(mod.__name__, None)


def test_apply_weights_into_rejects_cpu_and_bad_output_shape():
    kernel = ABIKernel()
    k, n = 32, 32
    w_nk = torch.zeros((n, k), dtype=torch.int8)
    kernel.params = (w_nk.t(), torch.ones((n, 1), dtype=torch.float32),
                     None, None, None)
    layer = NS()
    x = torch.zeros((4, k), dtype=torch.bfloat16)
    out = torch.zeros((4, n), dtype=torch.bfloat16)
    # CPU inputs are not qualified; fall back to the original path.
    assert kernel.apply_weights_into(layer, x, out) is False
    # Wrong output shape is also rejected before any GPU work.
    assert kernel.apply_weights_into(layer, x, torch.zeros((3, n),
                                                           dtype=torch.bfloat16)) is False
