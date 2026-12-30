# SPDX-License-Identifier: Apache-2.0
from types import ModuleType, SimpleNamespace
import pytest
import torch
from vllm_hcu.patch.worker.op_opt import patch_qwen3_vision_gelu_quant as patch


@pytest.mark.parametrize("supported", [True, False])
def test_deferred_bias_is_consumed_or_restored(monkeypatch, supported):
    from vllm_hcu.ops import gelu_quant

    calls = []
    projected, bias, source = torch.tensor(3.0), torch.tensor(2.0), torch.tensor(1.0)

    class MLP:
        def forward(self, x):
            pytest.fail("unexpected original")

        @staticmethod
        def act_fn(x):
            calls.append(("act", x.item()))
            return x + 10

    def apply(layer, x, bias=None):
        assert bias is None and x is source
        calls.append("raw_projection")
        return projected

    MLP.linear_fc1 = SimpleNamespace(
        bias=bias, quant_method=SimpleNamespace(apply=apply)
    )

    class FC2:
        def __call__(self, x):
            return x

        def _forward_with_hcu_quanted(self, x, pair):
            assert x is projected
            return pair

    MLP.linear_fc2 = FC2()
    module = ModuleType(patch.TARGET_MODULE)
    module.Qwen3_VisionMLP = MLP
    monkeypatch.setenv("VLLM_HCU_VISION_GELU_QUANT", "1")
    monkeypatch.setenv("VLLM_HCU_VISION_BIAS_GELU_QUANT", "1")
    monkeypatch.setattr(patch, "_supports_bias_projection", lambda *_: True)
    monkeypatch.setattr(patch, "_supports_fusion", lambda *_: supported)

    def fused(x, b):
        assert x is projected and b is bias
        calls.append("fused_bias")
        return (torch.tensor(7), torch.tensor(8))

    monkeypatch.setattr(gelu_quant, "gelu_quant_int8", fused)
    patch.apply_to_module(module)
    result = MLP().forward(source)
    if supported:
        assert result[0].item() == 7 and calls == ["raw_projection", "fused_bias"]
    else:
        assert result.item() == 15 and calls == ["raw_projection", ("act", 5.0)]
