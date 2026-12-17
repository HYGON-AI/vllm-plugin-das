# SPDX-License-Identifier: Apache-2.0
"""CPU contracts for DeepSeek V4.1 masked expert kernel selection."""
from types import SimpleNamespace as NS

import pytest
import torch


def test_masked_gemm_forwards_input_device_over_current_device(monkeypatch):
    import sys
    from types import ModuleType
    from hcu_vllm_das.moe import ct_w4a8_hints

    seen = []

    def selector_with_device(m, n, k, experts, device=None):
        seen.append(('with_device', m, n, k, experts, device))
        return {'MODE': 1070} if getattr(device, 'index', None) == 3 else {'MODE': 1642}

    fake_hipc = ModuleType('deepgemm.configs.w4a8_masked_hipc')
    fake_hipc.select_w4a8_hipc_masked_config = selector_with_device
    fake_configs = ModuleType('deepgemm.configs')
    fake_configs.w4a8_masked_hipc = fake_hipc
    fake_deepgemm = ModuleType('deepgemm')
    fake_deepgemm.configs = fake_configs
    monkeypatch.setitem(sys.modules, 'deepgemm', fake_deepgemm)
    monkeypatch.setitem(sys.modules, 'deepgemm.configs', fake_configs)
    monkeypatch.setitem(sys.modules, 'deepgemm.configs.w4a8_masked_hipc', fake_hipc)
    monkeypatch.setattr(ct_w4a8_hints, '_LAST_SELECTOR', (None, False))

    gemm_calls = []

    def fake_gemm(inputs, weights, output, counts, hint, config=None):
        gemm_calls.append((tuple(weights[0].shape), config))
        return 'ok'

    tensor_dev3 = NS(shape=(16, 4, 128), device=torch.device('cuda', 3))
    weights = (torch.empty(16, 128, 128, dtype=torch.int8), torch.empty(16, 256, 1))
    out = torch.empty(16, 4, 256)
    res = ct_w4a8_hints.masked_gemm(fake_gemm, (tensor_dev3, None), weights, out, None, 84)
    assert res == 'ok'
    assert seen == [('with_device', 84, 256, 128, 16, torch.device('cuda', 3))]
    assert gemm_calls == [((16, 256, 64), {'MODE': 1070})]

    def legacy_selector(m, n, k, experts):
        seen.append(('legacy', m, n, k, experts))
        return {'MODE': 1642}

    fake_hipc.select_w4a8_hipc_masked_config = legacy_selector
    res_legacy = ct_w4a8_hints.masked_gemm(fake_gemm, (tensor_dev3, None), weights, out, None, 56)
    assert res_legacy == 'ok'
    assert seen[-1] == ('legacy', 56, 256, 128, 16)
    assert gemm_calls[-1] == ((16, 128, 128), {'MODE': 1642})


@pytest.mark.parametrize("cus, experts, dispatchers, capacity, enabled, expected", [
    (72, 16, 8, 256, True, True),
    (72, 48, 8, 256, True, True),
    (72, 16, 8, 128, True, False),
    (72, 32, 4, 256, True, False),
    (72, 16, 8, 256, False, False),
    (64, 32, 4, 128, True, True),
    (80, 16, 8, 256, True, False),
])
def test_hint_admission(monkeypatch, cus, experts, dispatchers, capacity, enabled, expected):
    from hcu_vllm_das.moe import clamped_int8_admission, ct_w4a8_runtime as runtime

    device = torch.device("cuda:3")

    def properties(index):
        assert index == device
        return NS(gcnArchName="gfx938:sramecc+", multi_processor_count=cus)

    class Experts(runtime.HcuCTMaskedExperts):
        w1_scale = NS(shape=(experts, 4608, 1))
        w2_scale = NS(shape=(experts, 5120, 1))

    monkeypatch.setattr(runtime._Experts, "__init__", lambda *args, **kwargs: None)
    monkeypatch.setattr(clamped_int8_admission, "masked_qualifier", lambda *args: None)
    monkeypatch.setattr(runtime.hcu_env, "resolve",
                        lambda key, host: ("1" if enabled else "0", None))
    monkeypatch.setattr(torch.cuda, "get_device_properties", properties)
    instance = Experts(None, NS(gemm1_clamp_limit=10), (NS(device=device),),
                       None, capacity, dispatchers)
    assert instance._small_batch_hint is expected
