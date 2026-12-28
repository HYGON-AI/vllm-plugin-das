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
    bound = ct_w4a8_hints.bind_masked_gemm(fake_gemm)
    res = bound((tensor_dev3, None), weights, out, None, 84)
    assert res == 'ok'
    assert seen == [('with_device', 84, 256, 128, 16, torch.device('cuda', 3))]
    assert gemm_calls == [((16, 256, 64), {'MODE': 1070})]

    def legacy_selector(m, n, k, experts):
        seen.append(('legacy', m, n, k, experts))
        return {'MODE': 1642}

    fake_hipc.select_w4a8_hipc_masked_config = legacy_selector
    res_legacy = bound((tensor_dev3, None), weights, out, None, 56)
    assert res_legacy == 'ok'
    assert seen[-1] == ('legacy', 56, 256, 128, 16)
    assert gemm_calls[-1] == ((16, 128, 128), {'MODE': 1642})

    def positional(m, n, k, experts, device=None, /):
        return {'MODE': 1642}

    fake_hipc.select_w4a8_hipc_masked_config = positional
    assert ct_w4a8_hints.masked_gemm(fake_gemm, (tensor_dev3, None), weights, out, None, 56) == 'ok'
    # gfx936 selects a 3D view for this capacity even without the small-batch hint.
    fake_hipc.select_w4a8_hipc_masked_config = lambda *a: {'MODE': '1070'}
    n32 = weights[0].view(16, 2, 8, 4, 32, 8)
    bound((tensor_dev3, None), (n32, weights[1]), out, None, 128)
    assert gemm_calls[-1] == ((16, 256, 64), {'MODE': '1070'})

    def legacy_gemm(inputs, packed, output, counts, hint):
        return packed[0].shape

    legacy = ct_w4a8_hints.bind_masked_gemm(legacy_gemm)
    assert legacy((tensor_dev3, None), (n32, weights[1]), out, None, 128) == (16, 256, 64)
    fake_hipc.select_w4a8_hipc_masked_config = legacy_selector
    assert legacy((tensor_dev3, None), (n32, weights[1]), out, None, 128) == n32.shape

    def broken(*args, **kwargs):
        gemm_calls.append(kwargs)
        raise TypeError("inside kernel")

    before = len(gemm_calls)
    with pytest.raises(TypeError, match="inside kernel"):
        ct_w4a8_hints.bind_masked_gemm(broken)((tensor_dev3, None), weights, out, None, 56)
    assert gemm_calls[before:] == [{'config': {'MODE': 1642}}]
    del fake_hipc.select_w4a8_hipc_masked_config
    assert ct_w4a8_hints.bind_masked_gemm(fake_gemm) is fake_gemm
    assert ct_w4a8_hints.bind_masked_gemm(None) is None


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

    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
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


@pytest.mark.parametrize('experts,topk', [(16, 3), (48, 6)])
def test_master_off_keeps_native_masked_experts(monkeypatch, experts, topk):
    from unittest.mock import Mock
    from hcu_vllm_das.moe import clamped_int8_admission, ct_w4a8_runtime as runtime

    class Experts(runtime.HcuCTMaskedExperts):
        w1_scale = NS(shape=(experts, 4608, 1))
        w2_scale = NS(shape=(experts, 5120, 1))
        quant_config = NS(gemm1_clamp_limit=10)
        max_num_tokens, num_dispatchers = 256, 8

        def _check(self, *args):
            pass

        def moe_problem_size(self, *args):
            return experts, 2048, 4608, 5120, topk

    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '0')
    monkeypatch.setenv('HCU_DSV41_W4A8_MOE_EXPECTED_M', '1')
    monkeypatch.setattr(runtime._Experts, '__init__', lambda *args, **kwargs: None)
    monkeypatch.setattr(runtime, '_resize_cache', lambda *args: object())
    probe = Mock(side_effect=AssertionError('master OFF must skip qualification'))
    monkeypatch.setattr(clamped_int8_admission, 'masked_qualifier', probe)
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda dev: NS(
        gcnArchName='gfx938', multi_processor_count=72))
    ops = Mock()
    ops.clamp_quant_ep.return_value = (object(), object())
    weights = (NS(device=torch.device('cuda:3')), object())
    layer = Experts(None, Experts.quant_config, weights, ops, 256, 8)
    assert not layer._small_batch_hint and not layer._live_row_activation
    layer.apply(None, None, None, None, None, NS(shape=(4, topk)), None, experts * 8,
                None, None, None, None, None, NS(expert_num_tokens=object()), False)
    probe.assert_not_called()
    assert [call.args[-1] for call in ops.gemm_masked.call_args_list] == [2048, 2048]
    ops.clamp_quant_ep.assert_called_once()
    assert ops.clamp_quant_ep.call_args.kwargs['expect_m'] == 2048
