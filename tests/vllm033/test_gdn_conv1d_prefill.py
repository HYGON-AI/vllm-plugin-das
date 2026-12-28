# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das import gdn_conv1d_prefill as conv


def metadata(lengths):
    return NS(num_prefills=len(lengths), num_decodes=0, num_spec_decodes=0,
              num_prefill_tokens=sum(lengths), num_actual_tokens=sum(lengths),
              spec_sequence_masks=None)


@pytest.mark.parametrize("lengths,expected", [
    ([512], 512), ([257, 256], 257), ([6145, 4095], 6145), ([65] * 8, 65),
    ([511], None), ([10241], None), ([1, 512], None), ([128] * 9, None),
])
def test_host_length_guard(lengths, expected):
    common = NS(query_start_loc_cpu=torch.tensor([0, *lengths]).cumsum(0))
    meta = metadata(lengths)
    assert conv._max_length(meta, common) == expected
    meta.num_decodes = 1
    assert conv._max_length(meta, common) is None
    meta.num_decodes, meta.num_spec_decodes = 0, 1
    assert conv._max_length(meta, common) is None
    assert conv._max_length(metadata(lengths), NS()) is None


def test_missing_metadata_and_cpu_fallback():
    module = NS(causal_conv1d_fn=Mock(return_value="original"))
    kernel = Mock()
    builder = NS(build=Mock(return_value=metadata([512])))
    conv._install(module, builder, kernel)
    wrapper = module.causal_conv1d_fn
    conv._install(module, builder, kernel)
    assert module.causal_conv1d_fn is wrapper
    meta = builder.build(None, 0, NS(query_start_loc_cpu=torch.tensor([0, 512])))
    assert meta._hcu_conv_max_length == 512
    assert wrapper(torch.empty(1), None, None, metadata=meta) == "original"
    assert wrapper(None, None, None) == "original"
    kernel.assert_not_called()


def test_launch_error_does_not_retry_state_update(monkeypatch):
    original = Mock()
    module = NS(causal_conv1d_fn=original)
    kernel = Mock(side_effect=RuntimeError("launch failed"))
    conv._install(module, NS(build=Mock()), kernel)
    monkeypatch.setattr(conv, "_eligible", lambda *args: True)
    with pytest.raises(RuntimeError, match="launch failed"):
        module.causal_conv1d_fn(
            torch.empty(2, 2), None, None, conv_states=None, cache_indices=None,
            query_start_loc=None, has_initial_state=None, metadata=NS(_hcu_conv_max_length=512),
        )
    original.assert_not_called()


@pytest.mark.hcu
@pytest.mark.parametrize("sd", [False, True])
def test_gdn_prefill_native_dispatch_and_replay(sd):
    import os

    if os.getenv("VLLM033_HCU_TEST") != "1" or not torch.cuda.is_available():
        pytest.skip("needs an HCU")
    from aiter.ops import fla

    kernel = getattr(fla, "gdn_conv1d_prefill_mixed", None)
    if kernel is None:
        pytest.skip("requires the AITER mixed-output prefill kernel")
    original = Mock(return_value=None)
    module = NS(causal_conv1d_fn=original)
    builder = NS(build=Mock(return_value=metadata([257, 256])))
    conv._install(module, builder, kernel)
    offsets = torch.tensor([0, 257, 513], dtype=torch.int32)
    meta = builder.build(None, 0, NS(query_start_loc_cpu=offsets))
    opts = dict(device="cuda", dtype=torch.bfloat16)
    x = torch.randn(513, 8200, **opts)[:, :8192]
    w = torch.randn(8192, 4, **opts)
    pool = torch.randn(4, 6, 8192, **opts).transpose(1, 2)
    if not sd:
        pool = pool.contiguous()
    initial = pool.clone()
    slots = torch.tensor([[3, -1], [1, -1]], device="cuda", dtype=torch.int32)[:, 0]
    history = torch.tensor([True, False], device="cuda")
    kwargs = dict(metadata=meta, activation="silu", conv_states=pool, cache_indices=slots,
                  query_start_loc=offsets.cuda(), has_initial_state=history)

    def invoke():
        return module.causal_conv1d_fn(x.T, w, None, **kwargs)

    invoke()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = invoke()
    for _ in range(2):
        x.neg_()
        history.logical_not_()
        pool.copy_(initial)
        graph.replay()
        expected = []
        for i, seq in enumerate(x.split([257, 256])):
            old = initial[3 - 2 * i, :, :3].T if history[i] else x.new_zeros(3, 8192)
            joined = torch.cat([old, seq])
            acc = torch.zeros_like(seq, dtype=torch.float32)
            for j in range(4):
                acc += (joined[j:j + len(seq)] * w[:, j]).float()
            expected.append((acc / (1 + torch.exp2(-1.4426950408889634 * acc))).bfloat16())
            assert torch.equal(pool[3 - 2 * i, :, :3].T, seq[-3:])
        assert torch.equal(result.T, torch.cat(expected))
        assert torch.equal(pool[:, :, 3:], initial[:, :, 3:])
    original.assert_not_called()
    kwargs["activation"] = None
    assert invoke() is None
    original.assert_called_once()


def test_prefill_switches(monkeypatch):
    from hcu_vllm_das.environment import gdn_conv1d_prefill_enabled

    monkeypatch.delenv("VLLM_HCU_GDN_CONV1D_PREFILL", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_QWEN4_AITER_OPS", "1")
    assert not gdn_conv1d_prefill_enabled()
    monkeypatch.setenv("VLLM_HCU_GDN_CONV1D_PREFILL", "1")
    assert gdn_conv1d_prefill_enabled()
    for name in ("VLLM_HCU_USE_CUSTOM_OPS", "VLLM_HCU_QWEN4_AITER_OPS"):
        monkeypatch.setenv(name, "0")
        assert not gdn_conv1d_prefill_enabled()
        monkeypatch.setenv(name, "1")
