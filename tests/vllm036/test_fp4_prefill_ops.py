# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch tests. The Tensor double exercises the CUDA branch without launching a kernel."""
import os
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from hcu_vllm_das import environment, fp4_indexer_lightop as reader


class _DeviceTensor(torch.Tensor):
    @property
    def is_cuda(self):
        return True


def inputs():
    q = torch.ones(2, 1, 128, dtype=torch.bfloat16).as_subclass(_DeviceTensor)
    positions = torch.tensor([1, 0])
    rope = torch.zeros(2, 64)
    rope[:, 32:] = 1
    chunk = SimpleNamespace(total_seq_lens=2, token_to_seq=torch.tensor([0, 1]),
                            cu_seq_lens=torch.tensor([0, 1, 2]), block_table=torch.tensor([[3], [1]]))
    return q, positions, rope, chunk


@pytest.mark.parametrize('case', ['disabled', 'missing', 'older', 'declined'])
def test_reference_fallback(monkeypatch, case):
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    q, pos, rope, chunk = inputs()

    def resolve(name):
        assert case != 'disabled'
        if case == 'missing':
            return None
        if case == 'older':
            return SimpleNamespace()
        return SimpleNamespace(rotate_prefill=lambda *args: None, slots_for_prefill=lambda *args: None)

    monkeypatch.setattr(reader, 'optional_adapter_module', resolve)
    for name in ('SLOTS', 'ROPE'):
        if case == 'disabled':
            monkeypatch.setenv('HCU_DSV41_PREFILL_' + name, '0')
        else:
            monkeypatch.delenv('HCU_DSV41_PREFILL_' + name, raising=False)
    expected = q.clone()
    expected[..., 64::2] = -1
    assert torch.equal(reader.rotate_bf16(q, pos, rope, True), expected)
    result = reader._gather_prefill_chunk(q, chunk, 64, lambda flat, slots, page: slots, True)
    assert result.tolist() == [192, 64]


@pytest.mark.parametrize('master', ['0', 'off', None, '1'])
@pytest.mark.parametrize('rope_flag', [None, '0', '1'])
@pytest.mark.parametrize('slots_flag', [None, '0', '1'])
@pytest.mark.parametrize('producer', [True, False])
def test_independent_prefill_switches(monkeypatch, master, rope_flag, slots_flag, producer):
    q, pos, rope, chunk = inputs()
    rotated = q.clone()
    rotated[..., 64::2] = -1
    slots = torch.tensor([192, 64])
    ops = SimpleNamespace(rotate_prefill=Mock(return_value=rotated), slots_for_prefill=Mock(return_value=slots))

    def resolve(name):
        assert name == 'hcu_adapter.kernels.dsv41_prefill_ops_triton'
        return ops

    lookup = Mock(side_effect=resolve)
    monkeypatch.setattr(reader, 'optional_adapter_module', lookup)
    if master is None:
        monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)
    else:
        monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', master)
    for name, value in [('ROPE', rope_flag), ('SLOTS', slots_flag)]:
        if value is None:
            monkeypatch.delenv('HCU_DSV41_PREFILL_' + name, raising=False)
        else:
            monkeypatch.setenv('HCU_DSV41_PREFILL_' + name, value)
    use_rope = producer if rope_flag is None else rope_flag == '1'
    use_slots = producer if slots_flag is None else slots_flag == '1'
    actual_q = reader.Fp4Query(None, None, lazy_bf16=(q, pos, rope, producer)).bf16
    actual_slots = reader._gather_prefill_chunk(q, chunk, 64, lambda f, s, p: s, producer)
    assert torch.equal(actual_q, rotated) and torch.equal(actual_slots, slots)
    allowed = master in (None, '1')
    assert lookup.call_count == (use_rope + use_slots if allowed else 0)
    assert ops.rotate_prefill.call_count == int(allowed and use_rope)
    assert ops.slots_for_prefill.call_count == int(allowed and use_slots)
    assert (actual_q is rotated) == (allowed and use_rope)
    assert (actual_slots is slots) == (allowed and use_slots)


@pytest.mark.parametrize('master', [None, '0', 'off', '1'])
@pytest.mark.parametrize('flag', [None, '0', '1'])
@pytest.mark.parametrize('device', ['cpu', 'cuda'])
@pytest.mark.parametrize('producer', [True, False])
def test_top512_worker_default(monkeypatch, master, flag, device, producer):
    monkeypatch.setattr(environment, '_top512_auto', None)
    key = 'HCU_DSV41_PREFILL_TOP512'
    with patch.dict(os.environ):
        for name, value in [('VLLM_HCU_USE_CUSTOM_OPS', master), (key, flag)]:
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
        environment.configure_prefill_top512(torch.device(device), producer)
        expected = flag
        if producer and device == 'cuda' and master in (None, '1') and flag is None:
            expected = '1'
        assert os.getenv(key) == expected


@pytest.mark.parametrize('first', [True, False])
@pytest.mark.parametrize('flag', [None, '1', '0'])
def test_mixed_worker_does_not_leak_top512(monkeypatch, first, flag):
    key = 'HCU_DSV41_PREFILL_TOP512'
    monkeypatch.setattr(environment, '_top512_auto', None)
    monkeypatch.setenv('VLLM_HCU_USE_CUSTOM_OPS', '1')
    with patch.dict(os.environ):
        if flag is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = flag
        for producer in (first, not first, True):
            environment.configure_prefill_top512(torch.device('cuda'), producer)
        assert os.getenv(key) == flag


def test_provider_failure_is_visible(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)

    def broken(*args):
        raise RuntimeError('provider failed')

    q, pos, rope, _ = inputs()
    monkeypatch.delenv('HCU_DSV41_PREFILL_ROPE', raising=False)
    monkeypatch.setattr(reader, 'optional_adapter_module', lambda name: SimpleNamespace(rotate_prefill=broken))
    with pytest.raises(RuntimeError, match='provider failed'):
        reader.rotate_bf16(q, pos, rope, True)
