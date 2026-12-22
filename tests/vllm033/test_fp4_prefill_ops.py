# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch tests. The Tensor double exercises the CUDA branch without launching a kernel."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from hcu_vllm_das import fp4_indexer_lightop as reader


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
        monkeypatch.setenv('HCU_DSV41_PREFILL_' + name, '0' if case == 'disabled' else '1')
    expected = q.clone()
    expected[..., 64::2] = -1
    assert torch.equal(reader.rotate_bf16(q, pos, rope), expected)
    result = reader._gather_prefill_chunk(q, chunk, 64, lambda flat, slots, page: slots)
    assert result.tolist() == [192, 64]


@pytest.mark.parametrize('master', ['0', 'off', None, '1'])
@pytest.mark.parametrize('use_rope', [False, True])
@pytest.mark.parametrize('use_slots', [False, True])
def test_independent_prefill_switches(monkeypatch, master, use_rope, use_slots):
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
    monkeypatch.setenv('HCU_DSV41_PREFILL_ROPE', '1' if use_rope else '0')
    monkeypatch.setenv('HCU_DSV41_PREFILL_SLOTS', '1' if use_slots else '0')
    actual_q = reader.rotate_bf16(q, pos, rope)
    actual_slots = reader._gather_prefill_chunk(q, chunk, 64, lambda f, s, p: s)
    assert torch.equal(actual_q, rotated) and torch.equal(actual_slots, slots)
    allowed = master in (None, '1')
    assert lookup.call_count == (use_rope + use_slots if allowed else 0)
    assert ops.rotate_prefill.call_count == int(allowed and use_rope)
    assert ops.slots_for_prefill.call_count == int(allowed and use_slots)
    assert (actual_q is rotated) == (allowed and use_rope)
    assert (actual_slots is slots) == (allowed and use_slots)


def test_provider_failure_is_visible(monkeypatch):
    monkeypatch.delenv('VLLM_HCU_USE_CUSTOM_OPS', raising=False)

    def broken(*args):
        raise RuntimeError('provider failed')

    q, pos, rope, _ = inputs()
    monkeypatch.setenv('HCU_DSV41_PREFILL_ROPE', '1')
    monkeypatch.setattr(reader, 'optional_adapter_module', lambda name: SimpleNamespace(rotate_prefill=broken))
    with pytest.raises(RuntimeError, match='provider failed'):
        reader.rotate_bf16(q, pos, rope)
