# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: Apache-2.0
"""CPU dispatch tests. The Tensor double exercises the CUDA branch without launching a kernel."""
from types import SimpleNamespace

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


def test_independent_prefill_switches(monkeypatch):
    q, pos, rope, chunk = inputs()
    rotated = q.clone()
    slots = torch.tensor([192, 64])
    ops = SimpleNamespace(rotate_prefill=lambda *args: rotated, slots_for_prefill=lambda *args: slots)

    def resolve(name):
        assert name == 'hcu_adapter.kernels.dsv41_prefill_ops_triton'
        return ops

    monkeypatch.setattr(reader, 'optional_adapter_module', resolve)
    monkeypatch.setenv('HCU_DSV41_PREFILL_ROPE', '1')
    monkeypatch.setenv('HCU_DSV41_PREFILL_SLOTS', '0')
    assert reader.rotate_bf16(q, pos, rope) is rotated
    assert reader._gather_prefill_chunk(q, chunk, 64, lambda f, s, p: s) is not slots
    monkeypatch.setenv('HCU_DSV41_PREFILL_ROPE', '0')
    monkeypatch.setenv('HCU_DSV41_PREFILL_SLOTS', '1')
    assert reader.rotate_bf16(q, pos, rope) is not rotated
    assert reader._gather_prefill_chunk(q, chunk, 64, lambda f, s, p: s) is slots


def test_provider_failure_is_visible(monkeypatch):
    def broken(*args):
        raise RuntimeError('provider failed')

    q, pos, rope, _ = inputs()
    monkeypatch.setenv('HCU_DSV41_PREFILL_ROPE', '1')
    monkeypatch.setattr(reader, 'optional_adapter_module', lambda name: SimpleNamespace(rotate_prefill=broken))
    with pytest.raises(RuntimeError, match='provider failed'):
        reader.rotate_bf16(q, pos, rope)
