# SPDX-License-Identifier: Apache-2.0
"""Verify text M-RoPE against the Flash model and Core request storage."""

from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
import torch
from vllm.v1.worker.gpu.mm.rope import RopeState

from hcu_vllm_das.models.hy_v4_flash.model_state import _FlashRopeState
from hcu_vllm_das.models.hy_v4_flash.vl_model import get_mrope_input_positions


def _cpu_state(capacity):
    state = RopeState.__new__(RopeState)
    state.max_model_len = capacity
    state.device = torch.device("cpu")
    state.num_dims = 3
    state.prefill_positions = NS(gpu=torch.full((9, capacity), -1, dtype=torch.int32))
    state.prefill_delta = NS(np=torch.full((3,), 8, dtype=torch.int32).numpy())
    return state


@pytest.mark.parametrize("length", [0, 1, 31, 257, 61440, 256000])
def test_matches_text_protocol_and_preserves_other_slots(length):
    state = _cpu_state(length + 1)
    rope = _FlashRopeState(state)
    ids = [42] * length
    reference, delta = get_mrope_input_positions(None, ids, [])
    rope.init_prefill_positions(1, None, ids, [])
    assert torch.equal(state.read_prefill_positions(1, length), reference)
    assert state.prefill_delta.np.tolist() == [8, delta, 8]
    assert state.prefill_positions.gpu[3:6, length:].eq(-1).all()
    for neighbor in (0, 2):
        assert rope.read_prefill_positions(neighbor, length + 1).eq(-1).all()


def test_mixed_batch_and_slot_reuse():
    state = _cpu_state(16)
    state.init_prefill_positions = Mock()
    rope = _FlashRopeState(state)
    model, features = object(), [object()]
    rope.init_prefill_positions(0, model, [7, 9], features)
    state.init_prefill_positions.assert_called_once_with(0, model, [7, 9], features)
    # Simulate the previous image request's write and a nonzero delta.
    state.update_prefill_positions(0, torch.full((3, 16), 17), 9)
    rope.init_prefill_positions(2, model, [4] * 16, [])
    rope.init_prefill_positions(0, model, [1] * 5, [])
    assert state.prefill_delta.np.tolist() == [0, 8, 0]
    for slot, length in ((0, 5), (2, 16)):
        assert torch.equal(rope.read_prefill_positions(slot, length),
                           torch.arange(length).expand(3, -1))
    assert state.prefill_positions.gpu[:3, 5:].eq(17).all()
    with pytest.raises(ValueError, match="capacity"):
        rope.init_prefill_positions(0, model, [9] * 17, [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a device")
def test_core_device_buffers_and_cached_prefix():
    state = RopeState(3, 2, 64, 262144, torch.device("cuda"))
    rope = _FlashRopeState(state)
    rope.init_prefill_positions(0, None, [5] * 256000, [])
    rope.init_prefill_positions(1, None, [9] * 13, [])
    rope.apply_staged_writes()
    expected = torch.arange(256000).expand(3, -1)
    assert torch.equal(state.read_prefill_positions(0, 256000).cpu(), expected)
    # Decode a short request, then prefill from inside a long cached prompt.
    args = ([1, 0], [0, 2, 6], [256000, 13], [217600, 13])
    rope.prepare_positions(*(torch.tensor(x, device="cuda", dtype=torch.int32) for x in args))
    got = rope.get_positions(6).cpu()
    assert got.tolist() == [[13, 14, 217600, 217601, 217602, 217603]] * 3
