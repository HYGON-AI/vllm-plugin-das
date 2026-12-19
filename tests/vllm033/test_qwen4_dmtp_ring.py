# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from hcu_vllm_das.qwen4_dmtp import (
    _allow_private_ring,
    _draft_windows,
    _mask_ring_overwrites,
    _ring_blocks_per_req,
    _ring_page_table,
)


@pytest.mark.parametrize("limit,expected", [(None, None), ("0", None), ("2048", 2048)])
def test_full_layer_window(monkeypatch, limit, expected):
    key = "VLLM_HCU_DMTP_FULL_LAYER_RING_WIN"
    if limit is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, limit)
    assert _draft_windows([2048, None, 4096]) == [2048, expected, 4096]


@pytest.mark.parametrize("override", [None, "0", "1"])
def test_prefix_reuse_requires_core_owned_draft_pages(monkeypatch, override):
    key = "VLLM_HCU_DMTP_SELF_MANAGED_KV"
    if override is None:
        monkeypatch.delenv(key, raising=False)
    else:
        monkeypatch.setenv(key, override)
    assert not _allow_private_ring(SimpleNamespace(enable_prefix_caching=True))
    assert not _allow_private_ring(SimpleNamespace(enable_prefix_caching=None))
    assert not _allow_private_ring(SimpleNamespace())
    assert _allow_private_ring(SimpleNamespace(enable_prefix_caching=False)) == (
        override != "0"
    )


@pytest.mark.parametrize("windows", [(4096, None), (None, 4096), (2048, None)])
def test_shared_ring_covers_last_request(windows):
    stride = _ring_blocks_per_req(windows, 256)
    assert stride == (18 if 4096 in windows else 10)
    table = _ring_page_table(2, 1026, stride, "cpu")
    for req in range(2):
        base = 1 + req * stride
        assert table[req, :stride].tolist() == list(range(base, base + stride))
        assert torch.equal(table[req, :-stride], table[req, stride:])
    assert table.max() < 1 + 2 * stride


@pytest.mark.parametrize("rows", [2559, 2560, 2561, 3000, 8192])
@pytest.mark.parametrize("reject", [0, 3])
def test_context_eager_and_tail_first_replay(rows, reject):
    counts = np.array([rows, 3000], dtype=np.int32)
    rejected = torch.tensor([reject, 1], dtype=torch.int32)
    table = _ring_page_table(2, 100, 10, "cpu")
    expected = {}
    slots = []
    for req, count in enumerate(counts):
        for i in range(count):
            pos = i + req * 137
            slot = int(table[req, pos // 256]) * 256 + pos % 256
            if i < count - int(rejected[req]):
                expected[slot] = len(slots)
                slots.append(slot)
            else:
                slots.append(-1)
    mapping = torch.tensor(slots)
    offsets = torch.tensor([0, rows, rows + 3000], dtype=torch.int32)
    _mask_ring_overwrites(mapping, offsets, rejected, 2560, -1)
    writes = [(slot, i) for i, slot in enumerate(mapping.tolist()) if slot >= 0]
    assert len(writes) == len(expected)
    assert dict(writes) == expected
    for split in (4, 8):
        replay = dict((s, i) for s, i in writes if i >= split)
        replay.update((s, i) for s, i in writes if i < split)
        assert replay == expected


def test_compacted_first_request_does_not_shift_next_ring():
    # The first request was scheduled for four rows but uses only two.
    slots = torch.tensor([4, 5, 8, 9, 10, 11, 8, -1])
    _mask_ring_overwrites(slots, torch.tensor([0, 2, 8]), torch.tensor([0, 1]), 4, -1)
    assert slots.tolist() == [4, 5, -1, 9, 10, 11, 8, -1]
