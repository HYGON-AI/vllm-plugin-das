# SPDX-License-Identifier: Apache-2.0
"""Check logical ordering and PCP rank-dependent offsets on CPU."""
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
from hcu_vllm_das.parallel import glm54_c4 as c4


@pytest.mark.parametrize("rank", range(8))
def test_order_launch_offsets(monkeypatch, rank):
    def emulate(name, tensors, count, offset):
        assert name == "glm54_order2048" and count == 2
        values, = tensors
        values.copy_(values.sort(dim=1).values)
        values[values >= c4.PREFIX] += offset
    monkeypatch.setattr(c4, "launch", emulate)
    # Include equal entries to check multiplicity, and both sides of the boundary.
    row = torch.tensor([147455, 131071, 0, 131072, 0, 131071, 1024, 123],
                       dtype=torch.int32).repeat(256)
    ids = torch.stack([row, row.flip(0)])
    for request in range(3):
        offset = request * (16 - rank) * c4.PART
        out = c4._ordered_indices(ids.clone(), offset)
        expected = sorted(i if i < 131072 else i + offset for i in row.tolist())
        assert out.tolist() == [expected, expected]
        assert out.dtype == torch.int32 and out.is_contiguous()


def test_native_order_in_place(monkeypatch):
    launch = Mock()
    monkeypatch.setattr(c4, "library", lambda: Mock(spec=["glm54_order2048"]))
    monkeypatch.setattr(c4, "launch", launch)
    ids = torch.zeros((2, 2048), dtype=torch.int32)
    assert c4._ordered_indices(ids, 9216) is ids
    launch.assert_called_once_with("glm54_order2048", (ids,), 2, 9216)
