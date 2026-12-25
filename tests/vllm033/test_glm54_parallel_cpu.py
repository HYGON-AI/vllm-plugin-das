# SPDX-License-Identifier: Apache-2.0
"""Collective and layout contracts. No HCU or vLLM instance required."""
from unittest.mock import Mock

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("triton")
from hcu_vllm_das.parallel import glm54_parallel as ops


def test_ipc_dense_reassembly(monkeypatch):
    def gather(t, group):
        return torch.cat([t + i for i in range(8)])

    monkeypatch.setattr(ops, "gather", gather)
    shard = torch.zeros(2, 3, dtype=torch.int8)
    scale = torch.ones(2, 1)
    layer = {name: (shard, scale) for name in ("qa", "ka", "qb", "kb", "out", "gate", "up", "down")}
    layer["packed"] = object()
    result, = ops.replicas([layer], None)
    assert result["packed"] is layer["packed"]
    assert result["qb"][0][:, 0].tolist() == [i for i in range(8) for _ in range(2)]
    assert result["qb"][1].flatten().tolist() == [i + 1 for i in range(8) for _ in range(2)]
    assert result["out"][0][0].tolist() == [i for i in range(8) for _ in range(3)]
    assert result["out"][1] is scale
    assert result["gate_up"][0].shape == (32, 3)
    assert result["qkv"][0].shape == (4, 3)
    assert "gate_up" not in layer and layer["qa"][0] is shard


@pytest.mark.parametrize("rows", [1, 7, 8, 9, 127, 949, 1024])
def test_rank_order_and_padding(rows):
    x = torch.arange(rows)
    phases = [ops.Phase(None, rows <= 8, rows, rank) for rank in range(8)]
    out = torch.cat([p.shard(x) for p in phases])
    assert torch.equal(out[:rows], x)
    assert (out[rows:] == rows - 1).all()
    with pytest.raises(ValueError):
        ops.Phase(None, True, 9, 0)


def test_ep_trims_then_pads_and_shared_branch_is_local(monkeypatch):
    all_rows = torch.arange(16, dtype=torch.float32).view(8, 2)
    monkeypatch.setattr(ops, "gather", lambda h, group: all_rows)
    monkeypatch.setattr(ops, "project", lambda x, pair, **kwargs: x + 1)
    work = Mock()

    def experts(x, ids, weights, packed, rank):
        assert x.shape == (5, 2)
        torch.testing.assert_close(weights.sum(1), torch.full((5,), 2.5))
        return x * 2

    def scatter(out, padded, group, async_op):
        assert not padded[5:].any()
        assert async_op
        out.copy_(padded[2:3])
        return work

    monkeypatch.setattr(ops, "experts", experts)
    monkeypatch.setattr(ops.dist, "reduce_scatter_single", scatter, raising=False)
    layer = dict(router=torch.ones(256, 2), bias=torch.zeros(256), packed=(), gate_up=None, down=None)
    out = ops.mlp(all_rows[2:3], layer, None, 2, 5)
    work.wait.assert_called_once()
    assert torch.equal(out, all_rows[2:3] * 3 + 2)
