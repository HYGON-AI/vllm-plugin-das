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


@pytest.mark.parametrize(
    "mode,c4,world,arch,slots,matching,symbol,expected",
    [
        ("auto", True, 8, "gfx938", 264, True, True, (True, "auto_08")),
        ("auto", False, 8, "gfx938", 264, True, True, (False, "non_c4")),
        ("auto", True, 4, "gfx938", 264, True, True, (False, "ep8_264_slots_required")),
        ("auto", True, 8, "gfx938", 256, True, True, (False, "ep8_264_slots_required")),
        ("auto", True, 8, "gfx936", 264, True, True, (False, "gfx938_required")),
        ("auto", True, 8, "gfx938", 264, False, True, (False, "08_placement_required")),
        ("auto", True, 8, "gfx938", 264, True, False, (False, "route_symbol_missing")),
        ("0", True, 8, "gfx938", 264, True, True, (False, "explicit_off")),
        ("1", True, 8, "gfx938", 264, False, True, (True, "explicit_on")),
        ("1", True, 8, "gfx938", 264, True, False, ValueError),
    ],
)
def test_c4_ep_schedule(
    monkeypatch, mode, c4, world, arch, slots, matching, symbol, expected
):
    from types import SimpleNamespace

    env = pytest.importorskip("hcu_adapter.infra.hcu_env")
    from hcu_vllm_das.parallel import glm54_c4, glm54_hipc

    monkeypatch.setattr(
        env,
        "resolve",
        lambda *a, **k: (mode, "default" if mode == "auto" else "explicit"),
    )
    monkeypatch.setattr(
        glm54_hipc,
        "digest",
        lambda _: glm54_hipc.C4_08_MAP_HASH if matching else "other",
    )
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda _: world)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName=arch)
    )
    read_library = Mock(
        return_value=SimpleNamespace(
            **({"glm54_select_route": object()} if symbol else {})
        )
    )
    monkeypatch.setattr(glm54_c4, "library", read_library)

    if expected is ValueError:
        with pytest.raises(ValueError, match="route_symbol_missing"):
            glm54_hipc.c4_ep_schedule([[0] * slots], None, None, c4=c4)
    else:
        assert glm54_hipc.c4_ep_schedule([[0] * slots], None, None, c4=c4) == expected
        if not expected[0] and expected[1] != "route_symbol_missing":
            read_library.assert_not_called()


def test_c4_library_path_sources(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from hcu_vllm_das.parallel import glm54_c4 as c4

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("GLM54_C4_LIB", raising=False)
    monkeypatch.setattr(c4, "_configured_library", None)
    monkeypatch.setattr(
        torch.cuda, "get_device_properties", lambda _: SimpleNamespace(gcnArchName="gfx938")
    )
    load = Mock()
    monkeypatch.setattr(c4.ct, "CDLL", load)
    (tmp_path / "lib").mkdir()
    default = tmp_path / "lib" / "glm54_c4.so"
    legacy = tmp_path / "legacy.so"
    explicit = tmp_path / "explicit.so"
    try:
        with pytest.raises(FileNotFoundError, match="build_kernels.sh"):
            c4.library()
        for path in (default, legacy, explicit):
            path.touch()

        c4.library()
        load.assert_called_once_with(str(default))
        c4.library.cache_clear()

        monkeypatch.setenv("GLM54_C4_LIB", str(legacy))
        c4.library()
        load.assert_called_with(str(legacy))
        c4.library.cache_clear()

        c4.configure_library("explicit.so")
        c4.library()
        load.assert_called_with(str(explicit))
        with pytest.raises(RuntimeError, match="cannot change"):
            c4.configure_library("legacy.so")
    finally:
        c4.library.cache_clear()
