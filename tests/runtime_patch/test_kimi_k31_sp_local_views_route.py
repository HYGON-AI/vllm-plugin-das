# SPDX-License-Identifier: Apache-2.0
"""SP view admission, row mapping, alias lifetimes and end-to-end CPU math."""
import os

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from vllm_hcu.patch.worker.op_opt import _kimi_k3_sp_views as views
from tests.runtime_patch.test_kimi_k3_sp_moe import (
    _reference_full_domain, _run_sp_rank,
)


@pytest.fixture
def enabled(monkeypatch):
    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")


def test_default_master_and_compile_gates(monkeypatch):
    x, blocks = torch.ones(8, 16), torch.ones(8, 3, 16)
    monkeypatch.delenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", raising=False)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    assert views.try_local_views(x, blocks, tp_size=4, tp_rank=0) is not None
    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "0")
    assert views.try_local_views(x, blocks, tp_size=4, tp_rank=0) is None
    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "1")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert views.try_local_views(x, blocks, tp_size=4, tp_rank=0) is None
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    assert views.try_local_views(x, blocks, tp_size=4, tp_rank=0) is None


@pytest.mark.parametrize("tp", [1, 2, 4, 8])
@pytest.mark.parametrize("rows", [1, 3, 8, 9, 16, 17, 80])
def test_only_fully_real_windows_are_admitted(enabled, tp, rows):
    x = torch.arange(rows * 16, dtype=torch.float32).view(rows, 16)
    blocks = torch.arange(rows * 3 * 16, dtype=torch.float32).view(rows, 3, 16)
    shard = (rows + tp - 1) // tp
    for rank in range(tp):
        result = views.try_local_views(x, blocks, tp_size=tp, tp_rank=rank)
        start = rank * shard
        if start + shard > rows:
            assert result is None
        else:
            assert torch.equal(result[0], x[start:start + shard])
            assert torch.equal(result[1], blocks[start:start + shard])
            assert torch._C._is_alias_of(result[0], x)
            assert torch._C._is_alias_of(result[1], blocks)


def test_views_see_block_writes_and_preserve_noncontiguous_outer_strides(enabled):
    x = torch.randn(16, 32)[:, :16]
    blocks = torch.randn(16, 6, 16)[:, ::2]
    prefix_view, block_view = views.try_local_views(x, blocks, tp_size=4, tp_rank=2)
    blocks[8:12, 1].copy_(x[8:12])
    assert torch.equal(block_view[:, 1], prefix_view)
    assert block_view.stride() == blocks.stride()
    assert prefix_view.stride() == x.stride()


@pytest.mark.parametrize("bad_case", ["empty", "rows", "width", "dtype", "rank", "tp", "last_stride"])
def test_unsupported_layouts_decline(enabled, bad_case):
    x, blocks, rank, tp = torch.ones(8, 16), torch.ones(8, 3, 16), 0, 4
    if bad_case == "empty":
        x, blocks = x[:0], blocks[:0]
    elif bad_case == "rows":
        blocks = blocks[:7]
    elif bad_case == "width":
        blocks = blocks[:, :, :8]
    elif bad_case == "dtype":
        x = x.half()
    elif bad_case == "rank":
        rank = 4
    elif bad_case == "tp":
        tp = 0
    else:
        x, blocks = x[:, ::2], blocks[:, :, ::2]
    assert views.try_local_views(x, blocks, tp_size=tp, tp_rank=rank) is None


class RecordOps(TorchDispatchMode):
    def __init__(self):
        self.names = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.names.append(str(func))
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("tp,rows", [(1, 1), (2, 3), (4, 1), (4, 8), (4, 9), (8, 80)])
@pytest.mark.parametrize("block_write,prev", [(False, 0), (False, 2), (True, 0), (True, 2)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_complete_sp_forward_keeps_exact_row_and_block_write_semantics(
        enabled, monkeypatch, tp, rows, block_write, prev, dtype):
    torch.manual_seed(121 + rows)
    x = torch.randn(rows, 6, dtype=dtype)
    blocks = torch.randn(rows, 3, 6, dtype=dtype)
    reference = _reference_full_domain(x.clone(), blocks.clone(), block_write=block_write,
                                       prev_blocks=prev)
    for rank in range(tp):
        args = dict(tp_rank=rank, tp_size=tp, block_write=block_write,
                    prev_blocks=prev, observe={})
        monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "0")
        old_blocks = blocks.clone()
        old = _run_sp_rank(x.clone(), old_blocks, reference, **args)
        monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "1")
        new_blocks = blocks.clone()
        new = _run_sp_rank(x.clone(), new_blocks, reference, **args)
        assert torch.equal(new, old) and torch.equal(new, reference)
        assert torch.equal(new_blocks, old_blocks)


def test_complete_window_removes_index_generation_gathers_and_masks(enabled, monkeypatch):
    x, blocks = torch.ones(8, 6), torch.ones(8, 3, 6)
    ref = _reference_full_domain(x.clone(), blocks.clone(), block_write=False, prev_blocks=2)
    args = dict(tp_rank=1, tp_size=4, block_write=False, prev_blocks=2, observe={})
    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "0")
    with RecordOps() as old:
        _run_sp_rank(x.clone(), blocks.clone(), ref, **args)
    monkeypatch.setenv("VLLM_HCU_K3_SP_LOCAL_VIEWS", "1")
    with RecordOps() as new:
        _run_sp_rank(x.clone(), blocks.clone(), ref, **args)
    assert sum('index_select' in n for n in old.names) == 2
    for name in ('arange', 'index_select', 'clamp', 'aten.lt.', 'aten.mul.'):
        assert any(name in n for n in old.names), name
        # The self-attention stub itself multiplies once, independent of masks.
        assert sum(name in n for n in new.names) < sum(name in n for n in old.names)


def test_dynamic_compile_always_uses_the_original_path(enabled):
    def function(x, blocks):
        result = views.try_local_views(x, blocks, tp_size=4, tp_rank=0)
        return x + 7 if result is None else result[0]

    compiled = torch.compile(function, backend="eager", fullgraph=True, dynamic=True)
    for rows in (8, 9, 16):
        x, blocks = torch.randn(rows, 6), torch.randn(rows, 3, 6)
        assert torch.equal(compiled(x, blocks), x + 7)


@pytest.mark.parametrize("width,num_blocks", [(64, 3), (7168, 16)])
def test_actual_attn_res_accepts_view_strides_in_cpu_interpreter(enabled, width, num_blocks):
    if os.environ.get("TRITON_INTERPRET") != "1":
        pytest.skip("requires the CPU Triton interpreter")
    from boltops.generic.triton.attn_res import attn_res
    torch.manual_seed(31)
    x = torch.randn(8, width, dtype=torch.bfloat16)
    blocks = torch.randn(8, num_blocks * 2, width, dtype=x.dtype)[:, ::2]
    p, b = views.try_local_views(x, blocks, tp_size=4, tp_rank=2)
    gamma, q = torch.ones(width, dtype=x.dtype), torch.randn(width, dtype=x.dtype) * .01
    before = blocks.clone()
    actual = attn_res(p, b, gamma, q, num_blocks, 1e-6)
    expected = attn_res(p.clone(), b.contiguous(), gamma, q, num_blocks, 1e-6)
    assert torch.equal(actual, expected)
    assert torch.equal(blocks, before)
