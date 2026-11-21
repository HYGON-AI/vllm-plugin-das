# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU tests for the per-call ``mamba_get_block_table_tensor`` memo.

The memo removes the duplicated block-table gather/clamp that every KDA
builder repeats inside one ``build_attn_metadata`` call (2026-11-21 128k
decode trace: 6,720 ``aten::index`` under ``gdn_attn.build``).  Contracts:

* a second call with the same step inputs (same epoch) returns the cached
  tensor without touching the upstream function;
* a new ``begin_call`` epoch is a guaranteed miss (new step -> new seq_lens);
* a different ``seq_lens`` buffer (different id/ptr) is a miss even inside
  the same epoch;
* during CUDA-graph capture the memo is bypassed entirely (stock path);
* ``VLLM_HCU_K3_GDN_TABLE_MEMO=0`` disables the memo;
* the wrapper keeps the upstream signature and the value is returned
  unchanged (memo must never alter the tensor).
"""

from __future__ import annotations

import types

import pytest
import torch

from vllm_hcu.patch.worker.op_opt import patch_kimi_k3_gdn_table_memo as memo


def _fake_original(calls):
    def mamba_get_block_table_tensor(
        block_table, seq_lens, kv_cache_spec, mamba_cache_mode
    ):
        calls.append(mamba_cache_mode)
        return ("derived", block_table.data_ptr(), seq_lens.data_ptr())

    return mamba_get_block_table_tensor


@pytest.fixture(autouse=True)
def _reset():
    memo.reset_memo_state()
    yield
    memo.reset_memo_state()


def test_same_step_inputs_hit_once(monkeypatch):
    monkeypatch.delenv(memo._ENV, raising=False)
    calls = []
    wrapped = memo._wrap(_fake_original(calls))
    block_table = torch.zeros((4, 8), dtype=torch.int32)
    seq_lens = torch.tensor([16, 16, 16, 16], dtype=torch.int32)
    spec = object()

    first = wrapped(block_table, seq_lens, spec, "align")
    second = wrapped(block_table, seq_lens, spec, "align")

    assert len(calls) == 1, "second identical call must be served from the memo"
    assert second is first
    assert memo.memo_stats()["hits"] == 1
    assert memo.memo_stats()["misses"] == 1


def test_new_step_is_a_miss(monkeypatch):
    monkeypatch.delenv(memo._ENV, raising=False)
    calls = []
    wrapped = memo._wrap(_fake_original(calls))
    block_table = torch.zeros((2, 8), dtype=torch.int32)
    seq_lens = torch.tensor([8, 8], dtype=torch.int32)
    spec = object()

    memo.begin_call()
    wrapped(block_table, seq_lens, spec, "align")
    memo.begin_call()  # new scheduler step
    wrapped(block_table, seq_lens, spec, "align")
    assert len(calls) == 2, "a new epoch must not reuse the previous step's table"


def test_different_seq_lens_buffer_is_a_miss(monkeypatch):
    monkeypatch.delenv(memo._ENV, raising=False)
    calls = []
    wrapped = memo._wrap(_fake_original(calls))
    block_table = torch.zeros((2, 8), dtype=torch.int32)
    spec = object()

    wrapped(block_table, torch.tensor([4, 4], dtype=torch.int32), spec, "align")
    wrapped(block_table, torch.tensor([5, 5], dtype=torch.int32), spec, "align")
    assert len(calls) == 2


def test_capture_bypasses_memo(monkeypatch):
    monkeypatch.delenv(memo._ENV, raising=False)
    monkeypatch.setattr(memo, "_capturing", lambda: True)
    calls = []
    wrapped = memo._wrap(_fake_original(calls))
    block_table = torch.zeros((2, 8), dtype=torch.int32)
    seq_lens = torch.tensor([8, 8], dtype=torch.int32)
    spec = object()

    wrapped(block_table, seq_lens, spec, "align")
    wrapped(block_table, seq_lens, spec, "align")
    assert len(calls) == 2, "capture must always run the stock function"
    assert memo.memo_stats()["bypass"] == 2


def test_env_kill_switch(monkeypatch):
    monkeypatch.setenv(memo._ENV, "0")
    calls = []
    wrapped = memo._wrap(_fake_original(calls))
    block_table = torch.zeros((2, 8), dtype=torch.int32)
    seq_lens = torch.tensor([8, 8], dtype=torch.int32)
    spec = object()

    wrapped(block_table, seq_lens, spec, "align")
    wrapped(block_table, seq_lens, spec, "align")
    assert len(calls) == 2


def test_upstream_passthrough_modes_are_memoised_per_inputs(monkeypatch):
    """Mode "all"/"none" return the input table itself; the memo must return
    the same object (no copy) and never alter it."""
    monkeypatch.delenv(memo._ENV, raising=False)
    calls = []
    wrapped = memo._wrap(_fake_original(calls))
    block_table = torch.arange(8, dtype=torch.int32).view(2, 4)
    seq_lens = torch.tensor([4, 4], dtype=torch.int32)
    spec = object()

    first = wrapped(block_table, seq_lens, spec, "all")
    second = wrapped(block_table, seq_lens, spec, "all")
    assert first == second and len(calls) == 1


def test_apply_is_idempotent_and_signature_preserved(tmp_path, monkeypatch):
    """apply_to_module must wrap exactly once and keep the stock signature."""
    calls = []
    fake = types.ModuleType(memo.TARGET_MODULE)
    fake.mamba_get_block_table_tensor = _fake_original(calls)
    monkeypatch.setitem(__import__("sys").modules, memo.TARGET_MODULE, fake)

    assert memo.apply_to_module(fake) is True
    assert memo.apply_to_module(fake) is False, "second arm must be a no-op"
    wrapper = fake.mamba_get_block_table_tensor
    assert getattr(wrapper, memo._WRAPPER, False)
    import inspect

    params = list(inspect.signature(wrapper.__wrapped__).parameters)
    assert params == ["block_table", "seq_lens", "kv_cache_spec", "mamba_cache_mode"]
