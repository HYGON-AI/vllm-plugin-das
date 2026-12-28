# SPDX-License-Identifier: Apache-2.0
"""Test the rank-local launch selection without allocating an HCU."""
from types import SimpleNamespace as NS

import pytest
import torch


def backend():
    from hcu_vllm_das.models.hy_v4_flash import flash_ihc_backend

    return flash_ihc_backend


@pytest.mark.parametrize("mode,warps", [("native", None), ("2048x1", 1), ("2048x4", 4)])
def test_launch(monkeypatch, mode, warps):
    mod = backend()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("HCU_HY4_FLASH_IHC_PRE", mode)
    chosen = mod._select_prefill_pre()
    if warps is None:
        assert chosen is mod.triton_ihc_pre
    else:
        assert chosen.__code__ is mod.triton_ihc_pre.__code__
        assert chosen.__globals__["_BLOCK_K"] == 2048
        assert chosen.__globals__["_PRE_STAGE1_WARPS"] == warps
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert mod._select_prefill_pre() is mod.triton_ihc_pre
    assert mod.triton_ihc_pre.__globals__["_BLOCK_K"] == 1024
    assert mod.triton_ihc_pre.__globals__["_PRE_STAGE1_WARPS"] == 8


def test_default_prefill_launch_and_rollbacks(monkeypatch):
    mod = backend()
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    monkeypatch.delenv("HCU_HY4_FLASH_IHC_PRE", raising=False)
    chosen = mod._select_prefill_pre()
    assert chosen is not mod.triton_ihc_pre
    assert chosen.__globals__["_BLOCK_K"] == 2048
    assert chosen.__globals__["_PRE_STAGE1_WARPS"] == 1
    monkeypatch.setenv("HCU_HY4_FLASH_IHC_PRE", "native")
    assert mod._select_prefill_pre() is mod.triton_ihc_pre
    monkeypatch.delenv("HCU_HY4_FLASH_IHC_PRE")
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "off")
    assert mod._select_prefill_pre() is mod.triton_ihc_pre


def test_bad_configuration(monkeypatch):
    mod = backend()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("HCU_HY4_FLASH_IHC_PRE", "not-a-launch")
    with pytest.raises(ValueError, match="2048x1"):
        mod._select_prefill_pre()


@pytest.mark.parametrize("rows", [1, 6, 127, 128, 1024, 1025])
def test_row_bound_and_model_guard(monkeypatch, rows):
    mod = backend()
    fast = object()
    monkeypatch.setattr(mod, "_prefill_pre", fast)
    monkeypatch.setattr(mod, "is_hcu_platform", lambda: True)
    monkeypatch.setattr(mod, "envs", NS(VLLM_BATCH_INVARIANT=False))
    prop = NS(gcnArchName="gfx936:xnack-")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda dev: prop)
    x = NS(shape=(rows, 4, 3072), is_cuda=True, device=0,
           dtype=torch.bfloat16, is_contiguous=lambda: True)
    w = NS(shape=(8, 12288), device=0, dtype=torch.float32, is_contiguous=lambda: True)
    expected = fast if 128 <= rows <= 1024 else mod.triton_ihc_pre
    assert mod._pre_provider(x, w) is expected
    w.device = 1
    assert mod._pre_provider(x, w) is mod.triton_ihc_pre
    w.device = 0
    prop.gcnArchName = "gfx938"
    assert mod._pre_provider(x, w) is mod.triton_ihc_pre
    prop.gcnArchName = "gfx936"
    x.shape = (rows, 4, 6144)
    assert mod._pre_provider(x, w) is mod.triton_ihc_pre
