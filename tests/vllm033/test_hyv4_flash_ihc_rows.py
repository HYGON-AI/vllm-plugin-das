# SPDX-License-Identifier: Apache-2.0
"""Portable checks for the Flash iHC stage-one specialization."""
from types import SimpleNamespace as NS
from unittest.mock import MagicMock

import pytest
import torch


@pytest.mark.parametrize("tokens,rows", [
    (6, 0), (95, 0), (96, 2), (97, 2), (767, 2), (768, 4),
    (4095, 4), (4096, 8), (4097, 8), (8192, 8), (8193, 0),
])
def test_rows(tokens, rows):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows

    assert ihc_rows._rows(tokens) == rows


def test_private_binding_and_rollback(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows as op

    x = NS(is_cuda=True, device="cuda", dtype=torch.bfloat16, shape=(96, 4, 3072))
    props = NS(gcnArchName="gfx936:xnack-", multi_processor_count=80)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    original = op.core.triton_ihc_pre
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert op.select_pre(x) is original
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    selected = op.select_pre(x)
    assert selected is not original and selected.__code__ is original.__code__
    assert selected.__globals__["_ihc_pre_stage2"] is op.core._ihc_pre_stage2
    assert original.__globals__["_ihc_pre_stage1"] is op.core._ihc_pre_stage1
    for key, value in (("shape", (96, 4, 6144)), ("dtype", torch.float16),
                       ("shape", (24, 4, 3072)), ("is_cuda", False)):
        assert op.select_pre(NS(**{**vars(x), key: value})) is original
    props.multi_processor_count = 72
    assert op.select_pre(x) is original
    props.multi_processor_count = 80
    props.gcnArchName = "gfx938"
    assert op.select_pre(x) is original


def test_launch_uses_tail_and_preserves_unknown_layout(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows as op

    native, tiled = MagicMock(), MagicMock()
    monkeypatch.setattr(op, "_pre_rows", tiled)
    monkeypatch.setattr(op.core, "_ihc_pre_stage1", native)
    grid = (97, 12)
    launch = op._StageOne()[grid]
    args = NS(shape=(97, 4, 3072)), object(), torch.empty(97, 12, 9)
    config = dict(K_TOTAL=12288, HC_MULT=4, HC_POW2=4, NUM_SPLITS=12,
                  BLOCK_K=1024, PARTIAL_STRIDE=9, num_warps=8, enable_fp_fusion=False)
    launch(*args, **config)
    tiled.__getitem__.assert_called_once_with((49, 12))
    tiled[(49, 12)].assert_called_once_with(*args, 97, 2, num_warps=8, enable_fp_fusion=False)
    native.__getitem__.assert_not_called()
    config["PARTIAL_STRIDE"] = 10
    launch(*args, **config)
    native[grid].assert_called_once_with(*args, **config)
