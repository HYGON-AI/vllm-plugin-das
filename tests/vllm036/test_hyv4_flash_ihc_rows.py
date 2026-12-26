# SPDX-License-Identifier: Apache-2.0
"""Portable checks for the Flash iHC stage-one specialization."""
import logging
import subprocess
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
    config = {
        "K_TOTAL": 12288, "HC_MULT": 4, "HC_POW2": 4, "NUM_SPLITS": 12,
        "BLOCK_K": 1024, "PARTIAL_STRIDE": 9, "num_warps": 8, "enable_fp_fusion": False,
    }
    launch(*args, **config)
    tiled.__getitem__.assert_called_once_with((49, 12))
    tiled[(49, 12)].assert_called_once_with(*args, 97, 2, num_warps=8, enable_fp_fusion=False)
    native.__getitem__.assert_not_called()
    config["PARTIAL_STRIDE"] = 10
    launch(*args, **config)
    native[grid].assert_called_once_with(*args, **config)


@pytest.mark.parametrize("failure", [
    PermissionError("cache is read-only"),
    RuntimeError("ninja build failed"),
    subprocess.CalledProcessError(1, ["hipcc"]),
    OSError("shared object could not be loaded"),
])
def test_wave_build_failure_falls_back_once(monkeypatch, tmp_path, caplog, failure):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows, wave30
    from torch.utils import cpp_extension

    props = NS(gcnArchName="gfx936:xnack-", multi_processor_count=80)
    monkeypatch.setattr(wave30, "operator", None)
    monkeypatch.setattr(wave30, "fp8_fusions_enabled", lambda: True)
    monkeypatch.setattr(wave30.shutil, "which", lambda name: name)
    monkeypatch.setattr(torch.version, "hip", "test")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: props)
    folder = MagicMock(return_value=str(tmp_path))
    if isinstance(failure, PermissionError):
        folder.side_effect = failure
    build = MagicMock(side_effect=failure)
    monkeypatch.setattr(cpp_extension, "_get_build_directory", folder)
    monkeypatch.setattr(cpp_extension, "load", build)
    tiled = MagicMock()
    monkeypatch.setattr(ihc_rows, "_pre_rows", tiled)
    wave30.prepare.cache_clear()
    try:
        with caplog.at_level(logging.WARNING, logger=wave30.__name__):
            wave30.prepare()
            wave30.prepare()
        assert wave30.operator is None
        folder.assert_called_once()
        assert build.call_count == int(not isinstance(failure, PermissionError))
        messages = [r.getMessage() for r in caplog.records if r.name == wave30.__name__]
        assert len(messages) == 1 and "Triton" in messages[0] and str(failure) in messages[0]
        # Use a HIP-eligible token count so this exercises build fallback.
        args = NS(shape=(240, 4, 3072)), object(), torch.empty(240, 12, 9)
        ihc_rows._StageOne()[(240, 12)](
            *args, K_TOTAL=12288, HC_MULT=4, HC_POW2=4, NUM_SPLITS=12,
            BLOCK_K=1024, PARTIAL_STRIDE=9, num_warps=8, enable_fp_fusion=False,
        )
        tiled[(120, 12)].assert_called_once_with(
            *args, 240, 2, num_warps=8, enable_fp_fusion=False,
        )
    finally:
        wave30.prepare.cache_clear()


def test_hip_writes_core_partial_buffer(monkeypatch):
    from hcu_vllm_das.models.hy_v4_flash import ihc_rows, wave30

    partial = torch.empty(240, 12, 9)
    seen = []

    def write(x, w, dst):
        seen.append(dst is partial)
        dst.fill_(9)

    monkeypatch.setattr(wave30, "operator", write)
    monkeypatch.setattr(wave30, "supported", lambda x, w: True)
    ihc_rows._StageOne()[(240, 12)](
        NS(shape=(240, 4, 3072)), object(), partial,
        K_TOTAL=12288, HC_MULT=4, HC_POW2=4, NUM_SPLITS=12,
        BLOCK_K=1024, PARTIAL_STRIDE=9, num_warps=8, enable_fp_fusion=False,
    )
    assert seen == [True] and (partial == 9).all()
