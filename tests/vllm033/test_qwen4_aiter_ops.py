# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import pytest
import torch
from hcu_vllm_das import qwen4_aiter_ops as ops


@pytest.fixture
def wheel(tmp_path, monkeypatch):
    ops.prebuilt.cache_clear()
    monkeypatch.delenv("VLLM_HCU_MASKED_MOE_SUM_LIB", raising=False)
    monkeypatch.delenv("VLLM_HCU_QWEN4_AITER_OPS", raising=False)
    arch = SimpleNamespace(gcnArchName="gfx936:sramecc+")
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: arch)
    jit = tmp_path / "jit"
    jit.mkdir()
    lib = jit / "module_masked_moe_sum.so"
    lib.touch()
    export = SimpleNamespace(masked_moe_sum=lambda *args: None)
    modules = {
        "aiter": SimpleNamespace(__file__=str(tmp_path / "__init__.py")),
        "aiter.ops.moe_op": export,
    }
    monkeypatch.setattr(ops, "import_module", modules.__getitem__)
    yield arch, lib, export
    ops.prebuilt.cache_clear()


def test_master_overrides_available_aiter_wheel(wheel, monkeypatch):
    monkeypatch.setenv("VLLM_HCU_QWEN4_AITER_OPS", "1")
    monkeypatch.delenv("VLLM_HCU_USE_CUSTOM_OPS", raising=False)
    assert resolve() is wheel[2].masked_moe_sum
    ops.prebuilt.cache_clear()
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    assert resolve() is None


def resolve():
    return ops.prebuilt(
        torch.device("cuda:0"), "moe_op", "masked_moe_sum", "masked_moe_sum",
        "VLLM_HCU_MASKED_MOE_SUM_LIB",
    )


def test_uses_prebuilt_module_without_external_library(wheel):
    assert resolve() is wheel[2].masked_moe_sum


@pytest.mark.parametrize("missing", ["binary", "api", "architecture", "override", "disabled"])
def test_optional_ops_preserve_legacy_selection(wheel, monkeypatch, missing):
    arch, lib, export = wheel
    if missing == "binary":
        lib.unlink()
    elif missing == "api":
        del export.masked_moe_sum
    elif missing == "architecture":
        arch.gcnArchName = "gfx938"
    elif missing == "override":
        monkeypatch.setenv("VLLM_HCU_MASKED_MOE_SUM_LIB", "/custom/kernel.so")
    else:
        monkeypatch.setenv("VLLM_HCU_QWEN4_AITER_OPS", "0")
    assert resolve() is None
