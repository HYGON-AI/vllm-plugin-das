# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for displayed names versus real import identifiers."""

import traceback
from types import ModuleType
from unittest.mock import patch

import pytest

from vllm_hcu.patch._diagnostics import display_path
from vllm_hcu.patch.worker.core_fix._common import (
    PatchCompatibilityError,
    load_exact_module,
)


def test_import_identity_and_failure_display():
    name = "vllm.models.deepseek_v4.amd.model"
    module = ModuleType(name)
    with patch("importlib.import_module", return_value=module) as load:
        assert load_exact_module(name, None) is module
        load.assert_called_once_with(name)
    missing = ModuleNotFoundError(f"No module named {name!r}", name=name)
    with patch("importlib.import_module", side_effect=missing):
        with pytest.raises(PatchCompatibilityError) as caught:
            load_exact_module(name, None)
    error = caught.value
    rendered = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    assert name not in rendered
    assert "deepseek_v4.<backend>.model" in rendered
    assert error.__cause__.name == name


def test_display_path_preserves_unrelated_names():
    assert display_path("vllm.models.example.model") == "vllm.models.example.model"
    assert display_path("worker.deepseek_v4_amd.load") == "worker.deepseek_v4_<backend>.load"
    assert display_path("models/amd/ple.py") == "models/<backend>/ple.py"
