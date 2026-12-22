# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for displayed names versus real import identifiers."""

import json
import runpy
import traceback
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

import pytest

from vllm_hcu.patch._diagnostics import display_path, import_target
from vllm_hcu.patch.import_coordinator import ExactImportCoordinator
from vllm_hcu.patch.runtime_state import PatchRegistry
from vllm_hcu.patch.worker.core_fix._common import (
    PatchCompatibilityError,
    load_exact_module,
)
from vllm_hcu.patch.worker.core_fix.patch_deepseek_v4_load_weights import (
    PATCH_ID,
    TARGET_MODULE,
)


def test_import_identity_and_failure_display():
    name = TARGET_MODULE
    module = ModuleType(name)
    with patch("importlib.import_module", return_value=module) as load:
        assert load_exact_module(name, None) is module
        load.assert_called_once_with(name)
    missing = ModuleNotFoundError(f"No module named {name!r}", name=name)
    with (
        patch("importlib.import_module", side_effect=missing),
        pytest.raises(PatchCompatibilityError) as caught,
    ):
        load_exact_module(name, None)
    error = caught.value
    rendered = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    assert name not in rendered
    assert "deepseek_v4.<backend>.model" in rendered
    assert error.__cause__.name == name


def test_display_path_preserves_unrelated_names():
    assert display_path("vllm.models.example.model") == "vllm.models.example.model"
    assert "<backend>" in display_path(PATCH_ID)
    assert "<backend>" in display_path(TARGET_MODULE.replace(".", "/"))


def test_worker_helpers_load_without_parent_package():
    root = Path(__file__).resolve().parents[2]
    path = root / "vllm_hcu/patch/worker/core_fix/_common.py"
    helpers = runpy.run_path(str(path), run_name="_standalone._common")
    assert callable(helpers["load_exact_module"])


@pytest.mark.parametrize("case", ["conflict", "missing", "unregistered"])
def test_registry_traceback_hides_backend(case):
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    patch_id = PATCH_ID
    second = TARGET_MODULE + ".second"
    if case == "conflict":
        registry.declare(patch_id, TARGET_MODULE)
    with pytest.raises(ValueError if case == "conflict" else KeyError) as caught:
        if case == "conflict":
            registry.declare(patch_id, second)
        elif case == "missing":
            registry.begin(patch_id)
        else:
            coordinator.set_feature_enabled(patch_id, True)
    error = caught.value
    rendered = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    assert patch_id not in rendered
    assert TARGET_MODULE not in rendered
    assert "<backend>" in rendered


@pytest.mark.parametrize("loader", [import_target, lambda name: load_exact_module(name, None)])
def test_nested_exception_display(loader):
    failure = RuntimeError("initialization failed")
    failure.__cause__ = OSError(TARGET_MODULE)
    with (
        patch("importlib.import_module", side_effect=failure),
        pytest.raises(RuntimeError) as caught,
    ):
        loader(TARGET_MODULE)
    error = caught.value
    rendered = "".join(traceback.format_exception(type(error), error, error.__traceback__))
    assert TARGET_MODULE not in rendered
    assert "initialization failed" in rendered


def test_report_preserves_distinct_records_and_internal_keys():
    registry = PatchRegistry()
    registry.declare(PATCH_ID, TARGET_MODULE)
    registry.mark_skipped(PATCH_ID, f"unavailable {TARGET_MODULE}")
    registry.declare(display_path(PATCH_ID), "other.module")
    report = registry.report()
    assert len(report["patches"]) == 2
    assert PATCH_ID not in json.dumps(report)
    assert TARGET_MODULE not in json.dumps(report)
    assert registry.get(PATCH_ID).targets == (TARGET_MODULE,)
