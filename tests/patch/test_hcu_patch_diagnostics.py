# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""CPU contracts for displayed names versus real import identifiers."""

import builtins
import errno
import importlib
import json
import os
import runpy
import sys
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch
from urllib.error import HTTPError
from zipfile import ZipFile

import pytest

from vllm_hcu.patch._diagnostics import display_path, import_target
from vllm_hcu.patch.import_coordinator import ExactImportCoordinator
from vllm_hcu.patch.runtime_state import PatchRegistry, run_patch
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
    assert display_path(PATCH_ID) == PATCH_ID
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
    patch_id = TARGET_MODULE + ".test"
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
    assert display_path(TARGET_MODULE) in rendered


def test_report_preserves_distinct_records_and_internal_keys():
    registry = PatchRegistry()
    patch_id = TARGET_MODULE + ".test"
    registry.declare(patch_id, TARGET_MODULE)
    registry.mark_skipped(patch_id, f"unavailable {TARGET_MODULE}")
    registry.declare(display_path(patch_id), "other.module")
    report = registry.report()
    assert len(report["patches"]) == 2
    assert patch_id not in json.dumps(report)
    assert TARGET_MODULE not in json.dumps(report)
    assert registry.get(patch_id).targets == (TARGET_MODULE,)


def test_missing_ple_source_first_and_latched_import(tmp_path):
    root = Path(__file__).resolve().parents[2]
    mirror = root / "vllm_hcu/models/qwen4_exp/ple_layer.py"
    upstream = ModuleType("vllm")
    upstream.__file__ = str(tmp_path / "__init__.py")
    torch = ModuleType("torch")
    torch.nn = ModuleType("torch.nn")
    canonical = "_hcu_test_ple_source"

    def load():
        runpy.run_path(str(mirror))

    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    coordinator.register_replacement("test.ple", canonical, load)
    coordinator.install()
    try:
        with patch.dict(sys.modules, {"vllm": upstream, "torch": torch}):
            with pytest.raises(RuntimeError) as direct:
                load()
            assert str(tmp_path) not in str(direct.value)
            assert direct.value.__suppress_context__
            output = "".join(traceback.format_exception(direct.value))
            assert display_path(output) == output
            for code in (errno.EIO, getattr(errno, "ESTALE", 116)):
                error = OSError(code, f"failed reading {TARGET_MODULE}", str(tmp_path))
                with patch.object(Path, "read_bytes", side_effect=error), pytest.raises(RuntimeError) as caught:
                    load()
                output = "".join(traceback.format_exception(caught.value))
                assert f"Errno {code}" in output
                if code in errno.errorcode:
                    assert os.strerror(code) in output
                assert str(tmp_path) not in output
                assert TARGET_MODULE not in output
                assert caught.value.__suppress_context__
            source = tmp_path / "models" / "qwen4_exp" / TARGET_MODULE.split(".")[-2]
            source.mkdir(parents=True)
            upstream_file = source / "ple_layer.py"
            upstream_file.write_bytes(b"changed")
            with pytest.raises(RuntimeError, match="source changed") as mismatch:
                load()
            output = "".join(traceback.format_exception(mismatch.value))
            assert display_path(output) == output
            upstream_file.unlink()
            for _ in range(2):
                with pytest.raises(RuntimeError) as caught:
                    importlib.import_module(canonical)
                error = caught.value
                output = "".join(
                    traceback.format_exception(type(error), error, error.__traceback__)
                )
                assert "FileNotFoundError" in output
                assert "qwen4_exp/<backend>/ple_layer.py" in output
                assert display_path(output) == output
                assert str(tmp_path) not in output
    finally:
        coordinator.uninstall()


def test_report_matches_registered_patch_ids():
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    registry.declare("plugin.general.model_registry", "example")
    try:
        coordinator.register_callback(PATCH_ID, TARGET_MODULE, lambda module: None)
        registered = {item.patch_id for item in coordinator.registrations()}
        assert registered == {PATCH_ID}
        assert set(registry.report()["patches"]) - registered == {"plugin.general.model_registry"}
    finally:
        coordinator.uninstall()


@pytest.mark.parametrize("loader", [import_target, lambda name: load_exact_module(name, None)])
def test_error_kind_and_errno(loader):
    for failure in (ValueError(TARGET_MODULE), PermissionError(13, "denied", TARGET_MODULE)):
        with (
            patch("importlib.import_module", side_effect=failure),
            pytest.raises((ValueError, PermissionError, PatchCompatibilityError)) as caught,
        ):
            loader(TARGET_MODULE)
        error = caught.value
        if isinstance(error, PatchCompatibilityError):
            error = error.__cause__
        assert type(error) is type(failure)
        assert TARGET_MODULE not in str(error)
        if isinstance(error, OSError):
            assert error.errno == 13
            assert str(error).count("[Errno 13]") == 1


@pytest.mark.skipif(not hasattr(builtins, "ExceptionGroup"), reason="requires Python 3.11")
def test_group_children_are_sanitized():
    group = builtins.ExceptionGroup
    failure = group("outer", [group("inner", [ValueError(TARGET_MODULE)])])
    with patch("importlib.import_module", side_effect=failure), pytest.raises(group) as caught:
        import_target(TARGET_MODULE)
    assert isinstance(caught.value.exceptions[0].exceptions[0], ValueError)
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "failure",
    [
        ValueError(Path(TARGET_MODULE.replace(".", "/"))),
        KeyError((TARGET_MODULE, "missing")),
        ValueError({"modules": [TARGET_MODULE]}),
        AttributeError(TARGET_MODULE),
    ],
    ids=["path", "tuple", "mapping", "attribute"],
)
def test_structured_error_display(failure):
    original = str(failure)
    with (
        patch("importlib.import_module", side_effect=failure),
        pytest.raises(type(failure)) as caught,
    ):
        import_target(TARGET_MODULE)
    output = "".join(traceback.format_exception(caught.value))
    assert str(failure) == original
    assert "<backend>" in output
    assert display_path(output) == output


@pytest.mark.skipif(not hasattr(builtins, "ExceptionGroup"), reason="requires Python 3.11")
def test_group_keeps_clean_sibling():
    sibling = AttributeError("missing", name="field")
    group = builtins.ExceptionGroup
    failure = group("outer", [ValueError({"target": TARGET_MODULE}), sibling])
    with patch("importlib.import_module", side_effect=failure), pytest.raises(group) as caught:
        import_target(TARGET_MODULE)
    assert caught.value.exceptions[1] is sibling
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("field", ["filename", "text"])
def test_syntax_error_display(field):
    filename = TARGET_MODULE.replace(".", "/") + ".py" if field == "filename" else "model.py"
    text = f"import {TARGET_MODULE}" if field == "text" else "x = )"
    failure = IndentationError("invalid syntax", (filename, 4, 5, text, 4, 6))
    with (
        patch("importlib.import_module", side_effect=failure),
        pytest.raises(IndentationError) as caught,
    ):
        import_target(TARGET_MODULE)
    error = caught.value
    assert error.filename == display_path(filename)
    assert error.text == display_path(text)
    assert (error.lineno, error.offset, error.end_lineno, error.end_offset) == (4, 5, 4, 6)
    output = "".join(traceback.format_exception(error))
    assert "<backend>" in output
    assert display_path(output) == output
    assert failure.filename == filename and failure.text == text


def test_engram_missing_runtime_symbol(monkeypatch):
    import ctypes.util

    root = Path(__file__).resolve().parents[2]
    host = runpy.run_path(str(root / "adapter_extension/src/hcu_vllm_das/engram_host.py"))

    class IncompleteLibrary:
        def __getattr__(self, name):
            raise AttributeError(f"{TARGET_MODULE}: undefined symbol: {name}")

    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: IncompleteLibrary())
    with pytest.raises(RuntimeError, match="Missing HIP runtime symbol: hipHost") as caught:
        host["_HipRuntime"]()
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize(
    "module_name",
    [
        "patch_deepseek_v4_dspark_target",
        "patch_deepseek_v4_eplb",
        "patch_deepseek_v4_load_weights",
        "patch_deepseek_v4_mtp_eplb",
    ],
)
def test_missing_model_class_traceback(module_name):
    worker = importlib.import_module(f"vllm_hcu.patch.worker.core_fix.{module_name}")
    target = ModuleType(worker.TARGET_MODULE)
    with pytest.raises(PatchCompatibilityError) as caught:
        worker.apply_to_module(target)
    output = "".join(traceback.format_exception(caught.value))
    assert "<backend>" in output
    assert display_path(output) == output


@pytest.mark.parametrize("field", ["function", "source"])
def test_neutral_error_in_backend_frame(monkeypatch, field):
    import linecache

    symbol = TARGET_MODULE.replace(".", "_")
    function = symbol if field == "function" else "load_model"
    detail = symbol if field == "source" else "load"
    filename = "<test-backend-frame>"

    def fail(name):
        raise RuntimeError("model unavailable")

    fail.__code__ = fail.__code__.replace(
        co_filename=filename, co_name=function, co_firstlineno=1
    )
    lines = ["def load(name):\n", f"    raise RuntimeError('model unavailable')  # {detail}\n"]
    monkeypatch.setitem(linecache.cache, filename, (0, None, lines, filename))
    monkeypatch.setattr(importlib, "import_module", fail)
    with pytest.raises(RuntimeError, match="model unavailable") as caught:
        import_target(TARGET_MODULE)
    rendered = "".join(traceback.format_exception(caught.value))
    assert symbol not in rendered
    assert display_path(rendered) == rendered


@pytest.mark.parametrize("lookup", ["amdsmi_", "amdsmiX"])
def test_attribute_suggestions_are_detached(monkeypatch, lookup):
    namespace = SimpleNamespace(amdsmi=1)

    def load(name):
        return getattr(namespace, lookup)

    monkeypatch.setattr(importlib, "import_module", load)
    with pytest.raises(AttributeError) as caught:
        import_target(TARGET_MODULE)
    assert caught.value.obj is None
    output = "".join(traceback.format_exception(caught.value))
    assert display_path(output) == output
    assert "Did you mean" not in output


@pytest.mark.parametrize("mode", ["explicit", "implicit", "suppressed", "cycle"])
def test_patch_failure_keeps_visible_loader_details(mode):
    detail = f"{TARGET_MODULE}: undefined symbol: hipMemCreate"

    def apply():
        try:
            raise OSError(2, detail)
        except OSError as cause:
            failure = ImportError(f"initialization failed for {TARGET_MODULE}")
            if mode == "suppressed":
                raise failure from None
            if mode == "implicit":
                raise failure
            if mode == "cycle":
                cause.__cause__ = failure
            raise failure from cause

    with pytest.raises(ImportError) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply, registry=PatchRegistry())
    output = "".join(traceback.format_exception(caught.value))
    assert display_path(output) == output
    cause = caught.value.__cause__
    if mode == "suppressed":
        assert cause is None
        assert "hipMemCreate" not in output
    else:
        assert isinstance(cause, OSError) and cause.errno == 2
        assert cause.__cause__ is None
        assert traceback.extract_tb(cause.__traceback__)[-1].name == "apply"
        assert "undefined symbol: hipMemCreate" in output


@pytest.mark.skipif(sys.version_info < (3, 11), reason="requires instruction positions")
def test_backend_name_on_continuation_line(monkeypatch):
    def fail():
        raise RuntimeError("kernel unavailable")

    def load(name):
        return getattr(
            namespace,
            "qwen4_exp_amd_ple_ngram_embedding",
        )()

    namespace = SimpleNamespace(qwen4_exp_amd_ple_ngram_embedding=fail)
    monkeypatch.setattr(importlib, "import_module", load)
    with pytest.raises(RuntimeError, match="kernel unavailable") as caught:
        import_target(TARGET_MODULE)
    frames = traceback.extract_tb(caught.value.__traceback__)
    assert not any(frame.name == "load" for frame in frames)
    output = "".join(traceback.format_exception(caught.value))
    assert display_path(output) == output


@pytest.mark.parametrize("detail", ["invalid shape", f"invalid shape in {TARGET_MODULE}"])
def test_backend_exception_type_is_detached(detail):
    failure_type = type("WeightError", (RuntimeError,), {"__module__": TARGET_MODULE})
    failure = failure_type(detail)
    with (
        patch("importlib.import_module", side_effect=failure),
        pytest.raises(RuntimeError) as caught,
    ):
        import_target(TARGET_MODULE)
    assert type(caught.value) is RuntimeError
    output = "".join(traceback.format_exception(caught.value))
    assert "invalid shape" in output
    assert display_path(output) == output
    assert type(failure).__module__ == TARGET_MODULE


def test_nonstandard_os_error_keeps_safe_diagnostic():
    failure = HTTPError("https://example.invalid", 404, TARGET_MODULE, {}, None)
    with patch("importlib.import_module", side_effect=failure), pytest.raises(OSError) as caught:
        import_target(TARGET_MODULE)
    output = "".join(traceback.format_exception(caught.value))
    assert "404" in output and "<backend>" in output
    assert display_path(output) == output
    assert "TypeError" not in output


def test_backend_class_in_nested_cause():
    failure_type = type("LoaderError", (ValueError,), {"__module__": TARGET_MODULE})
    failure = RuntimeError("load failed")
    failure.__cause__ = failure_type("bad tensor")
    with (
        patch("importlib.import_module", side_effect=failure),
        pytest.raises(RuntimeError) as caught,
    ):
        import_target(TARGET_MODULE)
    assert type(caught.value.__cause__) is ValueError
    output = "".join(traceback.format_exception(caught.value))
    assert "bad tensor" in output
    assert display_path(output) == output


@pytest.mark.parametrize("stage", ["find_spec", "create_module", "exec_module"])
def test_loader_failures_are_sanitized_and_latched(monkeypatch, stage):
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    target = "_hcu_test_loader_target"
    calls = []

    class Loader:
        def fail(self):
            calls.append(stage)
            raise ImportError(f"{TARGET_MODULE}: missing dependency")

        def find_spec(self, fullname, path=None, target=None):
            if fullname != "_hcu_test_loader_target":
                return None
            if stage == "find_spec":
                self.fail()
            return importlib.util.spec_from_loader(fullname, self)

        def create_module(self, spec):
            if stage == "create_module":
                self.fail()

        def exec_module(self, module):
            self.fail()

    monkeypatch.setattr(sys, "meta_path", [Loader(), *sys.meta_path])
    coordinator.register_callback(PATCH_ID, target, lambda module: None)
    coordinator.install()
    try:
        for error_type in (ImportError, RuntimeError):
            with pytest.raises(error_type, match="missing dependency") as caught:
                importlib.import_module(target)
            output = "".join(traceback.format_exception(caught.value))
            assert display_path(output) == output
            assert registry.get(PATCH_ID).status.value == "failed"
            assert target not in sys.modules
        assert calls == [stage]
    finally:
        coordinator.uninstall()


@pytest.mark.parametrize("error_type", [NameError, ImportError])
def test_loader_typo_does_not_suggest_backend(tmp_path, monkeypatch, error_type):
    symbol = TARGET_MODULE.split(".")[-2]
    module = ModuleType("_hcu_test_exports")
    setattr(module, symbol, 1)
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.syspath_prepend(str(tmp_path))
    if error_type is NameError:
        source = f"from {module.__name__} import *\n{symbol}X\n"
    else:
        source = f"from {module.__name__} import {symbol}X\n"
    target = "_hcu_test_typo"
    (tmp_path / f"{target}.py").write_text(source, encoding="utf-8")
    with pytest.raises(error_type) as caught:
        import_target(target)
    output = "".join(traceback.format_exception(caught.value))
    assert display_path(output) == output
    if error_type is NameError:
        assert caught.value.name is None
    else:
        assert caught.value.name == module.__name__
        assert getattr(caught.value, "name_from", None) is None


@pytest.mark.parametrize(
    ("detail", "expected"),
    [
        ("libnuma.so.1: cannot open shared object file: No such file or directory", "libnuma.so.1"),
        ("undefined symbol: hipMemAddressReserve", "hipMemAddressReserve"),
        ("libhsakmt.so.1: No such file or directory", "libhsakmt.so.1"),
        ("/private/project CUSTOMER_2026 build/libelf.so.1: not found", "libelf.so.1"),
        ("undefined symbol: hsa_init, version HSA_1.0", "HSA_1.0"),
        ("undefined symbol: hsa_init", "hsa_init"),
        ("symbol not found: new_api_v2", "new_api_v2"),
        ("/private/libnew-api.so.2.4: file too short", "libnew-api.so.2.4"),
        ("version 'NEW_ABI_2.1' not found", "NEW_ABI_2.1"),
        ("libstdc++.so.6: version 'GLIBCXX_3.4.32' not found", "GLIBCXX_3.4.32"),
    ],
)
def test_hip_loader_diagnostic_keeps_public_detail(monkeypatch, detail, expected):
    import ctypes.util

    root = Path(__file__).resolve().parents[2]
    host = runpy.run_path(str(root / "adapter_extension/src/hcu_vllm_das/engram_host.py"))
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    backend = TARGET_MODULE.split(".")[-2].upper()
    failure = OSError(22, f"/private/lib{backend}runtime.so.1: {detail}")
    with patch("ctypes.CDLL", side_effect=failure), pytest.raises(OSError) as caught:
        host["_HipRuntime"]()
    assert caught.value.errno == 22
    assert expected in str(caught.value)
    output = "".join(traceback.format_exception(caught.value))
    assert "/private/" not in output
    assert "CUSTOMER_2026" not in output
    assert display_path(output) == output
    assert backend not in output


@pytest.mark.parametrize("code", [None, 2, 13])
def test_hip_library_search_failure_is_sanitized(code):
    root = Path(__file__).resolve().parents[2]
    host = runpy.run_path(str(root / "adapter_extension/src/hcu_vllm_das/engram_host.py"))
    failure = OSError(code, f"/private/{TARGET_MODULE}/tmp")
    with patch("ctypes.util.find_library", side_effect=failure), pytest.raises(OSError) as caught:
        host["_HipRuntime"]()
    assert caught.value.errno == code
    output = "".join(traceback.format_exception(caught.value))
    assert "library search failed" in output
    assert "/private/" not in output
    assert TARGET_MODULE.split(".")[-2].lower() not in output.lower()


@pytest.mark.skipif(not hasattr(BaseException, "add_note"), reason="requires Python 3.11")
def test_patch_preserves_sanitized_notes_and_causes():
    cause = OSError(2, "load failed")
    cause.add_note(f"{TARGET_MODULE}: missing config.json")
    failure = RuntimeError("initialization failed")
    failure.add_note("check node 3")
    failure.add_note(f"while importing {TARGET_MODULE}")

    def apply():
        raise failure from cause

    with pytest.raises(RuntimeError) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply, registry=PatchRegistry())
    error = caught.value
    assert error.__notes__ == ["check node 3", f"while importing {display_path(TARGET_MODULE)}"]
    assert error.__cause__.__notes__ == [f"{display_path(TARGET_MODULE)}: missing config.json"]
    assert cause.__notes__ == [f"{TARGET_MODULE}: missing config.json"]
    output = "".join(traceback.format_exception(error))
    assert "missing config.json" in output and TARGET_MODULE not in output


@pytest.mark.skipif(not hasattr(BaseException, "add_note"), reason="requires Python 3.11")
def test_device_notes_and_backend_type_on_first_and_latched_failure():
    registry = PatchRegistry()
    vendor = TARGET_MODULE.split(".")[-2]
    device = "HCU".replace("H", "D")
    name = f"{vendor.title()}SmiLibraryException"
    error_type = type(name, (RuntimeError,), {"__module__": vendor + "smi"})
    error = error_type(f"{device}0: initialization failed")
    error.add_note(f"{TARGET_MODULE}: {device} 0: missing config.json ({name})")

    def fail():
        raise error

    for attempt in range(2):
        with pytest.raises(RuntimeError) as caught:
            run_patch(PATCH_ID, TARGET_MODULE, fail, registry=registry)
        output = "".join(traceback.format_exception(caught.value))
        assert "initialization failed" in output
        if attempt == 0:
            assert "missing config.json" in output
        for text in (output, json.dumps(registry.report())):
            assert device.lower() not in text.lower()
            assert vendor not in text.lower()
    assert name in error.__notes__[0]


def test_cold_zip_import_checks_loader_source(tmp_path, monkeypatch):
    target = "_hcu_zip_target"
    symbol = TARGET_MODULE.split(".")[-2] + "smi"
    archive = tmp_path / "modules.zip"
    with ZipFile(archive, "w") as package:
        package.writestr(f"{target}.py", f"from builtins import int as {symbol}\n{symbol}('invalid token')\n")
    monkeypatch.syspath_prepend(str(archive))
    coordinator = ExactImportCoordinator(registry=PatchRegistry())
    coordinator.register_callback(PATCH_ID, target, lambda module: None)
    coordinator.install()
    try:
        for error_type in (ValueError, RuntimeError):
            with pytest.raises(error_type) as caught:
                importlib.import_module(target)
            output = "".join(traceback.format_exception(caught.value))
            assert "invalid token" in output
            assert symbol not in output
            assert target not in sys.modules
    finally:
        coordinator.uninstall()


@pytest.mark.parametrize("kind", [json.JSONDecodeError, OverflowError, ZeroDivisionError])
def test_loader_error_category_survives_hidden_frame(kind):
    def apply():
        if kind is json.JSONDecodeError:
            json.loads("{\n  } trailing")
        elif kind is OverflowError:
            int(float("inf"))
        else:
            1 / 0

    apply.__code__ = apply.__code__.replace(co_filename=f"/models/{TARGET_MODULE}/loader.py")
    with pytest.raises(kind) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply, registry=PatchRegistry())
    if kind is json.JSONDecodeError:
        error = caught.value
        assert (error.doc, error.pos, error.lineno, error.colno) == ("{\n  } trailing", 6, 2, 5)
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


def test_specialized_value_error_preserves_catch_category():
    class ConfigError(ValueError):
        def __init__(self, field, detail):
            super().__init__(f"{field}: {detail}")

    def apply():
        raise ConfigError(TARGET_MODULE, "invalid config")

    with pytest.raises(ValueError, match="invalid config") as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply, registry=PatchRegistry())
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


def test_attribute_error_keeps_safe_call_sites():
    def read_config():
        return SimpleNamespace().embedding_dim

    def apply_model():
        return read_config()

    with pytest.raises(AttributeError) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply_model, registry=PatchRegistry())
    assert caught.value.obj is None
    frames = traceback.extract_tb(caught.value.__traceback__)
    assert [(f.name, f.lineno) for f in frames[-2:]] == [
        ("apply_model", apply_model.__code__.co_firstlineno + 1),
        ("read_config", read_config.__code__.co_firstlineno + 1),
    ]


@pytest.mark.parametrize("kind", [UnicodeDecodeError, UnicodeEncodeError, UnicodeTranslateError])
def test_codec_payload_and_span_survive_hidden_frame(kind):
    label = TARGET_MODULE.split(".")[-2]
    text = label + "-中"
    data = label.encode() + b"-\xff" if kind is UnicodeDecodeError else text
    start = len(data) - 1

    def apply():
        if kind is UnicodeDecodeError:
            data.decode("utf-8")
        elif kind is UnicodeEncodeError:
            data.encode("ascii")
        else:
            raise UnicodeTranslateError(data, start, start + 1, f"invalid {label} input")

    apply.__code__ = apply.__code__.replace(co_filename=f"/models/{label}/loader.py")
    with pytest.raises(kind) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply, registry=PatchRegistry())
    exc = caught.value
    assert type(exc) is kind
    assert (exc.object, exc.start, exc.end) == (data, start, start + 1)
    assert exc.object[exc.start:exc.end] == (b"\xff" if kind is UnicodeDecodeError else "中")
    if kind is UnicodeTranslateError:
        assert exc.reason == "invalid <backend> input"
    else:
        assert exc.encoding == ("utf-8" if kind is UnicodeDecodeError else "ascii")
    output = "".join(traceback.format_exception(exc))
    assert display_path(output) == output


@pytest.mark.parametrize("explicit", [True, False])
def test_nested_error_retains_safe_frames_only(explicit):
    def read_config():
        return SimpleNamespace().embedding_dim

    def loader():
        return read_config()

    loader.__code__ = loader.__code__.replace(co_filename=f"/models/{TARGET_MODULE}/loader.py")

    def apply_model():
        try:
            loader()
        except AttributeError as exc:
            if explicit:
                raise RuntimeError("failed to load config") from exc
            raise RuntimeError("failed to load config")

    with pytest.raises(RuntimeError, match="failed to load config") as caught:
        run_patch(PATCH_ID, TARGET_MODULE, apply_model, registry=PatchRegistry())
    error = caught.value
    assert traceback.extract_tb(error.__traceback__)[-1].name == "apply_model"
    cause = error.__cause__
    assert isinstance(cause, AttributeError) and cause.obj is None
    frames = traceback.extract_tb(cause.__traceback__)
    assert [(f.name, f.lineno) for f in frames] == [
        ("apply_model", apply_model.__code__.co_firstlineno + 2),
        ("read_config", read_config.__code__.co_firstlineno + 1),
    ]
    output = "".join(traceback.format_exception(error))
    assert display_path(output) == output and "Did you mean" not in output


def test_loader_source_failure_preserves_original_error(tmp_path):
    from vllm_hcu.patch._diagnostics import check_failure

    class Loader:
        def get_source(self, name):
            raise RuntimeError(f"cannot inspect {TARGET_MODULE}")

    filename = str(tmp_path / "virtual_module.py")
    namespace = {"__loader__": Loader(), "__name__": "virtual_module"}
    code = compile("raise OverflowError('capacity exceeded')", filename, "exec")
    with pytest.raises(OverflowError, match="capacity exceeded") as caught:
        try:
            exec(code, namespace)
        except Exception as exc:
            check_failure(exc)
            raise
    output = "".join(traceback.format_exception(caught.value))
    assert filename not in output
    assert TARGET_MODULE not in output


@pytest.mark.skipif(not hasattr(builtins, "ExceptionGroup"), reason="requires Python 3.11")
def test_group_filters_source_of_neutral_sibling():
    from vllm_hcu.patch._diagnostics import safe_cause

    def fail():
        raise ArithmeticError("capacity exceeded")

    api = SimpleNamespace(amdsmi_init=fail)
    try:
        api.amdsmi_init()
    except ArithmeticError as exc:
        group = builtins.ExceptionGroup("patch", [ValueError(TARGET_MODULE), exc])
    result = safe_cause(group)
    assert isinstance(result.exceptions[1], ArithmeticError)
    output = "".join(traceback.format_exception(result))
    assert "capacity exceeded" in output
    assert "amdsmi_init" not in output
    assert TARGET_MODULE not in output


@pytest.mark.parametrize("source", ["amd = )", "from amdsmi import )", "amd + libamdhip64 + )"])
def test_syntax_error_columns_follow_displayed_token(source):
    with pytest.raises(SyntaxError) as original:
        compile(source, "model.py", "exec")
    failure = original.value
    with patch("importlib.import_module", side_effect=failure), pytest.raises(SyntaxError) as caught:
        import_target(TARGET_MODULE)
    error = caught.value
    assert error.text == display_path(failure.text)
    assert error.offset == error.text.index(")") + 1
    assert failure.offset == source.index(")") + 1


@pytest.mark.parametrize("last_line, expected_end", [(2, 17), (3, 11)])
def test_syntax_error_exclusive_end(last_line, expected_end):
    from vllm_hcu.patch._diagnostics import safe_cause

    failure = SyntaxError("invalid", ("model.py", 2, 7, "amd + name", last_line, 11))
    error = safe_cause(failure)
    assert error.text == "<backend> + name"
    assert (error.offset, error.end_offset) == (13, expected_end)
    assert (failure.offset, failure.end_offset) == (7, 11)


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("case", ["package", "command"])
def test_patch_keeps_exception_fields_when_filtering_frames(hidden, case):
    from importlib.metadata import PackageNotFoundError
    from subprocess import CalledProcessError

    if case == "package":
        failure = PackageNotFoundError("missing-public-provider-xyz")
    else:
        failure = CalledProcessError(7, ["hipcc", "op.hip"], output=b"out", stderr=b"err")
    path = "/amd/model.py" if hidden else "/public/model.py"
    namespace = {"failure": failure}
    exec(compile("def apply(): raise failure", path, "exec"), namespace)
    registry = PatchRegistry()
    with pytest.raises(type(failure)) as caught:
        run_patch("test.patch", "example", namespace["apply"], registry=registry)
    error = caught.value
    assert type(error) is type(failure)
    assert type(error).__name__ in registry.get("test.patch").failure_reason
    if case == "package":
        assert error.name == "missing-public-provider-xyz"
    else:
        assert (error.returncode, error.cmd) == (7, ["hipcc", "op.hip"])
        assert (error.output, error.stderr) == (b"out", b"err")
    assert (path in "".join(traceback.format_exception(error))) is not hidden


@pytest.mark.skipif(not hasattr(builtins, "BaseExceptionGroup"), reason="requires Python 3.11")
def test_mixed_group_cleans_messages_and_notes():
    from asyncio import CancelledError
    from vllm_hcu.patch._diagnostics import safe_cause

    cancelled = CancelledError("interrupted")
    cancelled.add_note(TARGET_MODULE)
    group = builtins.BaseExceptionGroup("mixed", [cancelled, ValueError(TARGET_MODULE)])
    wrapper = RuntimeError("failed")
    wrapper.__cause__ = group
    for failure in (group, wrapper):
        result = safe_cause(failure)
        nested = result if failure is group else result.__cause__
        assert isinstance(nested.exceptions[0], CancelledError)
        assert isinstance(nested.exceptions[1], ValueError)
        output = "".join(traceback.format_exception(result))
        assert TARGET_MODULE not in output
        assert "interrupted" in output and "<backend>" in output
    assert cancelled.__notes__ == [TARGET_MODULE]


@pytest.mark.parametrize("field", ["message", "notes", "obj"])
def test_diagnostic_failure_does_not_mask_import_error(field):
    class Broken(AttributeError):
        def __str__(self):
            if field == "message":
                raise RuntimeError(TARGET_MODULE)
            return "missing attribute"

        @property
        def obj(self):
            if field == "obj":
                raise RuntimeError(TARGET_MODULE)
            return None

    failure = Broken("missing attribute")
    if field == "notes":
        failure.__notes__ = 42

    def fail():
        raise failure

    registry = PatchRegistry()
    with pytest.raises(AttributeError) as caught:
        run_patch("test.patch", "example", fail, registry=registry)
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))
    assert registry.get("test.patch").failure_reason


def test_structured_failure_with_private_command_or_package():
    from importlib.metadata import PackageNotFoundError
    from subprocess import CalledProcessError

    from vllm_hcu.patch._diagnostics import safe_cause

    package = safe_cause(PackageNotFoundError(TARGET_MODULE))
    assert isinstance(package, PackageNotFoundError)
    assert package.name == display_path(TARGET_MODULE)
    command = safe_cause(CalledProcessError(7, ["hipcc", TARGET_MODULE], stderr=b"failed"))
    assert isinstance(command, CalledProcessError)
    assert command.cmd == ["hipcc", display_path(TARGET_MODULE)]
    assert command.returncode == 7 and command.stderr == b"failed"


@pytest.mark.parametrize("hidden", [False, True])
@pytest.mark.parametrize("case", ["timeout", "frozen"])
def test_patch_preserves_timeout_and_frozen_errors(hidden, case):
    from dataclasses import FrozenInstanceError
    from subprocess import TimeoutExpired

    if case == "timeout":
        failure = TimeoutExpired(["hipcc", TARGET_MODULE], 30, output=b"out", stderr=b"err")
    else:
        failure = FrozenInstanceError("cannot assign to field", name="field", obj=object())
    path = "/amd/model.py" if hidden else "/public/model.py"
    namespace = {"failure": failure}
    exec(compile("def apply(): raise failure", path, "exec"), namespace)
    with pytest.raises(type(failure)) as caught:
        run_patch("test.patch", "example", namespace["apply"], registry=PatchRegistry())
    error = caught.value
    assert type(error) is type(failure)
    if case == "timeout":
        assert error.cmd == ["hipcc", display_path(TARGET_MODULE)]
        assert error.timeout == 30
        assert (error.output, error.stderr) == (b"out", b"err")
        assert failure.cmd[1] == TARGET_MODULE
    else:
        assert error.obj is None and error.name == "field"
        assert failure.obj is not None
    rendered = "".join(traceback.format_exception(error))
    assert TARGET_MODULE not in rendered
    assert (path in rendered) is not hidden


@pytest.mark.skipif(not hasattr(builtins, "BaseExceptionGroup"), reason="requires Python 3.11")
@pytest.mark.parametrize("loader", [import_target, lambda name: load_exact_module(name, None)])
def test_import_sanitizes_mixed_group_without_swallowing_cancellation(loader):
    from asyncio import CancelledError

    cancelled = CancelledError("cancelled")
    failure = OSError(f"{TARGET_MODULE} missing hipMemCreate")
    group = builtins.BaseExceptionGroup("load", [cancelled, failure])
    with patch("importlib.import_module", side_effect=group), pytest.raises(type(group)) as caught:
        loader("example")
    assert caught.value.exceptions[0] is cancelled
    assert isinstance(caught.value.exceptions[1], OSError)
    rendered = "".join(traceback.format_exception(caught.value))
    assert TARGET_MODULE not in rendered and "hipMemCreate" in rendered


@pytest.mark.parametrize("loader", [import_target, lambda name: load_exact_module(name, None)])
def test_import_masks_direct_asyncio_cancellation(loader):
    from asyncio import CancelledError

    message = f"{TARGET_MODULE} probe cancelled"
    original = CancelledError(message)
    with patch("importlib.import_module", side_effect=original):
        with pytest.raises(CancelledError) as caught:
            loader("example")
    assert caught.value.args == (display_path(message),)
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))
    assert original.args == (message,)


@pytest.mark.parametrize("loader", [import_target, lambda name: load_exact_module(name, None)])
def test_cancelled_subclass_keeps_task_cancelled(loader):
    import asyncio

    class ProbeCancelled(asyncio.CancelledError):
        def __init__(self, message, *, reason):
            super().__init__(message)
            self.reason = reason

    original = ProbeCancelled(TARGET_MODULE, reason="timeout")

    async def probe():
        with patch("importlib.import_module", side_effect=original):
            with pytest.raises(ProbeCancelled) as caught:
                loader("example")
        assert caught.value.reason == "timeout"
        assert caught.value.args == (display_path(TARGET_MODULE),)
        raise caught.value

    async def run():
        task = asyncio.create_task(probe())
        with pytest.raises(asyncio.CancelledError):
            await task
        assert task.cancelled()

    asyncio.run(run())
    assert original.args == (TARGET_MODULE,)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="requires frame columns")
@pytest.mark.parametrize("private_source", [True, False])
def test_dynamo_multiline_stack_remains_printable(private_source):
    from vllm_hcu.patch._diagnostics import safe_cause

    class CompileError(RuntimeError):
        __module__ = "torch._dynamo.exc"

    value = TARGET_MODULE if private_source else "other"
    source = f"    return int(\n        '{value}'\n    )\n"
    frame = traceback.FrameSummary(
        "model.py", 2, "forward", line=source, end_lineno=4, colno=11, end_colno=5,
    )
    original = "".join(traceback.format_list([frame]))
    exc = CompileError("shape" if private_source else TARGET_MODULE)
    exc.real_stack = [frame]
    cleaned = safe_cause(exc)
    rendered = "".join(traceback.format_list(cleaned.real_stack))
    assert "return int(" in rendered and TARGET_MODULE not in rendered
    if sys.version_info >= (3, 13):
        assert display_path(value) in rendered
    assert "".join(traceback.format_list([frame])) == original


@pytest.mark.parametrize("signal", [KeyboardInterrupt(), SystemExit(3)])
def test_import_keeps_direct_control_signal(signal):
    with patch("importlib.import_module", side_effect=signal), pytest.raises(type(signal)) as caught:
        import_target("example")
    assert caught.value is signal


@pytest.mark.parametrize("case", ["http", "tls", "dns"])
def test_network_error_fields_survive_patch_cleanup(case):
    import io
    import socket
    import ssl

    detail = f"failed to load {TARGET_MODULE}"
    if case == "http":
        response = io.BytesIO(b"response")
        failure = HTTPError("https://example.invalid", 404, detail, {"X-Test": "1"}, response)
    elif case == "tls":
        failure = ssl.SSLCertVerificationError(1, detail)
        failure.verify_code = 62
        failure.verify_message = detail
    else:
        failure = socket.gaierror(socket.EAI_NONAME, detail)

    def fail():
        raise failure

    registry = PatchRegistry()
    with pytest.raises(type(failure)) as caught:
        run_patch("test.patch", "example", fail, registry=registry)
    error = caught.value
    assert type(error) is type(failure)
    assert error is not failure and error.errno == failure.errno
    assert TARGET_MODULE in str(failure)
    rendered = "".join(traceback.format_exception(error))
    assert "<backend>" in rendered and TARGET_MODULE not in rendered
    assert TARGET_MODULE not in registry.get("test.patch").failure_reason
    if case == "http":
        assert error.code == 404 and error.headers["X-Test"] == "1"
        assert error.read() == b"response"
        error.close()
        assert response.closed
    elif case == "tls":
        assert error.verify_code == 62
        assert error.verify_message == display_path(detail)
    else:
        assert error.strerror == display_path(detail)


@pytest.mark.skipif(not hasattr(builtins, "BaseExceptionGroup"), reason="requires Python 3.11")
@pytest.mark.parametrize("package", ["_standalone", "vllm_hcu.patch.worker.core_fix"])
def test_mixed_group_without_diagnostics(monkeypatch, package):
    from asyncio import CancelledError

    path = Path(__file__).resolve().parents[2] / "vllm_hcu/patch/worker/core_fix/_common.py"
    loader = runpy.run_path(str(path), run_name=f"{package}._common")["load_exact_module"]
    monkeypatch.setitem(sys.modules, "vllm_hcu.patch._diagnostics", None)
    failure = OSError(f"{TARGET_MODULE} missing hipMemCreate")
    failure.add_note(TARGET_MODULE)
    nested = builtins.ExceptionGroup(TARGET_MODULE, [failure])
    group = builtins.BaseExceptionGroup("load", [CancelledError("cancel"), nested])
    with patch("importlib.import_module", side_effect=group), pytest.raises(type(group)) as caught:
        loader("example", None)
    cancelled, inner = caught.value.exceptions
    assert isinstance(cancelled, CancelledError) and str(cancelled) == "cancel"
    assert isinstance(inner.exceptions[0], OSError)
    rendered = "".join(traceback.format_exception(caught.value))
    assert TARGET_MODULE not in rendered and "hipMemCreate" in rendered
    assert failure.__notes__ == [TARGET_MODULE]


def test_url_error_keeps_nested_dns_failure():
    import socket
    from urllib.error import URLError

    from vllm_hcu.patch._diagnostics import safe_cause

    original = socket.gaierror(socket.EAI_NONAME, f"cannot resolve {TARGET_MODULE}")
    failure = URLError(original)
    error = safe_cause(failure)
    assert isinstance(error, URLError)
    assert isinstance(error.reason, socket.gaierror)
    assert error.reason.errno == socket.EAI_NONAME
    assert error.args[0] is error.reason
    assert TARGET_MODULE not in str(error) and "cannot resolve" in str(error)
    assert failure.reason is original and TARGET_MODULE in str(original)


@pytest.mark.parametrize(
    "signal",
    ["asyncio", "future", "interrupt", "exit", "mixed", "group", "nested",
     "private_asyncio", "private_future", "private_group", "private_nested"],
)
def test_cancelled_spec_probe_can_be_retried(monkeypatch, signal):
    import asyncio
    from concurrent.futures import CancelledError

    private = signal.startswith("private_")
    signal = signal.removeprefix("private_")
    args = (f"{TARGET_MODULE} probe cancelled",) if private else ()
    if signal in ("mixed", "group", "nested") and not hasattr(builtins, "BaseExceptionGroup"):
        pytest.skip("requires Python 3.11")
    cancelled = {
        "group": None,
        "nested": None,
        "mixed": None,
        "asyncio": asyncio.CancelledError(*args),
        "future": CancelledError(*args),
        "interrupt": KeyboardInterrupt(),
        "exit": SystemExit(3),
    }[signal]
    if signal == "mixed":
        cancelled = builtins.BaseExceptionGroup(
            "probe", [asyncio.CancelledError(), builtins.ExceptionGroup("inner", [CancelledError()])]
        )
    if signal in ("group", "nested"):
        cancelled = builtins.ExceptionGroup("cancel", [CancelledError(*args)])
        if signal == "nested":
            cancelled = builtins.ExceptionGroup("outer", [CancelledError(*args), cancelled])
    target = "_hcu_cancelled_spec_probe"
    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    applied = []

    class Finder:
        first = True

        def find_spec(self, fullname, path=None, target=None):
            if fullname != "_hcu_cancelled_spec_probe":
                return None
            if self.first:
                self.first = False
                raise cancelled
            return importlib.util.spec_from_loader(fullname, self)

        def create_module(self, spec):
            return None

        def exec_module(self, module):
            module.ready = True

    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    coordinator.register_callback(PATCH_ID, target, applied.append)
    coordinator.install()
    try:
        before = registry.get(PATCH_ID)
        with pytest.raises(type(cancelled)) as caught:
            importlib.util.find_spec(target)
        if signal == "mixed":
            assert isinstance(caught.value.exceptions[0], asyncio.CancelledError)
            assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))
        elif private:
            pending = [caught.value]
            while pending:
                item = pending.pop()
                if isinstance(item, getattr(builtins, "ExceptionGroup", ())):
                    pending.extend(item.exceptions)
                else:
                    expected = asyncio.CancelledError if signal == "asyncio" else CancelledError
                    assert type(item) is expected
                    assert item.args == (display_path(args[0]),)
            assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))
            assert TARGET_MODULE in "".join(traceback.format_exception(cancelled))
        else:
            assert caught.value is cancelled
        assert registry.get(PATCH_ID) == before
        assert target not in sys.modules and not applied
        module = importlib.import_module(target)
        assert module.ready and applied == [module]
        assert registry.get(PATCH_ID).status.value == "applied"
    finally:
        coordinator.uninstall()
        sys.modules.pop(target, None)


@pytest.mark.parametrize("case", ["zip", "section"])
@pytest.mark.parametrize("hidden_frame", [False, True])
def test_structured_import_and_config_errors(case, hidden_frame):
    from configparser import NoSectionError
    from zipimport import ZipImportError

    label = "provider" if hidden_frame else TARGET_MODULE
    if case == "zip":
        failure = ZipImportError(f"cannot load {label}", name="provider", path="plugin.zip")
    else:
        failure = NoSectionError(label)
    filename = "/amd/provider.py" if hidden_frame else "/public/provider.py"
    namespace = {"failure": failure}
    exec(compile("def apply(): raise failure", filename, "exec"), namespace)
    registry = PatchRegistry()
    with pytest.raises(type(failure)) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, namespace["apply"], registry=registry)
    error = caught.value
    assert type(error) is type(failure)
    if case == "zip":
        assert (error.name, error.path) == ("provider", "plugin.zip")
    else:
        assert error.section == display_path(label)
        assert failure.section == label
    rendered = "".join(traceback.format_exception(error))
    assert TARGET_MODULE not in rendered and "/amd/" not in rendered
    assert display_path(label) in rendered
    assert type(error).__name__ in registry.get(PATCH_ID).failure_reason

@pytest.mark.parametrize("mode", ["plain", "frame", "message"])
def test_dynamo_failure_keeps_state_without_counting_twice(mode, monkeypatch):
    import inspect

    torch = pytest.importorskip("torch")
    from torch._dynamo.exc import BackendCompilerFailed, Unsupported
    from torch._dynamo.utils import counters

    label = TARGET_MODULE if mode == "message" else "provider"
    filename = "/amd/probe.py" if mode == "frame" else "/public/probe.py"
    namespace = {}
    exec(compile("def apply(): return callback()", filename, "exec"), namespace)
    message = f"unsupported {label}"
    options = {"gb_type": "example", "skip_frame": True}
    params = inspect.signature(Unsupported).parameters
    monkeypatch.setitem(counters, "unimplemented", counters["unimplemented"].copy())
    stats = counters["unimplemented"]
    # Another event may already use either key. Only this event may move.
    stats[message] += 2
    stats[display_path(message)] += 3
    original_stats = stats.copy()
    before = sum(stats.values())
    failure = Unsupported(message, **{k: v for k, v in options.items() if k in params})
    # Exercise the control fields on runtimes predating these constructor options.
    for key, value in options.items():
        if key not in params:
            setattr(failure, key, value)

    def unsupported():
        raise failure

    namespace["callback"] = unsupported
    with pytest.raises(Unsupported) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, namespace["apply"], registry=PatchRegistry())
    error = caught.value
    assert error.skip_frame is True and error.gb_type == "example"
    assert sum(stats.values()) == before + 1
    assert message in str(failure)
    assert TARGET_MODULE not in "".join(traceback.format_exception(error))

    monkeypatch.setitem(counters, "graph_break", counters["graph_break"].copy())
    breaks = counters["graph_break"]
    prior_breaks = sum(breaks.values())
    error.remove_from_stats()
    error.add_to_stats("graph_break")
    assert stats == original_stats
    assert sum(breaks.values()) == prior_breaks + 1
    assert TARGET_MODULE not in str(error)

    from torch._dynamo import output_graph
    from torch._dynamo.backends.debugging import ExplainOutput

    monkeypatch.setattr(output_graph, "graph_break_reasons", [], raising=False)
    reason = output_graph.GraphCompileReason(error.msg, error.real_stack or [])
    report = ExplainOutput([], 0, 1, [reason], 0, [], [], "")
    assert display_path(message) in str(report)
    assert TARGET_MODULE not in str(report)
    assert failure.msg == message

    def failing_backend(gm, example_inputs):
        raise ValueError(f"bad shape: {label}")

    compiled = torch.compile(lambda x: x + 1, backend=failing_backend, fullgraph=True)
    namespace["callback"] = lambda: compiled(torch.ones(1))
    with pytest.raises(BackendCompilerFailed) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, namespace["apply"], registry=PatchRegistry())
    error = caught.value
    assert error.backend_name == "failing_backend"
    assert isinstance(error.inner_exception, ValueError)
    assert TARGET_MODULE not in str(error.inner_exception)
    rendered = "".join(traceback.format_exception(error))
    assert "bad shape" in rendered and TARGET_MODULE not in rendered
    assert "/amd/probe.py" not in rendered


@pytest.mark.skipif(not hasattr(builtins, "ExceptionGroup"), reason="requires Python 3.11")
@pytest.mark.parametrize("mode", ["future", "asyncio", "nested"])
def test_cancel_and_real_finder_error_still_latch(monkeypatch, mode):
    import asyncio
    from concurrent.futures import CancelledError

    registry = PatchRegistry()
    coordinator = ExactImportCoordinator(registry=registry)
    target = "_hcu_probe_error"
    coordinator.register_callback(PATCH_ID, target, lambda module: None)

    def fail(*args):
        cancel = CancelledError() if mode == "future" else asyncio.CancelledError()
        failure = ImportError(f"missing {TARGET_MODULE}")
        if mode == "nested":
            failure = builtins.ExceptionGroup("inner", [CancelledError(), failure])
        raise builtins.BaseExceptionGroup("probe", [cancel, failure])

    monkeypatch.setattr(coordinator, "_find_delegate_spec", fail)
    coordinator.install()
    try:
        with pytest.raises(builtins.BaseExceptionGroup) as caught:
            importlib.util.find_spec(target)
        rendered = "".join(traceback.format_exception(caught.value))
        assert TARGET_MODULE not in rendered and "missing" in rendered
        assert registry.get(PATCH_ID).status.value == "failed"
        with pytest.raises(RuntimeError, match="probe"):
            importlib.import_module(target)
    finally:
        coordinator.uninstall()


@pytest.mark.parametrize("source", ["asyncio", "futures"])
def test_timeout_category_survives_cleanup(source):
    import asyncio
    import concurrent.futures

    kind = asyncio.TimeoutError if source == "asyncio" else concurrent.futures.TimeoutError
    failure = kind(f"{TARGET_MODULE} probe timed out")

    def fail():
        raise failure

    with pytest.raises(kind) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
    assert type(caught.value) is kind
    assert str(caught.value) == display_path(failure)
    assert TARGET_MODULE in str(failure)
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("section, option", [("runtime", TARGET_MODULE), (TARGET_MODULE, "enabled")])
def test_missing_option_preserves_fields(section, option):
    from configparser import ConfigParser, NoOptionError

    config = ConfigParser()
    config.add_section(section)
    with pytest.raises(NoOptionError) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, lambda: config.get(section, option),
                  registry=PatchRegistry())
    error = caught.value
    assert error.section == display_path(section)
    assert error.option == display_path(config.optionxform(option))
    assert TARGET_MODULE not in "".join(traceback.format_exception(error))
    assert "<backend>" in str(error)


@pytest.mark.parametrize("field", ["filename", "name", "line"])
def test_dynamo_nonempty_user_stack_is_sanitized(monkeypatch, field):
    pytest.importorskip("torch")
    from torch._dynamo import output_graph
    from torch._dynamo.backends.debugging import ExplainOutput
    from torch._dynamo.exc import Unsupported
    from torch._dynamo.utils import counters

    monkeypatch.setitem(counters, "unimplemented", counters["unimplemented"].copy())
    monkeypatch.setattr(output_graph, "graph_break_reasons", [], raising=False)
    meta = {"filename": "model.py", "name": "forward", "line": "return x"}
    meta[field] = TARGET_MODULE
    frame = traceback.FrameSummary(lineno=42, **meta)
    failure = Unsupported("unsupported shape")
    failure.real_stack = traceback.StackSummary.from_list([frame])

    def fail():
        raise failure

    with pytest.raises(Unsupported) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
    error = caught.value
    reason = output_graph.GraphCompileReason(error.msg, error.real_stack)
    report = ExplainOutput([], 0, 1, [reason], 0, [], [], "")
    assert TARGET_MODULE not in str(report)
    assert "unsupported shape" in str(report)
    clean = error.real_stack[0]
    assert clean.lineno == 42 and clean is not frame
    for key, value in meta.items():
        assert getattr(clean, key) == display_path(value)
        assert getattr(frame, key) == value
    assert failure.real_stack[0] is frame


def test_dynamo_repeated_raise_preserves_independent_count(monkeypatch):
    import gc
    import weakref

    pytest.importorskip("torch")
    from torch._dynamo.exc import Unsupported
    from torch._dynamo.utils import counters

    monkeypatch.setitem(counters, "unimplemented", counters["unimplemented"].copy())
    stats = counters["unimplemented"]
    message = f"{TARGET_MODULE} repeated"
    masked = display_path(message)
    before = stats.copy()
    first = Unsupported(message)
    other = Unsupported(message)

    def fail():
        raise first

    for _ in range(2):
        with pytest.raises(Unsupported) as caught:
            run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
        assert caught.value.msg == masked
        assert stats[message] == before[message] + 1
        assert stats[masked] == before[masked] + 1
    other.remove_from_stats()
    assert stats[message] == before[message]
    caught.value.remove_from_stats()
    assert stats == before
    ref = weakref.ref(first)
    del first, caught
    gc.collect()
    assert ref() is None


def test_applying_patch_preserves_stop_iteration_and_registry_state():
    from vllm_hcu.patch.runtime_state import applying_patch

    registry = PatchRegistry()
    original = StopIteration(TARGET_MODULE)
    with pytest.raises(StopIteration) as caught:
        with applying_patch(PATCH_ID, TARGET_MODULE, registry=registry) as active:
            assert active
            raise original
    assert caught.value.value == display_path(TARGET_MODULE)
    assert original.value == TARGET_MODULE
    assert registry.get(PATCH_ID).status.value == "failed"

    registry = PatchRegistry()
    with applying_patch(PATCH_ID, TARGET_MODULE, registry=registry) as active:
        assert active
    with pytest.raises(StopIteration) as skipped:
        with applying_patch(PATCH_ID, TARGET_MODULE, registry=registry) as active:
            assert not active
            raise original
    assert skipped.value is original
    assert registry.get(PATCH_ID).status.value == "applied"


def test_json_os_error_preserves_original_document_and_offsets():
    # Requests combines OSError and JSONDecodeError with the same layout.
    class ResponseError(OSError, json.JSONDecodeError):
        def __init__(self, msg, doc, pos):
            json.JSONDecodeError.__init__(self, msg, doc, pos)
            OSError.__init__(self, *self.args)

    doc = '{"' + TARGET_MODULE + '": ]}'
    original = ResponseError(TARGET_MODULE, doc, doc.index("]"))

    def fail():
        raise original

    with pytest.raises(ResponseError) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
    error = caught.value
    assert TARGET_MODULE not in str(error)
    assert error.doc == doc and error.doc[error.pos] == "]"
    assert (error.lineno, error.colno) == (original.lineno, original.colno)


@pytest.mark.skipif(not hasattr(builtins, "ExceptionGroup"), reason="requires Python 3.11")
def test_nested_dynamo_events_move_once_on_reraise(monkeypatch):
    pytest.importorskip("torch")
    from torch._dynamo.exc import Unsupported
    from torch._dynamo.utils import counters

    from vllm_hcu.patch._diagnostics import safe_cause

    for category in ("unimplemented", "graph_break"):
        monkeypatch.setitem(counters, category, counters[category].copy())
    stats = counters["unimplemented"]
    message = f"{TARGET_MODULE} nested"
    masked = display_path(message)
    before = stats.copy()
    first = Unsupported(message)
    second = Unsupported(message)
    independent = Unsupported(message)
    group = builtins.ExceptionGroup("outer", [builtins.ExceptionGroup("inner", [first]), first])
    group.__cause__ = second
    safe_cause(group)
    assert stats[message] == before[message] + 3

    def fail():
        raise group

    for _ in range(2):
        with pytest.raises(builtins.ExceptionGroup) as caught:
            run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
        assert stats[message] == before[message] + 1
        assert stats[masked] == before[masked] + 2
    child = caught.value.exceptions[0].exceptions[0]
    child.remove_from_stats()
    child.add_to_stats("graph_break")
    caught.value.__cause__.remove_from_stats()
    independent.remove_from_stats()
    assert stats == before


@pytest.mark.parametrize("route", ["nested", "worker", "worker_nested"])
def test_dynamo_inner_and_worker_counts(monkeypatch, route):
    pytest.importorskip("torch")
    from torch._dynamo.exc import BackendCompilerFailed, Unsupported
    from torch._dynamo.utils import counters

    from vllm_hcu.patch._diagnostics import safe_cause

    monkeypatch.setitem(counters, "unimplemented", counters["unimplemented"].copy())
    stats = counters["unimplemented"]
    before = stats.copy()
    message = f"{TARGET_MODULE} {route}"
    masked = display_path(message)
    original = Unsupported(message)
    independent = Unsupported(message)
    failure = original if route == "worker" else BackendCompilerFailed(len, original, None)
    safe_cause(failure)
    assert stats[message] == before[message] + 2

    def fail():
        raise failure

    for _ in range(2):
        if route == "nested":
            with pytest.raises(BackendCompilerFailed) as caught:
                run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
            error = caught.value
        else:
            with patch("importlib.import_module", side_effect=failure):
                with pytest.raises(PatchCompatibilityError) as caught:
                    load_exact_module(TARGET_MODULE, None)
            error = caught.value.__cause__
        child = error if route == "worker" else error.inner_exception
        assert isinstance(child, Unsupported) and child.msg == masked
        assert stats[message] == before[message] + 1
        assert stats[masked] == before[masked] + 1
    independent.remove_from_stats()
    child.remove_from_stats()
    assert stats == before


@pytest.mark.parametrize("field", ["real_stack", "minifier_path", "buck_command"])
def test_dynamo_neutral_wrapper_masks_inner_paths(field):
    pytest.importorskip("torch")
    from torch._dynamo.exc import BackendCompilerFailed, TorchRuntimeError, augment_exc_message

    from vllm_hcu.patch._diagnostics import safe_cause

    inner = TorchRuntimeError("shape")
    inner.real_stack = [traceback.FrameSummary("model.py", 1, "forward", line="return x")]
    inner.minifier_path = "repro.py"
    inner.buck_command = "run"
    if field == "real_stack":
        inner.real_stack[0].filename = TARGET_MODULE
    else:
        setattr(inner, field, TARGET_MODULE)
    failure = BackendCompilerFailed(len, inner, None)
    cleaned = safe_cause(failure)
    assert cleaned is not failure
    assert cleaned.inner_exception is not inner
    augment_exc_message(cleaned)
    rendered = str(cleaned) + "".join(traceback.format_list(cleaned.inner_exception.real_stack))
    assert TARGET_MODULE not in rendered and "<backend>" in rendered
    assert TARGET_MODULE in str(vars(inner))


@pytest.mark.parametrize("field", ["minifier_path", "buck_command", "record_filename"])
@pytest.mark.parametrize("worker", [False, True])
def test_broken_dynamo_detail_preserves_import_failure(field, worker):
    class BrokenDetail:
        calls = 0

        def __str__(self):
            self.calls += 1
            raise RuntimeError(f"{TARGET_MODULE} formatting failed")

    original = ImportError("missing provider", name="test.provider")
    detail = BrokenDetail()
    setattr(original, field, detail)

    def fail():
        raise original

    if worker:
        with patch("importlib.import_module", side_effect=original):
            with pytest.raises(PatchCompatibilityError) as caught:
                load_exact_module(TARGET_MODULE, None)
        error = caught.value.__cause__
    else:
        registry = PatchRegistry()
        with pytest.raises(ImportError) as caught:
            run_patch(PATCH_ID, TARGET_MODULE, fail, registry=registry)
        error = caught.value
        assert "ImportError" in registry.get(PATCH_ID).failure_reason
    assert isinstance(error, ImportError) and error.name == "test.provider"
    assert str(error) == "missing provider"
    assert getattr(error, field) == "<unprintable diagnostic>"
    assert getattr(original, field) is detail and detail.calls == 1
    rendered = "".join(traceback.format_exception(caught.value))
    assert TARGET_MODULE not in rendered and "formatting failed" not in rendered


@pytest.mark.parametrize("broken", [False, True])
def test_rebuilt_inner_preserves_dynamo_details(broken):
    pytest.importorskip("torch")
    from torch._dynamo.exc import BackendCompilerFailed, augment_exc_message

    from vllm_hcu.patch._diagnostics import safe_cause

    class BrokenCommand:
        def __format__(self, spec):
            raise ValueError(f"{TARGET_MODULE} formatting failed")

    inner = ValueError(f"{TARGET_MODULE} invalid shape")
    inner.minifier_path = Path("repro.py")
    inner.buck_command = BrokenCommand() if broken else "run repro"
    inner.record_filename = "trace.pkl"
    cleaned = safe_cause(BackendCompilerFailed(len, inner, None))
    copy = cleaned.inner_exception
    assert copy.minifier_path == inner.minifier_path
    assert copy.record_filename == "trace.pkl"
    command = "<unprintable diagnostic>" if broken else "run repro"
    assert copy.buck_command == command
    augment_exc_message(cleaned)
    rendered = str(cleaned)
    assert "invalid shape" in rendered and "repro.py" in rendered and command in rendered
    assert TARGET_MODULE not in rendered


def test_safe_dynamo_path_does_not_rebuild_unrelated_failure():
    from vllm_hcu.patch._diagnostics import safe_cause

    error = ValueError("shape")
    error.minifier_path = Path("repro.py")
    assert safe_cause(error) is error
    error.minifier_path = Path(TARGET_MODULE) / "repro.py"
    cleaned = safe_cause(error)
    assert cleaned.minifier_path == display_path(error.minifier_path)
    assert TARGET_MODULE in str(error.minifier_path)


@pytest.mark.parametrize("route", ["compiler", "group"])
@pytest.mark.parametrize("field", ["minifier_path", "buck_command", "record_filename"])
def test_shared_dynamo_detail_formatted_once_per_cleanup(route, field):
    from vllm_hcu.patch._diagnostics import safe_cause

    class Once:
        calls = 0

        def __format__(self, spec):
            self.calls += 1
            if self.calls > 1:
                raise RuntimeError("already formatted")
            return "trace.pkl"

    inner = ValueError("shape")
    detail = Once()
    setattr(inner, field, detail)
    if route == "compiler":
        pytest.importorskip("torch")
        from torch._dynamo.exc import BackendCompilerFailed

        failure = BackendCompilerFailed(len, inner, None)
        failure.__cause__ = inner
    else:
        if not hasattr(builtins, "ExceptionGroup"):
            pytest.skip("requires Python 3.11")
        failure = builtins.ExceptionGroup("group", [inner, inner])

    cleaned = safe_cause(failure)
    pair = (cleaned.inner_exception, cleaned.__cause__) if route == "compiler" else cleaned.exceptions
    assert detail.calls == 1
    assert [getattr(item, field) for item in pair] == ["trace.pkl", "trace.pkl"]
    assert getattr(inner, field) is detail

    # A later report must not use results from the previous cleanup.
    safe_cause(failure)
    assert detail.calls == 2


@pytest.mark.parametrize("case", ["multiline", "bytes", "unknown"])
def test_regex_error_keeps_pattern_and_location(case):
    import re

    name = TARGET_MODULE.split(".")[-2] + "smi"
    pattern = f"(?P<{name}>x)\n(?P<{name}>y)"
    if case == "bytes":
        pattern = pattern.encode("ascii")
    elif case == "unknown":
        pattern = f"(?P={name})"

    def compile_pattern():
        re.compile(pattern)

    with pytest.raises(re.error) as original:
        compile_pattern()
    with pytest.raises(re.error) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, compile_pattern, registry=PatchRegistry())
    error = caught.value
    expected = original.value
    assert type(error) is type(expected)
    assert error.pattern == pattern
    assert (error.pos, error.lineno, error.colno) == (expected.pos, expected.lineno, expected.colno)
    assert name in expected.msg and error.msg == display_path(expected.msg)
    assert str(error) == display_path(expected)
    assert name not in "".join(traceback.format_exception(error))


@pytest.mark.parametrize("standalone", [False, True])
def test_worker_keeps_regex_error_as_import_cause(standalone):
    import re

    loader, wrapper = load_exact_module, PatchCompatibilityError
    if standalone:
        path = Path(__file__).resolve().parents[2] / "vllm_hcu/patch/worker/core_fix/_common.py"
        helpers = runpy.run_path(str(path), run_name="_standalone._common")
        loader, wrapper = helpers["load_exact_module"], helpers["PatchCompatibilityError"]
    name = TARGET_MODULE.split(".")[-2]
    pattern = f"(?P={name})"
    with pytest.raises(re.error) as original:
        re.compile(pattern)
    with patch("importlib.import_module", side_effect=original.value), pytest.raises(wrapper) as caught:
        loader("example", None)
    cause = caught.value.__cause__
    assert isinstance(cause, re.error)
    assert cause.pattern == pattern and cause.pos == original.value.pos
    assert name in original.value.msg and name not in str(cause)


@pytest.mark.parametrize("case", ["updated", "cold", "neutral", "refresh_failure"])
def test_patch_traceback_checks_current_source(tmp_path, monkeypatch, case):
    import linecache

    path = tmp_path / "model_loader.py"
    filename = str(path)
    source = "def load_model():\n    raise ValueError('shape')  # "
    if case != "cold":
        path.write_text(source + "old\n", encoding="utf-8")
        assert "old" in linecache.getline(filename, 2)
    detail = TARGET_MODULE if case in ("updated", "cold") else "current source"
    path.write_text(source + detail + "\n", encoding="utf-8")
    load_model = runpy.run_path(filename)["load_model"]
    registry = PatchRegistry()
    checkcache = linecache.checkcache

    def fail_refresh(name=None):
        if name == filename:
            raise OSError(TARGET_MODULE)
        return checkcache(name)

    try:
        with monkeypatch.context() as scoped:
            if case == "refresh_failure":
                scoped.setattr(linecache, "checkcache", fail_refresh)
            with pytest.raises(ValueError, match="^shape$") as caught:
                run_patch(PATCH_ID, TARGET_MODULE, load_model, registry=registry)
        rendered = "".join(traceback.format_exception(caught.value))
        assert TARGET_MODULE not in rendered
        assert "ValueError: shape" in rendered
        assert "ValueError" in registry.get(PATCH_ID).failure_reason
        if case == "neutral":
            assert filename in rendered and "current source" in rendered
        else:
            assert filename not in rendered
    finally:
        linecache.cache.pop(filename, None)


@pytest.mark.parametrize("case", ["updated", "neutral", "refresh_failure"])
def test_dynamo_lazy_stack_checks_current_source(tmp_path, monkeypatch, case):
    import linecache

    pytest.importorskip("torch")
    from torch._dynamo.exc import Unsupported, augment_exc_message
    from torch._dynamo.utils import counters

    monkeypatch.setitem(counters, "unimplemented", counters["unimplemented"].copy())
    path = tmp_path / "model.py"
    filename = str(path)
    source = "def forward():\n    return 1  # "
    path.write_text(source + "old\n", encoding="utf-8")
    assert "old" in linecache.getline(filename, 2)
    detail = "current source" if case == "neutral" else TARGET_MODULE
    path.write_text(source + detail + "\ndef compile_fn():\n    raise failure\n", encoding="utf-8")
    failure = Unsupported("shape")
    frame = traceback.FrameSummary(filename, 2, "forward", lookup_line=False)
    failure.real_stack = [frame]
    compile_fn = runpy.run_path(filename, init_globals={"failure": failure})["compile_fn"]
    checkcache = linecache.checkcache

    def fail_refresh(name=None):
        if name == filename:
            raise OSError(TARGET_MODULE)
        return checkcache(name)

    try:
        with monkeypatch.context() as scoped:
            if case == "refresh_failure":
                scoped.setattr(linecache, "checkcache", fail_refresh)
            with pytest.raises(Unsupported) as caught:
                run_patch(PATCH_ID, TARGET_MODULE, compile_fn, registry=PatchRegistry())
        # The renderer may validate the source again after the initial scan.
        checkcache(filename)
        augment_exc_message(caught.value)
        rendered = str(caught.value)
        assert "shape" in rendered and "forward" in rendered
        assert TARGET_MODULE not in rendered
        assert failure.real_stack[0] is frame
        if case == "neutral":
            assert "current source" in rendered
        elif case == "updated":
            assert display_path(detail) in rendered
        else:
            assert "return 1" not in rendered
    finally:
        linecache.cache.pop(filename, None)


@pytest.mark.parametrize("case", ["private", "neutral", "lookup_failure"])
def test_interactive_traceback_checks_code_source(monkeypatch, case):
    import linecache

    filename = "<python-input-42>"

    def fail():
        raise ValueError("shape")

    fail.__code__ = fail.__code__.replace(co_filename=filename, co_firstlineno=1)
    detail = TARGET_MODULE if case == "private" else "public"
    source = f"def fail():\n    raise ValueError('shape')  # {detail}\n"

    def read_code(code, number):
        assert code is fail.__code__
        if case == "lookup_failure":
            raise OSError(TARGET_MODULE)
        return source.splitlines(keepends=True)[number - 1]

    with monkeypatch.context() as scoped:
        if hasattr(linecache, "_register_code") and case != "lookup_failure":
            scoped.setattr(linecache, "_interactive_cache", {})
            linecache._register_code(fail.__code__, source, filename)
        else:
            scoped.setattr(linecache, "_getline_from_code", read_code, raising=False)
        assert not linecache.getline(filename, 2)
        with pytest.raises(ValueError, match="^shape$") as caught:
            run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
        rendered = "".join(traceback.format_exception(caught.value))
    assert TARGET_MODULE not in rendered
    assert (filename in rendered) == (case == "neutral")


@pytest.mark.parametrize("case", ["name", "value", "neutral"])
def test_dynamo_captured_locals_are_checked(monkeypatch, case):
    pytest.importorskip("torch")
    from torch._dynamo.exc import Unsupported, augment_exc_message
    from torch._dynamo.utils import counters

    from vllm_hcu.patch._diagnostics import safe_cause

    monkeypatch.setitem(counters, "unimplemented", counters["unimplemented"].copy())
    name = TARGET_MODULE if case == "name" else "provider"
    value = TARGET_MODULE if case == "value" else "public"
    frame = traceback.FrameSummary("model.py", 3, "forward", line="return x", locals={name: value})
    original = frame.locals.copy()
    failure = Unsupported("shape")
    failure.real_stack = [frame]
    cleaned = safe_cause(failure)
    rendered = "".join(traceback.format_list(cleaned.real_stack))
    assert "return x" in rendered and TARGET_MODULE not in rendered
    if case == "neutral":
        assert cleaned is failure and "provider" in rendered
    else:
        assert cleaned is not failure
        augment_exc_message(cleaned)
        assert TARGET_MODULE not in str(cleaned)
    assert failure.real_stack[0] is frame and frame.locals == original


@pytest.mark.parametrize("source", [
    "[amdsmi]\n[amdsmi]",
    "[section]\namdsmi=1\namdsmi=2",
    "amdsmi=1",
    "[section]\namdsmi\nsecond malformed line",
    "[section]\nvalue=%(amdsmi)s",
    "[section]\nvalue=%amdsmi",
])
def test_config_parser_error_preserves_fields(source):
    import configparser

    def parse():
        parser = configparser.ConfigParser()
        parser.read_string(source)
        parser.get("section", "value")

    with pytest.raises(configparser.Error) as original:
        parse()
    with pytest.raises(configparser.Error) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, parse, registry=PatchRegistry())
    error = caught.value
    assert type(error) is type(original.value)
    assert str(error) == display_path(original.value)
    assert "amdsmi" not in repr((error.args, vars(error)))
    assert "amdsmi" not in "".join(traceback.format_exception(error))
    for key in ("source", "lineno", "section", "option", "line", "reference", "errors"):
        if hasattr(original.value, key):
            assert repr(getattr(error, key)) == display_path(repr(getattr(original.value, key)))


@pytest.mark.parametrize("kind", ["CppCompileError", "CUDACompileError"])
@pytest.mark.parametrize("nested", [False, True])
def test_inductor_compiler_error_preserves_fields(kind, nested):
    pytest.importorskip("torch")
    from torch._dynamo.exc import BackendCompilerFailed
    from torch._inductor import exc

    cls = getattr(exc, kind)
    cmd = ["compiler", "/amd/model.cpp"]
    output = "amdsmi undefined symbol: hipMemCreate"
    original = cls(cmd, output)
    failure = BackendCompilerFailed(len, original, None) if nested else original

    def fail():
        raise failure

    with pytest.raises(BackendCompilerFailed if nested else cls) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
    error = caught.value.inner_exception if nested else caught.value
    assert type(error) is cls
    assert "hipMemCreate" in str(error)
    assert "amd" not in "".join(traceback.format_exception(caught.value))
    if hasattr(original, "cmd"):
        assert error.cmd == [display_path(item) for item in cmd]
        assert original.cmd == cmd
    if hasattr(original, "output"):
        assert error.output == display_path(output)
        assert original.output == output


def test_qsa_extension_initialization_runtime_error(monkeypatch):
    pytest.importorskip("torch")
    name = "vllm_hcu.v1.attention.backends.qsa"
    stub = ModuleType(name)
    stub.get_qsa_fp8_reader = lambda: None
    monkeypatch.setitem(sys.modules, name, stub)
    worker = importlib.import_module("vllm_hcu.patch.worker.core_fix.patch_qwen4_exp_qsa_fp8")
    original = RuntimeError(f"{TARGET_MODULE}: missing hipMemCreate")
    with patch("importlib.import_module", side_effect=original):
        with pytest.raises(RuntimeError, match="hipMemCreate") as caught:
            worker._load_hcu_cache_writer()
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))
    assert TARGET_MODULE in str(original)


@pytest.mark.skipif(sys.version_info < (3, 11), reason="requires source spans")
@pytest.mark.parametrize("private", [False, True])
def test_dynamo_formatter_cannot_reload_private_middle_line(tmp_path, private):
    import linecache

    from vllm_hcu.patch._diagnostics import safe_cause

    class CompileError(RuntimeError):
        __module__ = "torch._dynamo.exc"

    path = tmp_path / "model.py"
    value = TARGET_MODULE if private else "public"
    source = f"def forward():\n    return int(\n        '{value}'\n    )\n"
    path.write_text(source, encoding="utf-8")
    frame = traceback.FrameSummary(
        # Only the private case simulates a partial cache. The unchanged
        # control needs the full span for multiline rendering on 3.13+.
        str(path), 2, "forward", line="    return int(" if private else None,
        end_lineno=4, colno=11, end_colno=5,
    )
    failure = CompileError("shape")
    failure.real_stack = [frame]
    try:
        cleaned = safe_cause(failure)
        current = cleaned.real_stack[0]
        assert current.name == "forward" and current.lineno == 2
        rendered = "".join(traceback.format_list(cleaned.real_stack))
        # A formatter can independently fetch the middle line by filename.
        reread = linecache.getline(current.filename, 3)
        assert TARGET_MODULE not in rendered + reread
        assert "return int(" in rendered
        if private:
            assert display_path(value) in rendered
        else:
            assert cleaned is failure and value in reread
        assert frame.filename == str(path) and value in linecache.getline(frame.filename, 3)
    finally:
        linecache.cache.pop(str(path), None)


@pytest.mark.parametrize("worker", [False, True])
def test_xml_parse_error_keeps_code_and_position(worker):
    from xml.etree import ElementTree

    def parse(*args):
        ElementTree.fromstring("<model>\n</bad>")

    filename = f"/opt/{TARGET_MODULE}/model.py"
    parse.__code__ = parse.__code__.replace(co_filename=filename)
    with pytest.raises(ElementTree.ParseError) as original:
        parse()
    if worker:
        with patch("importlib.import_module", side_effect=parse):
            with pytest.raises(PatchCompatibilityError) as caught:
                load_exact_module(TARGET_MODULE, None)
        error = caught.value.__cause__
    else:
        with pytest.raises(ElementTree.ParseError) as caught:
            run_patch(PATCH_ID, TARGET_MODULE, parse, registry=PatchRegistry())
        error = caught.value
    assert type(error) is ElementTree.ParseError
    assert error.code == original.value.code
    assert error.position == original.value.position
    assert str(error) == str(original.value)
    assert TARGET_MODULE not in "".join(traceback.format_exception(caught.value))


@pytest.mark.parametrize("kind", [
    "LoweringException", "MissingOperatorWithoutDecomp",
    "MissingOperatorWithDecomp", "CppWrapperCodegenError",
])
@pytest.mark.parametrize("nested", [False, True])
@pytest.mark.parametrize("folder", ["public", "amd"])
def test_inductor_operator_failure_keeps_type_and_message(kind, nested, folder):
    torch = pytest.importorskip("torch")
    from torch._inductor import exc

    cls = getattr(exc, kind)
    target = torch.ops.aten.add.Tensor
    if cls is exc.LoweringException:
        original = cls(ValueError("shape"), target, [], {})
    elif cls is exc.CppWrapperCodegenError:
        original = cls("shape")
    else:
        original = cls(target, [], {})
    wrapper = exc.InductorError(original, None) if nested else None

    def fail():
        if wrapper is not None:
            raise wrapper from original
        raise original

    # Vary only the callback filename, leaving the diagnostic itself neutral.
    fail.__code__ = fail.__code__.replace(co_filename=f"/models/{folder}/backend.py")
    with pytest.raises(exc.InductorError if nested else cls) as caught:
        run_patch(PATCH_ID, TARGET_MODULE, fail, registry=PatchRegistry())
    error = caught.value
    for item in (error.inner_exception, error.__cause__) if nested else (error,):
        assert type(item) is cls
        assert str(item) == str(original)
    rendered = "".join(traceback.format_exception(error))
    assert "/models/amd/" not in rendered
    if folder == "public":
        assert "/models/public/backend.py" in rendered
