# SPDX-License-Identifier: Apache-2.0
"""Process-level contracts shared by standalone and combined fusion packages."""

import hashlib
import io
import os
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

import vllm_hcu
from vllm_hcu.patch import import_coordinator, runtime_state


@pytest.mark.parametrize(("master", "feature"), [("0", "1"), ("1", "0")])
def test_disabled_fusions_do_not_import_package(monkeypatch, master, feature):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_GFX936_FUSIONS", feature)
    monkeypatch.setattr(vllm_hcu.patch, "apply_platform_patches", lambda: None)
    # Even importing the optional package would fail with this sentinel.
    monkeypatch.setitem(sys.modules, "vllm_hcu.gfx936_fusions", None)
    vllm_hcu._apply_platform_preserving_role()


def test_register_installed_features_once(monkeypatch, tmp_path, caplog):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    coordinator = import_coordinator.ExactImportCoordinator(registry=registry)
    monkeypatch.setattr(import_coordinator, "IMPORT_COORDINATOR", coordinator)
    monkeypatch.setattr(vllm_hcu.patch, "apply_platform_patches", lambda: None)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("VLLM_HCU_GFX936_FUSIONS", "1")
    monkeypatch.delenv("VLLM_HCU_GFX936_FUSION_AUDIT", raising=False)
    calls = []

    def stub(name):
        module = ModuleType(name)
        module.__spec__ = ModuleSpec(name, loader=None, origin=__file__)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    class Model:
        pass

    stub("vllm.model_executor.models.qwen3_5").Qwen3_5MoeForConditionalGeneration = Model
    stub("vllm_hcu.v1.attention.backends.flash_attn")
    stub("aiter.fused_moe_c")
    # Exercise the real loader and shipped archives without a compiler/device.
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(aot, "_binaries", {})
    monkeypatch.setattr(os, "confstr", lambda name: "glibc 2.34", raising=False)
    monkeypatch.setattr(aot, "version", lambda package: aot._TRITON_VERSION)
    expected = []
    root = Path(gfx.__file__).parent
    for provider, method in (
        ("attention.dispatch", "install_hcu_metadata"),
        ("moe.dispatch", "install"),
        ("gdn", "install"),
        ("moe.reduction", "install"),
        ("vision", "install"),
    ):
        if root.joinpath(*provider.split(".")).with_suffix(".py").exists():
            expected.append(provider)
            module = stub(f"{gfx.__name__}.{provider}")
            setattr(module, method, lambda *args, name=provider: calls.append(name))

    try:
        vllm_hcu._apply_platform_preserving_role()
        vllm_hcu._apply_platform_preserving_role()
        if not hasattr(tarfile, "data_filter"):
            assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.SKIPPED
            assert caplog.text.count("Skipping gfx936 fusions") == 1
            assert not coordinator.registrations() and not calls
            assert not aot._binaries and not list(tmp_path.iterdir())
            return
        Model()
        Model()
        assert sorted(calls) == sorted(expected)
        assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.APPLIED
        assert aot._binaries
        for archive in aot._ASSETS.glob("gfx936-*.tar.gz"):
            digest = hashlib.sha256(archive.read_bytes()).hexdigest()
            kernels = tmp_path / f".gfx936-fusions-{digest}" / "kernels"
            assert kernels.is_dir()
            for folder in kernels.iterdir():
                assert aot._binaries[folder.name] == folder
                assert list(folder.glob("*.hsaco")) and list(folder.glob("*.json"))
        assert len([r for r in registry.snapshot() if "model_fusions" in r.patch_id]) == 1
    finally:
        coordinator.uninstall()


def test_file_fingerprint_and_model_guard(tmp_path):
    from vllm_hcu.gfx936_fusions import model
    from vllm_hcu.gfx936_fusions._hash import sha256_file

    module = ModuleType("sample")
    path = tmp_path / "sample.py"
    module.__file__ = str(path)
    for payload in (b"", b"x" * (2 * 1024 * 1024) + b"tail"):
        path.write_bytes(payload)
        expected = hashlib.sha256(payload).hexdigest()
        assert sha256_file(path) == expected
    audit = model._Audit()
    policy = model.Policy.__new__(model.Policy)
    policy.data = {"source_sha256": {"sample": expected}}
    policy.audit = audit
    policy.verify([module])
    assert audit.source_sha256 == {"sample": expected}
    path.write_bytes(payload[:-1])
    with pytest.raises(RuntimeError, match="differ"):
        policy.verify([module])


@pytest.mark.parametrize("missing", ["data_filter", "keyword"])
def test_unsupported_tarfile_skips_before_registration(monkeypatch, tmp_path, caplog, missing):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    monkeypatch.setattr(gfx, "_register_callbacks", lambda: pytest.fail("registered callbacks"))
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "cache"))
    if missing == "data_filter":
        monkeypatch.delattr(tarfile, "data_filter", raising=False)
    else:
        monkeypatch.setattr(tarfile, "data_filter", lambda *args: None, raising=False)
        monkeypatch.setattr(tarfile.TarFile, "extractall", lambda self, path: pytest.fail("unsafe"))
    gfx.activate()
    gfx.activate()
    assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.SKIPPED
    assert caplog.text.count("Skipping gfx936 fusions") == 1
    assert not (tmp_path / "cache").exists()
    with pytest.raises(aot.BinaryUnavailable, match="data filter"):
        aot._unpack(next(aot._ASSETS.glob("gfx936-*.tar.gz")), tmp_path)


def test_concurrent_cold_unpack_and_warm_reuse(monkeypatch, tmp_path):
    from vllm_hcu.gfx936_fusions import aot

    if not aot.supports_safe_extraction():
        pytest.skip("Requires tarfile's data filter")
    extractions = []
    extract = tarfile.TarFile.extractall

    def counted(source, path, *, filter):
        extractions.append(filter)
        return extract(source, path, filter=filter)

    monkeypatch.setattr(tarfile.TarFile, "extractall", counted)
    for archive in aot._ASSETS.glob("gfx936-*.tar.gz"):
        extractions.clear()
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = list(pool.map(partial(aot._unpack, archive), [tmp_path] * 4))
        assert paths == [aot._unpack(archive, tmp_path)] * 4
        assert extractions == ["data"]
        assert list(paths[0].glob("*/*.hsaco"))
        assert list(tmp_path.glob("*/*.so"))


def test_unpack_rejects_escaping_member(tmp_path):
    from vllm_hcu.gfx936_fusions import aot

    if not aot.supports_safe_extraction():
        pytest.skip("Requires tarfile's data filter")
    archive = tmp_path / "bad.tar"
    with tarfile.open(archive, "w") as f:
        member = tarfile.TarInfo("../../outside")
        member.size = 1
        f.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(tarfile.FilterError):
        aot._unpack(archive, tmp_path)
    assert not (tmp_path / "outside").exists()
    assert not list(tmp_path.glob(".gfx936-*/kernels"))


@pytest.mark.parametrize("failure", ["missing", "mismatch", "cache"])
def test_unavailable_runtime_skips_once_before_callbacks(monkeypatch, tmp_path, caplog, failure):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    monkeypatch.setattr(gfx, "_register_callbacks", lambda: pytest.fail("registered callbacks"))
    monkeypatch.setattr(aot, "supports_safe_extraction", lambda: True)
    cache = tmp_path / "cache"
    monkeypatch.setenv("TRITON_CACHE_DIR", str(cache))
    if failure == "cache":
        cache.touch()

    def version(package):
        if failure == "missing":
            raise aot.PackageNotFoundError(package)
        return "other" if failure == "mismatch" else aot._TRITON_VERSION

    monkeypatch.setattr(os, "confstr", lambda name: "glibc 2.35", raising=False)
    monkeypatch.setattr(aot, "version", version)
    gfx.activate()
    gfx.activate()
    assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.SKIPPED
    assert caplog.text.count("Skipping gfx936 fusions") == 1
    assert not cache.is_dir()


def test_warm_cache_repairs_only_packaged_keys(monkeypatch, tmp_path):
    from vllm_hcu.gfx936_fusions import aot

    if not aot.supports_safe_extraction():
        pytest.skip("Requires tarfile's data filter")
    monkeypatch.setattr(os, "confstr", lambda name: "glibc 2.34", raising=False)
    monkeypatch.setattr(aot, "version", lambda package: aot._TRITON_VERSION)
    monkeypatch.setattr(aot, "_binaries", {})
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    aot.install()
    expected = aot._binaries.copy()
    folder = next(iter(expected.values()))
    (folder.parent / "unrelated").mkdir()
    binary = next(folder.glob("*.hsaco"))
    metadata = binary.with_suffix(".json")
    archive = next(a for a in aot._ASSETS.glob("gfx936-*.tar.gz")
                   if aot.sha256_file(a) in folder.parent.parent.name)
    with tarfile.open(archive) as source:
        name = next(n for n in source.getnames() if n.endswith(".so"))
        launcher = tmp_path / Path(name).relative_to("launchers")
    files = {p: p.read_bytes() for p in (binary, metadata, launcher)}
    for path in files:
        path.unlink()
        aot.install()
        assert aot._binaries == expected
        assert path.read_bytes() == files[path]
    binary.write_bytes(b"truncated")
    launcher.write_bytes(bytes(len(files[launcher])))
    metadata.unlink()
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(partial(aot._unpack, archive), [tmp_path] * 4))
    assert all(path.read_bytes() == data for path, data in files.items())


@pytest.mark.parametrize("failure", ["directory", "marker", "stream"])
def test_optional_model_audit_does_not_repeat_install(monkeypatch, tmp_path, caplog, failure):
    from vllm_hcu.gfx936_fusions import model

    folder = tmp_path / "audit"
    monkeypatch.setenv("VLLM_HCU_GFX936_FUSION_AUDIT", str(folder))
    monkeypatch.delenv("VLLM_HCU_GFX936_AUDIT_AFTER", raising=False)
    if failure == "directory":
        folder.touch()
    elif failure == "marker":
        def denied(*args):
            raise PermissionError("read-only marker")

        monkeypatch.setattr(Path, "write_text", denied)

    class Model:
        pass

    module = ModuleType("example")
    module.Qwen3_5MoeForConditionalGeneration = Model
    installed = []
    model.install(module, [lambda mod, instance, audit: installed.append(audit)])
    Model()
    Model()
    audit, = installed
    if failure == "stream":
        from unittest.mock import Mock

        stream = Mock()
        stream.write.side_effect = OSError("disk full")
        audit.log = stream
    for _ in range(2):
        audit.observe("sample", 1344, "")
    if failure == "stream":
        stream.close.assert_called_once()
    assert audit.folder is None and audit.log is None
    assert caplog.text.count("Disabling gfx936 audit") == 1


@pytest.mark.parametrize("reported", [
    "glibc 2.9", "glibc 2.33", "musl 1.2", "glibc x.y", None, ValueError("unsupported")
])
def test_incompatible_launcher_skips_before_cache_or_registration(
    monkeypatch, tmp_path, caplog, reported
):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    monkeypatch.setattr(aot, "supports_safe_extraction", lambda: True)
    monkeypatch.setattr(aot, "version", lambda name: aot._TRITON_VERSION)

    def confstr(name):
        assert name == "CS_GNU_LIBC_VERSION"
        if isinstance(reported, ValueError):
            raise reported
        return reported

    monkeypatch.setattr(os, "confstr", confstr, raising=False)
    monkeypatch.setattr(gfx, "_register_callbacks", lambda: pytest.fail("registered callbacks"))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    gfx.activate()
    gfx.activate()
    assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.SKIPPED
    assert caplog.text.count("glibc >= 2.34") == 1
    assert "TRITON_CACHE_DIR" not in os.environ
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("failure", ["mkdir", "unpack", "callbacks", None])
@pytest.mark.parametrize("setting", [None, "", "custom"])
def test_cache_publication(monkeypatch, tmp_path, failure, setting):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    monkeypatch.setattr(aot, "_binaries", {})
    monkeypatch.setattr(aot, "unavailable_reason", lambda: None)
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.chdir(tmp_path)
    # Record even an initially absent key for teardown after a successful install.
    monkeypatch.setenv("TRITON_CACHE_DIR", "temporary")
    monkeypatch.delenv("TRITON_CACHE_DIR")
    cache = tmp_path / "vllm-hcu" / "gfx936-fusions"
    if setting:
        cache = tmp_path / setting
        setting = str(cache)
    if setting is not None:
        monkeypatch.setenv("TRITON_CACHE_DIR", setting)
    if failure == "mkdir":
        cache.parent.mkdir(exist_ok=True)
        cache.touch()

    def unpack(archive, folder, *, index):
        assert os.environ.get("TRITON_CACHE_DIR") == setting
        assert folder == cache.resolve()
        index["sample"] = folder
        if failure == "unpack":
            raise OSError("full disk")

    def register():
        assert os.environ["TRITON_CACHE_DIR"] == str(cache)
        if failure == "callbacks":
            raise RuntimeError("callback failed")

    monkeypatch.setattr(aot, "_unpack", unpack)
    monkeypatch.setattr(gfx, "_register_callbacks", register)
    if failure == "callbacks":
        with pytest.raises(RuntimeError, match="callback failed"):
            gfx.activate()
        expected = runtime_state.PatchStatus.FAILED
    else:
        gfx.activate()
        expected = runtime_state.PatchStatus.SKIPPED if failure else runtime_state.PatchStatus.APPLIED
    assert registry.get("gfx936_fusions.bootstrap").status is expected
    assert os.environ.get("TRITON_CACHE_DIR") == (setting if failure else str(cache))
    if failure in ("mkdir", "unpack"):
        assert not aot._binaries


def test_master_off_after_registration(monkeypatch):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import model

    class Model:
        pass

    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    calls = []
    target = ModuleType("sample")
    target.Qwen3_5MoeForConditionalGeneration = Model
    model.install(target, [lambda *args: calls.append("attach")])
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "0")
    Model()
    assert not calls
    for callback in (
        gfx._install_flash_geometry, gfx._install_marlin_bridge, gfx._install_model_fusions
    ):
        with pytest.raises(import_coordinator.OptionalPatchUnavailable):
            callback(target)
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    Model()
    Model()
    assert calls == ["attach"]
