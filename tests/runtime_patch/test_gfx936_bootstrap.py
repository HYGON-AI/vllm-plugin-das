# SPDX-License-Identifier: Apache-2.0
"""Process-level contracts shared by standalone and combined fusion packages."""

import base64
import gzip
import hashlib
import io
import json
import os
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from importlib.machinery import ModuleSpec
from pathlib import Path
from types import ModuleType

import pytest

import vllm_hcu
from vllm_hcu.patch import import_coordinator, runtime_state

_LAUNCHER = "__triton_launcher.cpython-312-x86_64-linux-gnu.so"
_ARCHIVE = "gfx936-triton.tgz"


@pytest.mark.parametrize(("master", "feature"), [("0", "1"), ("1", "0")])
def test_disabled_fusions_do_not_import_package(monkeypatch, master, feature):
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", master)
    monkeypatch.setenv("VLLM_HCU_GFX936_FUSIONS", feature)
    monkeypatch.setattr(vllm_hcu.patch, "apply_platform_patches", lambda: None)
    # Even importing the optional package would fail with this sentinel.
    monkeypatch.setitem(sys.modules, "vllm_hcu.gfx936_fusions", None)
    vllm_hcu._apply_platform_preserving_role()


def test_register_installed_features_once(monkeypatch, tmp_path):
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
    # Exercise the real loader and shipped manifest without a compiler/device.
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
        Model()
        Model()
        assert sorted(calls) == sorted(expected)
        assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.APPLIED
        path = aot._ASSETS / "manifest.json"
        manifest = json.loads(path.read_bytes())
        release = tmp_path / f".gfx936-fusions-{hashlib.sha256(path.read_bytes()).hexdigest()}"
        assert len(aot._binaries) == len(manifest["kernels"]) == 98
        for kernel in manifest["kernels"]:
            metadata = {**manifest["defaults"], **kernel["metadata"]}
            key = base64.b32encode(bytes.fromhex(metadata["hash"])).decode().rstrip("=")
            folder = release / key
            assert aot._binaries[key] == folder
            name = metadata["name"]
            assert json.loads((folder / f"{name}.json").read_bytes()) == metadata
            assert hashlib.sha256((folder / f"{name}.hsaco").read_bytes()).hexdigest() == kernel["sha256"]
        assert len(manifest["launchers"]) == 10
        for key, digest in manifest["launchers"].items():
            assert hashlib.sha256((tmp_path / key / _LAUNCHER).read_bytes()).hexdigest() == digest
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


def _bundle(members, failure):
    if failure == "duplicate":
        members.insert(1, members[0])
    elif failure == "extra":
        members.append(("extra", members[0][1]))
    elif failure == "traversal":
        members.insert(0, ("../outside", members[0][1]))

    stream = io.BytesIO()
    fmt = tarfile.GNU_FORMAT if failure == "gnu" else tarfile.USTAR_FORMAT
    with tarfile.open(fileobj=stream, mode="w", format=fmt) as archive:
        for name, data in members:
            group = name.partition("/")[0]
            if failure == f"missing_{group}":
                continue
            if failure == f"corrupt_{group}":
                data += b"corrupt"
            info = tarfile.TarInfo(name)
            if failure == "pax":
                info.type = tarfile.XHDTYPE
            elif failure == "symlink" and group == "launchers":
                info.type = tarfile.SYMTYPE
                info.linkname = "../outside"
                data = b""
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        end = archive.offset
    raw = bytearray(stream.getvalue())
    if failure == "padding":
        raw[end - 1] = 1
    elif failure == "truncated_tar":
        raw = raw[:end]
    elif failure == "oversized":
        raw += bytes(2 * 1024 * 1024)
    compressed = bytearray(gzip.compress(raw))
    if failure == "truncated_gzip":
        return compressed[:-1]
    if failure == "concatenated_gzip":
        return compressed * 2
    if failure == "bad_crc":
        compressed[-8] ^= 1
    return compressed


@pytest.fixture
def package(monkeypatch, tmp_path, request):
    from vllm_hcu.gfx936_fusions import aot

    # A minimal copy keeps damage local and tests the actual shipped metadata.
    manifest = json.loads((aot._ASSETS / "manifest.json").read_bytes())
    kernel = manifest["kernels"][0]
    key, launcher = next(iter(manifest["launchers"].items()))
    names = (f"kernels/{kernel['sha256']}.hsaco", f"launchers/{launcher}.so")
    with tarfile.open(aot._ASSETS / _ARCHIVE, "r:gz") as source:
        members = [(name, source.extractfile(name).read()) for name in names]
    manifest.update(kernels=[kernel], launchers={key: launcher})
    root = tmp_path / "assets"
    root.mkdir()
    failure = getattr(request, "param", None)
    for group, name, data in (
        ("manifest", "manifest.json", json.dumps(manifest).encode()),
        ("archive", _ARCHIVE, _bundle(members, failure)),
    ):
        if failure != f"missing_{group}":
            (root / name).write_bytes(b"corrupt" if failure == f"corrupt_{group}" else data)
    monkeypatch.setattr(aot, "_ASSETS", root)
    return manifest


@pytest.mark.parametrize("package", [
    "missing_manifest", "corrupt_manifest", "missing_archive", "corrupt_archive",
    "missing_kernels", "corrupt_kernels", "missing_launchers", "corrupt_launchers",
    "duplicate", "extra", "traversal", "symlink", "pax", "truncated_tar",
    "truncated_gzip", "concatenated_gzip", "bad_crc", "oversized", "gnu", "padding",
], indirect=True)
def test_invalid_package_skips_before_publication(monkeypatch, tmp_path, package):
    _assert_package_skipped(monkeypatch, tmp_path)


def _assert_package_skipped(monkeypatch, tmp_path):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    monkeypatch.setattr(gfx, "_register_callbacks", lambda: pytest.fail("registered callbacks"))
    monkeypatch.setattr(aot, "unavailable_reason", lambda: None)
    monkeypatch.setattr(aot, "_binaries", {})
    monkeypatch.setenv("VLLM_HCU_USE_CUSTOM_OPS", "1")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    monkeypatch.delenv("TRITON_CACHE_DIR", raising=False)
    gfx.activate()
    assert registry.get("gfx936_fusions.bootstrap").status is runtime_state.PatchStatus.SKIPPED
    assert not aot._binaries and "TRITON_CACHE_DIR" not in os.environ
    assert not any(p.is_file() for p in (tmp_path / "vllm-hcu").rglob("*"))
    assert not (tmp_path / "outside").exists()


@pytest.mark.parametrize(("field", "value"), [
    ("target", None),
    pytest.param("target", {"arch": "gfx942"}, id="target-arch"),
    pytest.param("target", {"backend": "cuda"}, id="target-backend"),
    pytest.param("target", {"warp_size": 64.0}, id="target-float-warp-size"),
    pytest.param("target", {"extra": 0}, id="target-extra-field"),
    ("num_warps", None), ("num_warps", True), ("num_warps", 0),
    ("num_warps", 3), ("num_warps", 4.0),
    ("num_ctas", None), ("num_ctas", True), ("num_ctas", 0),
    ("shared", None), ("shared", False), ("shared", -1), ("shared", "0"), ("shared", 0.0),
    pytest.param("shared", 4096, id="unqualified-warps-shared-combination"),
    ("warp_size", 64.0), ("warp_size", 32),
    ("launch_cooperative_grid", 0),
    ("profile_scratch_size", -1), ("profile_scratch_align", 0),
    ("use_nvshmem", None), ("cluster_dims", 1),
    pytest.param("cluster_dims", [1, True, 1], id="cluster-dims-bool"),
    ("tmem_size", "0"), ("tensordesc_meta", 1),
    ("bad-key", 1), ("class", 1), ("_private", 1),
])
def test_invalid_metadata_skips_before_publication(monkeypatch, tmp_path, package, field, value):
    from vllm_hcu.gfx936_fusions import aot

    # Reuse the same ELF under a distinct cache key. A bad second entry
    # must also prevent publication of the valid first one.
    kernel, = package["kernels"]
    metadata = {**kernel["metadata"], "hash": "0" * 64}
    package["kernels"].append({**kernel, "metadata": metadata})
    if value is None:
        if field in metadata:
            del metadata[field]
        else:
            kernel["metadata"][field] = package["defaults"].pop(field)
    elif field == "target":
        metadata[field] = {**package["defaults"][field], **value}
    else:
        metadata[field] = value
    (aot._ASSETS / "manifest.json").write_text(json.dumps(package))
    _assert_package_skipped(monkeypatch, tmp_path)


def test_install_accepts_per_kernel_target(tmp_path, package):
    from vllm_hcu.gfx936_fusions import aot

    kernel, = package["kernels"]
    metadata = kernel["metadata"]
    metadata["target"] = package["defaults"].pop("target")
    (aot._ASSETS / "manifest.json").write_text(json.dumps(package))
    folder, = aot._install_assets(tmp_path).values()
    cached = json.loads((folder / f"{metadata['name']}.json").read_bytes())
    assert cached == {**package["defaults"], **metadata}


@pytest.mark.parametrize("field", ["name", "hash", "sha256", "launcher", "duplicate", "empty"])
def test_install_rejects_invalid_manifest(tmp_path, package, field):
    from vllm_hcu.gfx936_fusions import aot

    kernel, = package["kernels"]
    if field == "launcher":
        package["launchers"] = {"../outside": next(iter(package["launchers"].values()))}
    elif field == "duplicate":
        package["kernels"].append(kernel)
    elif field == "empty":
        package["kernels"].clear()
    elif field == "sha256":
        kernel[field] = "../outside"
    else:
        kernel["metadata"][field] = "../../../outside"
    (aot._ASSETS / "manifest.json").write_text(json.dumps(package))
    cache = tmp_path / "cache"
    cache.mkdir()
    with pytest.raises(aot.BinaryUnavailable):
        aot._install_assets(cache)
    assert not list(tmp_path.glob("outside*"))
    assert not list(cache.rglob("*.hsaco"))


@pytest.mark.parametrize("kind", ["kernel_dir", "launcher_dir", "binary"])
def test_install_rejects_cache_symlinks(tmp_path, package, kind):
    from vllm_hcu.gfx936_fusions import aot

    cache = tmp_path / "cache"
    cache.mkdir()
    folder, = aot._install_assets(cache).values()
    binary = next(folder.glob("*.hsaco"))
    target = {"kernel_dir": folder, "launcher_dir": cache / next(iter(package["launchers"])),
              "binary": binary}[kind]
    outside = tmp_path / "outside"
    target.rename(outside)
    try:
        target.symlink_to(outside, target_is_directory=outside.is_dir())
    except OSError as error:
        if getattr(error, "winerror", None) == 1314:
            pytest.skip("Creating symlinks requires Windows developer mode or a privilege")
        raise
    with pytest.raises((aot.BinaryUnavailable, OSError)):
        aot._install_assets(cache)


def test_concurrent_cold_install_and_warm_reuse(monkeypatch, tmp_path):
    from vllm_hcu.gfx936_fusions import aot

    writes = []
    replace = os.replace

    def counted(source, target):
        writes.append(target)
        replace(source, target)

    monkeypatch.setattr(os, "replace", counted)
    with ThreadPoolExecutor(max_workers=4) as pool:
        paths = list(pool.map(aot._install_assets, [tmp_path] * 4))
    assert paths == [aot._install_assets(tmp_path)] * 4
    assert len(writes) == len(set(writes)) == 2 * len(paths[0]) + 10


@pytest.mark.parametrize("failure", ["missing", "mismatch", "cache"])
def test_unavailable_runtime_skips_once_before_callbacks(monkeypatch, tmp_path, caplog, failure):
    from vllm_hcu import gfx936_fusions as gfx
    from vllm_hcu.gfx936_fusions import aot

    registry = runtime_state.PatchRegistry()
    monkeypatch.setattr(runtime_state, "PATCH_REGISTRY", registry)
    monkeypatch.setattr(gfx, "_register_callbacks", lambda: pytest.fail("registered callbacks"))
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

    monkeypatch.setattr(os, "confstr", lambda name: "glibc 2.34", raising=False)
    monkeypatch.setattr(aot, "version", lambda package: aot._TRITON_VERSION)
    monkeypatch.setattr(aot, "_binaries", {})
    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path))
    aot.install()
    expected = aot._binaries.copy()
    folder = next(iter(expected.values()))
    unrelated = folder.parent / "unrelated"
    unrelated.write_bytes(b"keep")
    binary = next(folder.glob("*.hsaco"))
    metadata = binary.with_suffix(".json")
    launcher = next(tmp_path.glob(f"*/{_LAUNCHER}"))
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
        assert list(pool.map(aot._install_assets, [tmp_path] * 4)) == [expected] * 4
    assert all(path.read_bytes() == data for path, data in files.items())
    assert unrelated.read_bytes() == b"keep"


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


@pytest.mark.parametrize("failure", ["mkdir", "assets", "callbacks", None])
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

    def install_assets(folder):
        assert os.environ.get("TRITON_CACHE_DIR") == setting
        assert folder == cache.resolve()
        if failure == "assets":
            raise OSError("full disk")
        return {"sample": folder}

    def register():
        assert os.environ["TRITON_CACHE_DIR"] == str(cache)
        if failure == "callbacks":
            raise RuntimeError("callback failed")

    monkeypatch.setattr(aot, "_install_assets", install_assets)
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
    if failure in ("mkdir", "assets"):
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
