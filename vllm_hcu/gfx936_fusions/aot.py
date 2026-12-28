# SPDX-License-Identifier: Apache-2.0
"""Load packaged gfx936 binary specializations for the qualified Triton ABI."""

from __future__ import annotations

import fcntl
from importlib.metadata import PackageNotFoundError, version
import inspect
import os
from pathlib import Path
import tarfile
import tempfile

from ._hash import sha256_file


_ASSETS = Path(__file__).resolve().with_name("assets")
_TRITON_VERSION = "3.6.0+dtk2610.torch2110.2611131915.g5b2482"
_binaries: dict[str, Path] = {}


class BinaryUnavailable(RuntimeError):
    """A call has no packaged binary for its exact specialization."""


def binary_kernel(source_key):
    """Bind a host argument declaration to its existing Triton cache identity."""
    def bind(declaration):
        # Bootstrap only validates the distribution and unpacks files. Loading
        # the compiler here keeps its native dependencies out of plugin discovery.
        from ._triton import _BinaryKernel

        kernel = _BinaryKernel(declaration)
        kernel.hash = source_key
        return kernel

    return bind


def supports_safe_extraction() -> bool:
    # Security fixes are backported independently of the Python minor version.
    if not callable(getattr(tarfile, "data_filter", None)):
        return False
    try:
        param = inspect.signature(tarfile.TarFile.extractall).parameters.get("filter")
    except (TypeError, ValueError):
        return False
    return param is not None and param.kind in (
        inspect.Parameter.KEYWORD_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD
    )


def _launcher_glibc() -> tuple[int, int] | None:
    # The shipped Triton launchers reference versioned GLIBC_2.34 symbols.
    # Query the running process, not the host distribution or kernel release.
    try:
        libc = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        return None
    if not libc or not libc.startswith("glibc "):
        return None
    parts = libc.removeprefix("glibc ").split(".")
    if len(parts) < 2 or not all(part.isdecimal() for part in parts):
        return None
    return int(parts[0]), int(parts[1])


def unavailable_reason() -> str | None:
    if not supports_safe_extraction():
        return "upgrade Python to a build with tarfile's data filter"
    try:
        installed = version("triton")
    except PackageNotFoundError:
        installed = "not installed"
    if installed != _TRITON_VERSION:
        return f"expected Triton {_TRITON_VERSION}, found {installed}"
    glibc = _launcher_glibc()
    if glibc is None or glibc < (2, 34):
        found = "unknown" if glibc is None else f"{glibc[0]}.{glibc[1]}"
        return f"packaged Triton launchers require glibc >= 2.34, found {found}"
    return None


def _matches_asset(source: tarfile.TarFile, member: tarfile.TarInfo, target: Path) -> bool:
    if target.is_symlink() or not target.is_file():
        return False
    try:
        with target.open("rb") as cached, source.extractfile(member) as packaged:
            while chunk := packaged.read(64 * 1024):
                if cached.read(len(chunk)) != chunk:
                    return False
            return not cached.read(1)
    except FileNotFoundError:
        return False


def _unpack(archive: Path, cache: Path, *, index: dict[str, Path] | None = None) -> Path:
    if not supports_safe_extraction():
        raise BinaryUnavailable("gfx936 archives require tarfile's data filter")
    cache = cache.resolve()
    release_dir = cache / f".gfx936-fusions-{sha256_file(archive)}"
    kernels = release_dir / "kernels"
    with release_dir.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # The archive is the manifest. Never infer a valid key from a cache
        # directory alone, including when a previous process was interrupted.
        with tarfile.open(archive) as source:
            repairs = {}
            binaries, metadata = set(), set()
            for member in source:
                if member.isdir():
                    continue
                path = Path(member.name)
                if (not member.isfile() or path.is_absolute() or ".." in path.parts
                        or len(path.parts) != 3):
                    raise tarfile.FilterError(f"Invalid gfx936 archive member: {member.name}")
                group, key, name = path.parts
                if group == "kernels" and path.suffix in (".json", ".hsaco"):
                    (metadata if path.suffix == ".json" else binaries).add((key, path.stem))
                    target = kernels / key / name
                elif group == "launchers" and path.suffix == ".so":
                    target = cache / key / name
                else:
                    raise tarfile.FilterError(f"Unexpected gfx936 asset: {member.name}")
                if target.parent.resolve() != target.parent:
                    raise BinaryUnavailable(f"Unexpected symlink in gfx936 cache: {target.parent}")
                if not _matches_asset(source, member, target):
                    repairs[path] = target
            if not binaries or binaries != metadata:
                raise BinaryUnavailable(f"Incomplete gfx936 archive: {archive.name}")
            if repairs:
                with tempfile.TemporaryDirectory(dir=cache) as temporary:
                    source.extractall(temporary, filter="data")
                    for path, target in repairs.items():
                        target.parent.mkdir(parents=True, exist_ok=True)
                        os.replace(Path(temporary) / path, target)
        if index is not None:
            for key, _ in binaries:
                if key in index:
                    raise RuntimeError(f"Duplicate gfx936 binary cache key {key}")
                index[key] = kernels / key
    return kernels


def install() -> str | None:
    """Return a cache setting owned by this installation, if any."""
    reason = unavailable_reason()
    if reason:
        raise BinaryUnavailable(reason)
    configured = os.environ.get("TRITON_CACHE_DIR")
    # Path("") resolves to the worker's current directory, which may be
    # read-only or shared with unrelated jobs.
    if not configured:
        root = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        cache = (Path(root) / "vllm-hcu/gfx936-fusions").resolve()
    else:
        cache = Path(configured).resolve()
    cache.mkdir(parents=True, exist_ok=True)

    binaries = {}
    for archive in sorted(_ASSETS.glob("gfx936-*.tar.gz")):
        _unpack(archive, cache, index=binaries)
    if not binaries:
        raise BinaryUnavailable("The gfx936 fusion packages are missing")
    # Triton sees the default only after every archive is ready. Never
    # redirect unrelated kernels to a failed or partially unpacked cache.
    published = None
    if not configured and os.environ.get("TRITON_CACHE_DIR") == configured:
        published = str(cache)
        os.environ["TRITON_CACHE_DIR"] = published
    _binaries.clear()
    _binaries.update(binaries)
    return published
