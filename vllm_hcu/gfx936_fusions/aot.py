# SPDX-License-Identifier: Apache-2.0
"""Load packaged gfx936 binary specializations for the qualified Triton ABI."""

from __future__ import annotations

import base64
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import re
import tempfile


_ASSETS = Path(__file__).resolve().with_name("assets")
_LAUNCHER = "__triton_launcher.cpython-312-x86_64-linux-gnu.so"
_TRITON_VERSION = "3.6.0+dtk2610.torch2110.2611131915.g5b2482"
_binaries: dict[str, Path] = {}


class BinaryUnavailable(RuntimeError):
    """A call has no packaged binary for its exact specialization."""


def binary_kernel(source_key):
    """Bind a host argument declaration to its existing Triton cache identity."""
    def bind(declaration):
        # Bootstrap only validates and installs packaged files. Loading
        # the compiler here keeps its native dependencies out of plugin discovery.
        from ._triton import _BinaryKernel

        kernel = _BinaryKernel(declaration)
        kernel.hash = source_key
        return kernel

    return bind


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


def _asset(group: str, digest: str, suffix: str) -> bytes:
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise BinaryUnavailable("Invalid gfx936 asset digest")
    path = _ASSETS / group / f"{digest}{suffix}"
    data = path.read_bytes()
    if not data.startswith(b"\x7fELF") or hashlib.sha256(data).hexdigest() != digest:
        raise BinaryUnavailable(f"Invalid gfx936 binary: {path.name}")
    return data


def _install_assets(cache: Path) -> dict[str, Path]:
    """Validate packaged ELF objects before publishing any Triton cache entries."""
    raw = (_ASSETS / "manifest.json").read_bytes()
    release = cache / f".gfx936-fusions-{hashlib.sha256(raw).hexdigest()}"
    index = {}
    files = {}
    try:
        manifest = json.loads(raw)
        for entry in manifest["kernels"]:
            metadata = {**manifest["defaults"], **entry["metadata"]}
            name, digest = metadata["name"], metadata["hash"]
            if not re.fullmatch(r"_[a-z0-9_]+", name) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise BinaryUnavailable("Invalid gfx936 kernel metadata")
            # Triton spells the same compilation digest in hex in the JSON
            # and unpadded base32 in its cache directory.
            key = base64.b32encode(bytes.fromhex(digest)).decode("ascii").rstrip("=")
            if key in index:
                raise BinaryUnavailable(f"Duplicate gfx936 binary cache key {key}")
            folder = index[key] = release / key
            files[folder / f"{name}.hsaco"] = _asset("kernels", entry["sha256"], ".hsaco")
            files[folder / f"{name}.json"] = json.dumps(metadata).encode()
        for key, digest in manifest["launchers"].items():
            if not re.fullmatch(r"[A-Z2-7]{52}", key):
                raise BinaryUnavailable("Invalid gfx936 launcher cache key")
            files[cache / key / _LAUNCHER] = _asset("launchers", digest, ".so")
        if not index or not manifest["launchers"]:
            raise BinaryUnavailable("Incomplete gfx936 manifest")
    except (KeyError, TypeError, ValueError, AttributeError) as error:
        raise BinaryUnavailable("Malformed gfx936 manifest") from error

    # These files are also read by Triton outside the lock. Replace corrupt
    # or missing entries atomically and never follow links into another cache.
    with (cache / ".gfx936-fusions.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with tempfile.TemporaryDirectory(dir=cache) as temporary:
            for path, data in files.items():
                if path.parent.resolve() != path.parent or path.is_symlink():
                    raise BinaryUnavailable(f"Unexpected symlink in gfx936 cache: {path}")
                if path.is_file() and path.read_bytes() == data:
                    continue
                path.parent.mkdir(parents=True, exist_ok=True)
                staged = Path(temporary) / path.name
                staged.write_bytes(data)
                os.replace(staged, path)
    return index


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

    binaries = _install_assets(cache)
    # Triton sees the default only after all assets are ready. Never
    # redirect unrelated kernels to a failed or partially installed cache.
    published = None
    if not configured and os.environ.get("TRITON_CACHE_DIR") == configured:
        published = str(cache)
        os.environ["TRITON_CACHE_DIR"] = published
    _binaries.clear()
    _binaries.update(binaries)
    return published
