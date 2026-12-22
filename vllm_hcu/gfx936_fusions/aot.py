# SPDX-License-Identifier: Apache-2.0
"""Load packaged gfx936 binary specializations for the qualified Triton ABI."""

from __future__ import annotations

import fcntl
from importlib.metadata import version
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


def _unpack(archive: Path, cache: Path) -> Path:
    release = sha256_file(archive)
    release_dir = cache / f".gfx936-fusions-{release}"
    with release_dir.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not release_dir.is_dir():
            with tempfile.TemporaryDirectory(dir=cache) as temporary:
                unpacked = Path(temporary) / "payload"
                with tarfile.open(archive) as source:
                    source.extractall(unpacked, filter="data")
                for launcher in (unpacked / "launchers").glob("*/*.so"):
                    destination = cache / launcher.parent.name / launcher.name
                    destination.parent.mkdir(exist_ok=True)
                    os.replace(launcher, destination)
                unpacked.rename(release_dir)
    return release_dir / "kernels"


def install() -> None:
    if version("triton") != _TRITON_VERSION:
        raise RuntimeError(f"The gfx936 fusion binaries require Triton {_TRITON_VERSION}")
    default_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    default_cache /= "vllm-hcu/gfx936-fusions"
    cache = Path(os.environ.setdefault("TRITON_CACHE_DIR", str(default_cache))).resolve()
    cache.mkdir(parents=True, exist_ok=True)

    binaries = {}
    for archive in sorted(_ASSETS.glob("gfx936-*.tar.gz")):
        for folder in _unpack(archive, cache).iterdir():
            if folder.name in binaries:
                raise RuntimeError(f"Duplicate gfx936 binary cache key {folder.name}")
            binaries[folder.name] = folder
    if not binaries:
        raise RuntimeError("The gfx936 fusion packages are missing")
    _binaries.update(binaries)
