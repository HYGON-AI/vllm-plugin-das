# SPDX-License-Identifier: Apache-2.0
"""Load packaged gfx936 binary specializations for the qualified Triton ABI."""

from __future__ import annotations

import base64
import fcntl
import hashlib
from importlib.metadata import version
import os
from pathlib import Path
import tarfile
import tempfile

from triton.compiler.compiler import (
    CompiledKernel,
    get_cache_invalidating_env_vars,
    get_cache_key,
)
from triton.runtime.jit import JITFunction


_ASSETS = Path(__file__).resolve().with_name("assets")
_TRITON_VERSION = "3.6.0+dtk2610.torch2110.2611131915.g5b2482"
_binaries: dict[str, Path] = {}


class BinaryUnavailable(RuntimeError):
    """A call has no packaged binary for its exact specialization."""


class _BinaryKernel(JITFunction):
    def _do_compile(self, key, signature, device, constexprs, options, attrs, warmup):
        kernel_cache, _, _, backend, _ = self.device_caches[device]
        source = self.ASTSource(self, signature, constexprs, attrs)
        env = get_cache_invalidating_env_vars()
        options = backend.parse_options(options.__dict__)
        digest = hashlib.sha256(get_cache_key(source, backend, options, env).encode())
        cache_key = base64.b32encode(digest.digest()).decode().rstrip("=")
        folder = _binaries.get(cache_key)
        if folder is None:
            raise BinaryUnavailable(source.name)
        metadata = f"{source.name}.json"
        binary = f"{source.name}.hsaco"
        kernel = CompiledKernel(source, {metadata: str(folder / metadata),
                                         binary: str(folder / binary)}, digest.hexdigest())
        kernel_cache[key] = kernel
        return kernel


def binary_kernel(source_key):
    """Bind a host argument declaration to its existing Triton cache identity."""
    def bind(declaration):
        kernel = _BinaryKernel(declaration)
        kernel.hash = source_key
        return kernel

    return bind


def _unpack(archive: Path, cache: Path) -> Path:
    with archive.open("rb") as stream:
        release = hashlib.file_digest(stream, "sha256").hexdigest()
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
