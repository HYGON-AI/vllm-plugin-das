# SPDX-License-Identifier: Apache-2.0
"""Load packaged gfx936 binary specializations for the qualified Triton ABI."""

from __future__ import annotations

import base64
from collections import defaultdict
import fcntl
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import keyword
import os
from pathlib import Path
import re
import tarfile
import tempfile
import zlib


_ASSETS = Path(__file__).resolve().with_name("assets")
_ARCHIVE_LIMIT = 2 * 1024 * 1024  # The uncompressed Triton bundle is under 1 MiB.
_LAUNCHER = "__triton_launcher.cpython-312-x86_64-linux-gnu.so"
_TRITON_VERSION = "3.6.0+dtk2610.torch2110.2611131915.g5b2482"
_TARGET = {"backend": "hip", "arch": "gfx936", "warp_size": 64}
# The bundled launchers only support this ABI.
_LAUNCH_ABI = {
    "warp_size": 64,
    "num_ctas": 1,
    "launch_cooperative_grid": False,
    "profile_scratch_size": 0,
    "profile_scratch_align": 1,
    "use_nvshmem": False,
}
# (warps, shared bytes) used by the packaged gfx936 specializations.
_LAUNCH_CONFIGS = {(1, 0), (2, 0), (4, 0), (8, 0), (4, 16), (2, 4096), (4, 8192)}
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


def _read_assets(targets: dict[str, list[Path]]) -> dict[Path, bytes]:
    """Read one bounded gzip stream. Only the manifest selects cache paths."""
    with (_ASSETS / "gfx936-triton.tgz").open("rb") as source:
        compressed = source.read(_ARCHIVE_LIMIT + 1)
    decoder = zlib.decompressobj(wbits=16 + zlib.MAX_WBITS)
    raw = decoder.decompress(compressed, _ARCHIVE_LIMIT + 1)
    if (len(compressed) > _ARCHIVE_LIMIT or len(raw) > _ARCHIVE_LIMIT
            or not decoder.eof or decoder.unused_data):
        raise BinaryUnavailable("Invalid or oversized gfx936 archive")

    # Parse one regular USTAR record per distinct ELF. Reject extension headers
    # before a general-purpose tar reader can follow links or expand metadata.
    files = {}
    block = tarfile.BLOCKSIZE
    offset = 0
    while targets:
        header = raw[offset:offset + block]
        if not header.startswith(tarfile.POSIX_MAGIC, 257):
            raise BinaryUnavailable("Expected a gfx936 USTAR header")
        member = tarfile.TarInfo.frombuf(header, "ascii", "strict")
        offset += block
        paths = targets.pop(member.name, None)
        if (not paths or member.type != tarfile.REGTYPE
                or not 0 < member.size <= len(raw) - offset):
            raise BinaryUnavailable("Unexpected or invalid gfx936 archive member")
        end = offset + member.size
        data = raw[offset:end]
        offset = end + (-member.size % block)
        if any(raw[end:offset]):
            raise BinaryUnavailable("Invalid gfx936 archive padding")
        digest = hashlib.sha256(data).hexdigest()
        if not data.startswith(b"\x7fELF") or member.name not in (
            f"kernels/{digest}.hsaco", f"launchers/{digest}.so"
        ):
            raise BinaryUnavailable("Invalid gfx936 binary")
        files.update(dict.fromkeys(paths, data))
    if len(raw) % block or len(raw) - offset < 2 * block or any(raw[offset:]):
        raise BinaryUnavailable("Incomplete or trailing gfx936 archive data")
    return files


def _validate_metadata(metadata: dict) -> None:
    """Check CompiledKernel and HCULauncher inputs without importing Triton."""
    # CompiledKernel converts the JSON object to a namedtuple.
    if any(not re.fullmatch(r"[a-zA-Z]\w*", k, re.ASCII) or keyword.iskeyword(k) for k in metadata):
        raise BinaryUnavailable("Invalid gfx936 metadata field name")
    target = metadata.get("target")
    if target != _TARGET or type(target["warp_size"]) is not int:
        raise BinaryUnavailable("Invalid gfx936 Triton target")
    for field, expected in _LAUNCH_ABI.items():
        value = metadata.get(field)
        if type(value) is not type(expected) or value != expected:
            raise BinaryUnavailable(f"Invalid gfx936 launch field: {field}")

    warps, shared = metadata.get("num_warps"), metadata.get("shared")
    if type(warps) is not int or type(shared) is not int or (warps, shared) not in _LAUNCH_CONFIGS:
        raise BinaryUnavailable("Invalid gfx936 num_warps or shared memory size")
    dims = metadata.get("cluster_dims", [1, 1, 1])
    if dims != [1, 1, 1] or any(type(dim) is not int for dim in dims):
        raise BinaryUnavailable("Invalid gfx936 cluster dimensions")
    if metadata.get("tmem_size") is not None or metadata.get("tensordesc_meta") not in (None, []):
        raise BinaryUnavailable("Unsupported gfx936 tensor memory or descriptor metadata")


def _install_assets(cache: Path) -> dict[str, Path]:
    """Validate packaged ELF objects before publishing any Triton cache entries."""
    raw = (_ASSETS / "manifest.json").read_bytes()
    release = cache / f".gfx936-fusions-{hashlib.sha256(raw).hexdigest()}"
    index = {}
    files = {}
    targets = defaultdict(list)
    try:
        manifest = json.loads(raw)
        for entry in manifest["kernels"]:
            metadata = {**manifest["defaults"], **entry["metadata"]}
            _validate_metadata(metadata)
            name, digest = metadata["name"], metadata["hash"]
            if not re.fullmatch(r"_[a-z0-9_]+", name) or not re.fullmatch(r"[0-9a-f]{64}", digest):
                raise BinaryUnavailable("Invalid gfx936 kernel metadata")
            # Triton spells the same compilation digest in hex in the JSON
            # and unpadded base32 in its cache directory.
            key = base64.b32encode(bytes.fromhex(digest)).decode("ascii").rstrip("=")
            if key in index:
                raise BinaryUnavailable(f"Duplicate gfx936 binary cache key {key}")
            folder = index[key] = release / key
            targets[f"kernels/{entry['sha256']}.hsaco"].append(folder / f"{name}.hsaco")
            files[folder / f"{name}.json"] = json.dumps(metadata).encode()
        for key, digest in manifest["launchers"].items():
            if not re.fullmatch(r"[A-Z2-7]{52}", key):
                raise BinaryUnavailable("Invalid gfx936 launcher cache key")
            targets[f"launchers/{digest}.so"].append(cache / key / _LAUNCHER)
        if not index or not manifest["launchers"]:
            raise BinaryUnavailable("Incomplete gfx936 manifest")
        files.update(_read_assets(targets))
    except (tarfile.TarError, zlib.error, EOFError) as error:
        raise BinaryUnavailable("Malformed gfx936 archive") from error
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
