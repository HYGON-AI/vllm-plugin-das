# SPDX-License-Identifier: Apache-2.0
"""Opt-in Qwen3-VL launcher. Prepare the private DTK table before importing vLLM."""

import hashlib
import logging
import os
import sys
import tempfile
from array import array
from pathlib import Path

from .qwen3_vl_solutions import SOLUTIONS

_LIBRARY = Path("/opt/dtk/lib/rocblas/library_gpu8")
_KERNEL = "Kernels.so-000-gfx946.hsaco"
_KERNEL_SHA256 = "2fb68dd78e75775145d99d7bcd91457e6f687f9965542004b9d0ef41be25ef3c"
_PATH = "ROCBLAS_TENSILE_LIBPATH"
_DATA = "GemmGenerality_AI_MLS.dat"
_NAMES = "GemmGenerality_SolutionName_AI_MLS.txt"
# This is a version-specific format. Reject unknown inputs and unexpected output.
_PROFILES = {
    # DTK 27.04, 20261214-0613
    (
        "1ea118843865ce8d667b6eb86f8fe378a7823ebf8dd8f23d733231d2b8a4847d",
        "0026b5c2a93f99c6336d04a94649e9c24cf7168d969c1c785243d9791ee030e8",
    ): (
        "1dbfb8fed956bc9789459d77ab17f13fb4c6ac3a1d7403027706db333303bdd1",
        "72435a87ba10c0d6f351dbeb15a2a6ee7b6c4d93e43fed245241122aa1029fc1",
    ),
    # DTK 27.04, 20261217-1011
    (
        "206714ca6f4007213b2a24e04a82fcf3b202ccd2af6bed82b485a6214e27d2dd",
        "4a63a8ede7009007d6d4697757ccc863d9607589ceb4d38ba715ee680df9480a",
    ): (
        "ae9b56006113b167afcd9e2e9d9bb579eb98833ebad6b8635954c1cdbf1e2e7e",
        "de7f1b28d57bf5316dbdb0bc7bdaa525e5c3713ebe9692b1924e736e828f2754",
    ),
}


def _select(data: bytes, names: bytes) -> tuple[bytes, bytes]:
    """Rebuild just the BF16 NN section in DTK's first-use solution order."""
    table = array("i")
    table.frombytes(data)
    kernels = names.decode("ascii").splitlines()
    pos = first = 0
    # Each section stores its header, (M,K) pairs, N values and solution IDs.
    # In this build the first two sections are HPA NN and TN.
    for _ in range(2):
        size, count, pairs, cols = table[pos : pos + 4]
        pos += 4 + 2 * pairs + cols + size
        first += count

    size, count, pairs, cols = table[pos : pos + 4]
    start = pos + 4
    end = start + 2 * pairs
    mk = list(zip(table[start:end:2], table[start + 1 : end : 2]))
    ns = table[end : end + cols]
    start = end + cols
    choices = [kernels[first + i] for i in table[start : start + size]]
    for m, k, rows, solution in SOLUTIONS:
        offset = mk.index((m, k)) * cols
        for n in rows:
            choices[offset + ns.index(n)] = solution

    unique = dict.fromkeys(choices)
    indices = {name: i for i, name in enumerate(unique)}
    kernels[first : first + count] = unique
    table[pos + 1] = len(unique)
    table[start : start + size] = array("i", map(indices.__getitem__, choices))
    return table.tobytes(), ("\n".join(kernels) + "\n").encode("ascii")


def _hashes(data: bytes, names: bytes) -> tuple[str, str]:
    return hashlib.sha256(data).hexdigest(), hashlib.sha256(names).hexdigest()


def _prepare(source: Path, dest: Path) -> bool:
    if sys.byteorder != "little" or array("i").itemsize != 4:
        return False
    try:
        with (source / _KERNEL).open("rb") as kernel:
            digest = hashlib.sha256()
            while chunk := kernel.read(1024 * 1024):
                digest.update(chunk)
            if digest.hexdigest() != _KERNEL_SHA256:
                return False
        data = (source / _DATA).read_bytes()
        names = (source / _NAMES).read_bytes()
    except OSError:
        return False
    expected = _PROFILES.get(_hashes(data, names))
    if expected is None:
        return False

    data, names = _select(data, names)
    if _hashes(data, names) != expected:
        raise RuntimeError("Unexpected Qwen3-VL rocBLAS selection table")
    (dest / _DATA).write_bytes(data)
    (dest / _NAMES).write_bytes(names)
    for path in source.iterdir():
        if path.name not in (_DATA, _NAMES):
            (dest / path.name).symlink_to(path)
    return True


def _run_vllm():
    from vllm.entrypoints.cli.main import main as vllm_main

    return vllm_main()


def main():
    # Preserve user overrides. Workers inherit the path for the server lifetime.
    if _PATH in os.environ or sys.argv[1:2] != ["serve"]:
        return _run_vllm()
    with tempfile.TemporaryDirectory(prefix="vllm-hcu-") as private:
        if not _prepare(_LIBRARY, Path(private)):
            logging.getLogger(__name__).warning(
                "Unrecognized gfx946 rocBLAS profile, keeping system defaults"
            )
            return _run_vllm()
        os.environ[_PATH] = private
        try:
            return _run_vllm()
        finally:
            os.environ.pop(_PATH, None)
