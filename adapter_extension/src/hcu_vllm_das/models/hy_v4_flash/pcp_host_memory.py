# SPDX-License-Identifier: Apache-2.0
"""Bounded CPython arena reuse in a HY4 Flash worker."""

from functools import cache
import logging
from pathlib import Path
import sys

_LOG = logging.getLogger(__name__)


def _supported():
    return (
        sys.implementation.name == "cpython" and sys.version_info[:2] == (3, 12)
        and sys.platform == "linux" and sys.maxsize > 2**32
        and not hasattr(sys, "gettotalrefcount")
    )


@cache
def _arena():
    # Keep the wheel pure Python. Build once at worker startup in a private
    # directory, never in a request, the installed package or a shared cache.
    import importlib.util
    import shlex
    import subprocess
    import sysconfig
    import tempfile

    source = Path(__file__).resolve().parents[2] / "csrc/hy4_pcp_arena.c"
    name = "_hy4_pcp_arena"
    # A network-backed temp directory may retain a mapped .so until process
    # exit (EBUSY or ENOTEMPTY). Only cleanup is best-effort. A failed build
    # or import must still propagate to configure_worker().
    with tempfile.TemporaryDirectory(
        prefix="hy4-pcp-", ignore_cleanup_errors=True,
    ) as directory:
        target = Path(directory) / (name + sysconfig.get_config_var("EXT_SUFFIX"))
        cc = shlex.split(sysconfig.get_config_var("CC") or "cc")
        subprocess.run(
            [*cc, "-shared", "-fPIC", "-O2", "-std=c11",
             "-I" + sysconfig.get_path("include"), str(source), "-o", str(target)],
            check=True, capture_output=True, timeout=30,
        )
        spec = importlib.util.spec_from_file_location(name, target)
        if spec is None or spec.loader is None:
            raise ImportError("cannot load the PCP arena helper")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module


def configure_worker():
    """Install bounded reuse in this worker, independently of parallelism."""
    if not _supported():
        return False
    import subprocess

    try:
        helper = _arena()
        helper.enable(True)
    except (ImportError, OSError, RuntimeError, subprocess.SubprocessError) as exc:
        _LOG.warning("Skipping HY4 arena reuse (%s): %s", type(exc).__name__, exc)
        return False
    _LOG.info("HY4 worker arena reuse enabled")
    return True
