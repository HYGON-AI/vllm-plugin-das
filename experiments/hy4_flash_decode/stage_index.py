# SPDX-License-Identifier: Apache-2.0
"""Stage the same three runtime scalar kernels used for the HY4 Flash P adapter."""

import importlib.util
import sys
from pathlib import Path


def stage(script, dest):
    if (dest / "hcu_adapter").exists() or not (dest / "hcu_vllm_das").is_dir():
        raise ValueError("Use an isolated plugin tree without an adapter")
    installed = importlib.util.find_spec("hcu_adapter")
    if not installed or not installed.origin:
        raise RuntimeError("Run with the original adapter installed and no overlay")
    spec = importlib.util.spec_from_file_location("prepare_dynamic_indexpool", script)
    impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(impl)
    impl.build_overlay(Path(installed.origin).parent, dest)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
