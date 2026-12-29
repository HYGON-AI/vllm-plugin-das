# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 Hygon Information Technology Co., Ltd.
"""Test private HIP sidecars using a simulated compiler and a real wheel build."""

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = "vllm_hcu/model_executor/layers/shaobo_qwen35/tuned"


def test_shaobo_wheel_isolation(tmp_path):
    shutil.copyfile(ROOT / "setup.py", tmp_path / "setup.py")
    shutil.copytree(
        ROOT / "vllm_hcu",
        tmp_path / "vllm_hcu",
        ignore=shutil.ignore_patterns("*.so", "__pycache__"),
    )
    # Avoid importing device libraries or changing the real project's build tree.
    torch = tmp_path / "torch"
    (torch / "utils").mkdir(parents=True)
    (torch / "__init__.py").touch()
    (torch / "utils/__init__.py").touch()
    (torch / "utils/cpp_extension.py").write_text(
        """
from setuptools import Extension
from setuptools.command.build_ext import build_ext
from pathlib import Path
COMMON_HIP_FLAGS = []
_run_ninja_build = None
def CUDAExtension(name, sources, **kwargs):
    return Extension(name, sources)
class BuildExtension(build_ext):
    @classmethod
    def with_options(cls, **kwargs):
        return cls
    def build_extension(self, ext):
        out = Path(self.get_ext_fullpath(ext.name))
        out.parent.mkdir(exist_ok=True, parents=True)
        out.write_bytes(b"torch-extension")
"""
    )
    driver = tmp_path / "dtk/bin/hipcc"
    driver.parent.mkdir(parents=True)
    driver.write_text("""#!/bin/sh
set -eu
echo "$@" >> invocations
while [ "$1" != "-o" ]; do shift; done
echo mock > "$2"
""")
    driver.chmod(0o755)
    for idx, enabled in enumerate((False, True, False)):
        dist = tmp_path / f"dist-{idx}"
        env = dict(
            os.environ,
            ROCM_PATH=str(tmp_path / "dtk"),
            ADD_GIT_VERSION="0",
            VLLM_HCU_BUILD_SHAOBO_QWEN35_FP8=str(int(enabled)),
        )
        subprocess.run(
            [sys.executable, "setup.py", "bdist_wheel", "-d", str(dist)],
            cwd=tmp_path,
            env=env,
            check=True,
            timeout=90,
        )
        (wheel,) = dist.glob("*.whl")
        with zipfile.ZipFile(wheel) as z:
            names = set(z.namelist())
            libs = {
                n for n in names if n.startswith(PACKAGE + "/") and n.endswith(".so")
            }
            assert libs == (
                {PACKAGE + "/engine.so", PACKAGE + "/grid.so"} if enabled else set()
            )
            assert PACKAGE + "/runtime.py" in names
            assert "vllm_hcu/csrc/shaobo_qwen35/q4.h" in names
            assert any(
                n.startswith("vllm_hcu/hcu_ops.") and n.endswith(".so") for n in names
            )
    engine, grid = (tmp_path / "invocations").read_text().splitlines()
    assert "engine.cpp" in engine and "state.cpp" in engine and "-lhipblaslt" in engine
    assert "grid.cpp" in grid and "-lhipblaslt" not in grid
    assert all("--offload-arch=gfx946" in line for line in (engine, grid))
