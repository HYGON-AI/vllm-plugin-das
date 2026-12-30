# SPDX-License-Identifier: Apache-2.0
"""Build platform-specific HIP libraries without importing Torch or using a GPU."""

import os
import shutil
import subprocess
from pathlib import Path

from setuptools import Extension, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_ext import build_ext

HIPCC = os.environ.get("HIPCC", "hipcc")
CSRC = "src/hcu_vllm_das/csrc"
GFX938 = "--offload-arch=gfx938"


def supports_gfx938():
    if not shutil.which(HIPCC):
        return False
    probe = subprocess.run(
        [HIPCC, "-x", "hip", GFX938, "-fsyntax-only", "-"],
        input=b"", capture_output=True,
    )
    return probe.returncode == 0


class BuildHIP(build_ext):
    def get_ext_filename(self, fullname):
        # ctypes loads a C ABI library, not a CPython extension.
        return os.path.join(*fullname.split(".")) + ".so"

    def build_extension(self, ext):
        output = Path(self.get_ext_fullpath(ext.name))
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [HIPCC, "-O3", "-std=c++17", "-ffp-contract=off", "-fno-fast-math",
             GFX938, "-shared", "-fPIC", *ext.extra_compile_args, *ext.sources, "-o", str(output)],
            check=True,
        )


class PlatformWheel(bdist_wheel):
    def finalize_options(self):
        super().finalize_options()
        self.root_is_pure = False

    def get_tag(self):
        return "py3", "none", super().get_tag()[2]


commands = {}
extensions = []
if supports_gfx938():
    extensions.append(Extension(
        "hcu_vllm_das.parallel.glm54_decode.glm54_decode_fp8",
        sources=[f"{CSRC}/glm54_decode_fp8.hip"],
        depends=[f"{CSRC}/glm54_decode.hip"],
    ))
    for op in ("hs_exact", "hs_dsa10", "hsread", "words", "fence"):
        extensions.append(Extension(
            f"hcu_vllm_das.parallel.glm54_decode.lib{op}",
            sources=[f"{CSRC}/glm54_{op}.hip"],
            extra_compile_args=[] if op == "hs_exact" else ["-ffp-contract=on"],
        ))
    # Keep the DSO name distinct from the Python wrapper (glm54_c4.py).
    extensions.append(Extension(
        "hcu_vllm_das.parallel._glm54_c4",
        sources=[f"{CSRC}/glm54_c4.hip"],
    ))
    for width in (4, 8, 12, 16):
        extensions.append(Extension(
            f"hcu_vllm_das.parallel.glm54_decode.ep{width}",
            sources=[f"{CSRC}/glm54_ep_ipc.hip"],
            extra_compile_args=[f"-DGLM54_EP_ROWS={width}", "-mcode-object-version=5"],
        ))
    commands.update(build_ext=BuildHIP, bdist_wheel=PlatformWheel)
elif os.environ.get("HCU_REQUIRE_GLM54_GFX938", "1") != "0":
    raise RuntimeError(
        "GLM54 C4, FP8 Decode and IPC require a gfx938-capable HIP compiler. "
        f"Check HIPCC={HIPCC!r} and DTK 26.10."
    )

if os.environ.get("HCU_BUILD_QWEN4_GFX936") == "1":
    from setuptools.command.install_lib import install_lib

    class BuildPlugin(install_lib):
        def run(self):
            super().run()
            dest = Path(self.install_dir) / "hcu_vllm_das" / "_gfx936"
            dest.mkdir(parents=True, exist_ok=True)
            source = Path("src/hcu_vllm_das/csrc/qwen4_gdn_replay.hip")
            subprocess.run(
                [
                    os.environ.get("HIPCC", "hipcc"),
                    "-x",
                    "hip",
                    "--offload-arch=gfx936",
                    "-O3",
                    "-std=c++17",
                    "-fPIC",
                    "-shared",
                    str(source),
                    "-o",
                    str(dest / "libqwen4_gdn_replay.so"),
                ],
                check=True,
            )

    commands.update(install_lib=BuildPlugin, bdist_wheel=PlatformWheel)

setup(cmdclass=commands, ext_modules=extensions)
