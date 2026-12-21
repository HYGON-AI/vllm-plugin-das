# SPDX-License-Identifier: Apache-2.0
"""Build the optional DTK 2610 gfx936 payload only on the wheel builder."""

import os
import subprocess
from pathlib import Path

from setuptools import setup

if os.environ.get("HCU_BUILD_QWEN4_GFX936") == "1":
    from setuptools.command.bdist_wheel import bdist_wheel
    from setuptools.command.install_lib import install_lib

    class BuildPlugin(install_lib):
        def run(self):
            super().run()
            dest = Path(self.install_dir) / "hcu_vllm_das" / "_gfx936"
            dest.mkdir(parents=True, exist_ok=True)
            source = Path(
                "src/hcu_vllm_das/csrc/gdn_conv_ssm_mtp_decode/gdn_conv_ssm_mtp_nt.hip"
            )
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
                    str(dest / "libgdn_conv_ssm_mtp_nt_v1.so"),
                ],
                check=True,
            )

    class PlatformWheel(bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            return "py3", "none", super().get_tag()[2]

    setup(cmdclass={"install_lib": BuildPlugin, "bdist_wheel": PlatformWheel})
else:
    setup()
