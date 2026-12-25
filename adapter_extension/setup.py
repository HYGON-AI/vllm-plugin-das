"""Build the optional DTK 2610 gfx936 payload only on the wheel builder."""
import os
import runpy
import subprocess
from pathlib import Path

from setuptools import setup

if os.environ.get("HCU_BUILD_QWEN4_GFX936") == "1":
    from setuptools.command.bdist_wheel import bdist_wheel
    from setuptools.command.install_lib import install_lib

    class BuildPlugin(install_lib):
        def run(self):
            super().run()
            build = runpy.run_path("src/hcu_vllm_das/build_qwen4_gfx936.py")["build_library"]
            dest = Path(self.install_dir) / "hcu_vllm_das" / "_gfx936"
            for name in ("fast_metadata", "skinny_lm_head", "gdn_conv_ssm_mtp_nt"):
                build(name, dest / f"lib{name}_v1.so")
            subprocess.run([
                "bash", "src/hcu_vllm_das/csrc/ipc_agrs/build.sh",
                str(dest / "libipc_agrs_v1.so"),
            ], check=True)

    class PlatformWheel(bdist_wheel):
        def finalize_options(self):
            super().finalize_options()
            self.root_is_pure = False

        def get_tag(self):
            return "py3", "none", super().get_tag()[2]

    setup(cmdclass={"install_lib": BuildPlugin, "bdist_wheel": PlatformWheel})
else:
    setup()
