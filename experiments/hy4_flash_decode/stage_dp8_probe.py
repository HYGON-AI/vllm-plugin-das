# SPDX-License-Identifier: Apache-2.0
"""Split the DP8 native LL diagnostics without modifying values or masks."""
import hashlib
import shutil
import sys
from pathlib import Path

FILE = Path("hcu_vllm_das/models/hy_v4_flash/deepep1536_w4a8_moe.py")
PIN = "a3f519d18fbdfa06ff535affb0aad1a9f9f1b9e87ebe3ee54a758166ee63fb00"
OLD = """torch._assert_async(torch.isfinite(values).all() & torch.isfinite(weights).all(),
                                'Flash LL input or router weights are nonfinite')"""
NEW = """torch._assert_async(torch.isfinite(values).all(), 'Flash LL activation nonfinite')
            torch._assert_async(torch.isfinite(weights).all(), 'Flash LL router nonfinite')"""


def stage(src, dst):
    data = (src / FILE).read_bytes()
    if hashlib.sha256(data).hexdigest() != PIN or data.decode().count(OLD) != 1:
        raise ValueError("Unexpected DP8 prepare implementation")
    code = data.decode().replace(OLD, NEW)
    compile(code, str(FILE), "exec")
    if (src / FILE).is_symlink() or (src / FILE).resolve() != src.resolve() / FILE:
        raise ValueError("Refuse linked implementation")
    shutil.copytree(src, dst, symlinks=True)
    (dst / FILE).write_text(code)


if __name__ == "__main__":
    stage(Path(sys.argv[1]), Path(sys.argv[2]))
