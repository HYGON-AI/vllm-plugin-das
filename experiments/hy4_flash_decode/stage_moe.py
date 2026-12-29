# SPDX-License-Identifier: Apache-2.0
"""Stage the measured gfx938 TP4 / TP2-DP2 N384 table on a separate copy."""

import hashlib
import shutil
import sys
from pathlib import Path

TABLE = "tuned_moe_c_w4a8_channel.csv"
TABLE_SHA = "d79775211bf6804c57eeb116afd9ef1f6e10d82f9c13a53db5a4e3f304ad8fa8"
AITER_SHA = "3102aefa0501e85c71b0449039808a959a302989d5e0e71ee9af18d5afd8bee6"
OWNER_SHA = "9d2b861644edebe305fdf9194a1746fc2c051e35726cc0e2ed05ca2a6b3329dd"
REL = "hcu_vllm_das/models/hy_v4_flash/aiter_w4a8_moe.py"


def verify(path, expected):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError(f"Requalify the shape-specific table for {path}")


def install():
    import aiter.fused_moe_c as moe

    root = Path(__file__).resolve().parent
    verify(root / TABLE, TABLE_SHA)
    verify(Path(moe.__file__), AITER_SHA)
    original = moe._find_closest_channelwise_config
    if getattr(original, "_hy4_n384", False):
        return

    def choose(
        E, N, dtype, is_bottom, K, top_k, num_cu, arch, config_root=None, indtype=None
    ):
        if (
            config_root is None
            and str(indtype) == "torch.bfloat16"
            and (E, N, dtype, K, top_k, num_cu, arch)
            == (512, 384, "int8_w4a8", 1536, 16, 64, "gfx938")
        ):
            config_root = str(root)
        return original(
            E, N, dtype, is_bottom, K, top_k, num_cu, arch, config_root, indtype
        )

    choose._hy4_n384 = True
    moe._find_closest_channelwise_config = choose
    print("HY4 gfx938/64CU AITER N384 staged", TABLE_SHA, flush=True)


def stage(src, dest):
    if dest.exists() or src.resolve() in dest.resolve().parents:
        raise ValueError("Use a fresh directory outside the source tree")
    table = Path(__file__).with_name(TABLE)
    verify(table, TABLE_SHA)
    verify(src / REL, OWNER_SHA)
    marker = "def _vendor_api():"
    code = (src / REL).read_text()
    if code.count(marker) != 1:
        raise RuntimeError("Unexpected AITER integration")
    code = code.replace(
        marker, marker + "\n    from .hy4_n384 import install\n    install()"
    )
    compile(code, REL, "exec")
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dest / REL).write_text(code)
    shutil.copyfile(table, (dest / REL).parent / TABLE)
    shutil.copyfile(__file__, (dest / REL).with_name("hy4_n384.py"))


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
