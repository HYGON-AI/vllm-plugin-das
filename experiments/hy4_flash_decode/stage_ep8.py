# SPDX-License-Identifier: Apache-2.0
"""Isolate the supernode TP2/4 DP2 EP4/8 LL trial from the gfx936 source."""

import hashlib
import shutil
import sys
from pathlib import Path

REL = "hcu_vllm_das/models/hy_v4_flash/deepep1536_w4a8_moe.py"
PIN = "04fa3284b68ab73c7581584044873d327070b35542339496bf0cadfffa8f68f4"
GUARD = """        if (props.gcnArchName.split(':')[0], props.multi_processor_count) != ('gfx936', 80):
            raise ValueError('Flash native1536 LL is currently scoped to gfx936/80CU')"""
TRIAL = """        # Same local W4A8 geometry as the supernode native1536 LL adapter.
        # Keep the dense draft outside the target's EP group.
        if ((props.gcnArchName.split(':')[0], props.multi_processor_count) != ('gfx938', 64)
                or (self._ranks, self._local) not in ((4, 128), (8, 64)) or self._capacity not in (64, 384)
                or self.moe.moe_parallel_config.dp_size != 2
                or self._buffer.group.size() != self._ranks
                or self._buffer.runtime.get_num_rdma_ranks() != 1):
            raise ValueError('Expected local gfx938/64CU TP2/4 DP2 EP4/8 Flash LL trial')"""


def stage(src, dest):
    if dest.exists() or src.resolve() in dest.resolve().parents:
        raise ValueError("Use a fresh directory outside the source tree")
    path = src / REL
    if hashlib.sha256(path.read_bytes()).hexdigest() != PIN:
        raise RuntimeError("Review LL owner revision")
    code = path.read_text()
    if code.count(GUARD) != 1:
        raise RuntimeError("Check architecture selection")
    code = code.replace(GUARD, TRIAL)
    compile(code, REL, "exec")
    shutil.copytree(src, dest, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    (dest / REL).write_text(code)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
