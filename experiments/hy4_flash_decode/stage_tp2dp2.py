# SPDX-License-Identifier: Apache-2.0
"""Build a separate TP2 DP2 (ETP4) candidate from the TP4 DFly3 baseline."""

import argparse
import shutil
from pathlib import Path

from stage_moe import TABLE, verify
from stage_small import BASE, FILES

IHC = "flash_ihc_backend.py"
AIT = "aiter_w4a8_moe.py"
OLD = "hy4_n384.py"
NEW = "hy4_n768.py"
PINS = {
    IHC: "0ffaa509cf57990a97d016fa475f38d356c6ea9f85d5b459be93d396241b38f3",
    **{k: FILES[k] for k in (AIT, OLD, TABLE)},
}


def stage(src, dst):
    src = src.resolve(strict=True)
    if dst.exists() or dst.is_symlink() or src in dst.resolve().parents:
        raise ValueError("Use a fresh external destination")
    root = src / BASE
    for k, d in PINS.items():
        p = root / k
        if p.resolve() != p:
            raise ValueError(p)
        verify(p, d)
    if (root / NEW).exists() or (root / NEW).is_symlink():
        raise ValueError(NEW)
    # vLLM FusedMoEParallelConfig.flatten_tp_across_dp_and_pcp uses all
    # four ranks here. Preserve the original N=1536/(2*2) selector and CSV.
    edits = {
        IHC: (root / IHC)
        .read_text()
        .replace("(4, 1, 1, 1, 1)", "(2, 2, 1, 1, 1)")
        .replace("TP4", "TP2 DP2"),
    }
    for k, s in edits.items():
        compile(s, k, "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    out = dst / BASE
    for k, s in edits.items():
        (out / k).write_text(s)
    for k in (AIT, OLD, TABLE):
        verify(out / k, PINS[k])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
