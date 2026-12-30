# SPDX-License-Identifier: Apache-2.0
"""Build a separate two-replica TP2 candidate from the TP4 DFly3 baseline."""

import argparse
import shutil
from pathlib import Path

from stage_moe import TABLE, verify
from stage_small import BASE, DIGESTS, FILES, table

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
    data = table(768)
    # Keep DP-aware route and quantization guards. DP replicas each shard
    # intermediate width 1536 over two ranks, not all four devices.
    edits = {
        NEW: (root / OLD)
        .read_text()
        .replace(FILES[TABLE], DIGESTS[768])
        .replace("(512, 384,", "(512, 768,")
        .replace("hy4_n384", "hy4_n768")
        .replace("N384", "N768")
        .replace("TP4 / TP2-DP2", "TP2"),
        AIT: (root / AIT)
        .read_text()
        .replace("from .hy4_n384 import install", "from .hy4_n768 import install"),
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
    (out / OLD).unlink()
    for k, s in edits.items():
        (out / k).write_text(s)
    shutil.copyfile(data, out / TABLE)
    verify(out / TABLE, DIGESTS[768])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
