# SPDX-License-Identifier: Apache-2.0
"""Stage HY4 IndexPool write fusion for the isolated TP4 DFly3 rotation trial."""

import argparse
import hashlib
import shutil
from pathlib import Path

from stage_ihc import ROOT, check
from stage_score_bank import once

PINS = {
    "indexpool_ops.py": "ef3cebf4198759ccee0e7db7b2a124a71942e0bc4924504f602f8e3fb7204cf5",
    "compressed_indexer.py": "f527ddfa28d574756f35d2fa020be9b69e0135738c41e05e656c0b642aa54f3b",
    "_d_rope.py": "b2318d40d274f2fdcfc282a983454f25f634e90c1bd1389c6fe1b50e63f929a5",
    "flash_ihc_backend.py": "0ffaa509cf57990a97d016fa475f38d356c6ea9f85d5b459be93d396241b38f3",
}
ENTRY = "def write_pool(cache, table, owners, groups, active, quant, scales):\n"
BODY = """    from ._d_pool_write import try_write
    if try_write(cache, table, owners, groups, active, quant, scales):
        return
"""


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Expected a fresh sibling")
    check(src / ROOT, PINS)
    path = ROOT / "indexpool_ops.py"
    text = once((src / path).read_text(), ENTRY, ENTRY + BODY)
    compile(text, str(path), "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    with (dst / ROOT / "_d_pool_write.py").open("xb") as f:
        f.write(Path(__file__).with_name("d_pool_write.py").read_bytes())
    (dst / path).write_text(text)
    for f in (dst / path, dst / ROOT / "_d_pool_write.py"):
        print(f.name, hashlib.sha256(f.read_bytes()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    a = p.parse_args()
    stage(a.src, a.dst)
