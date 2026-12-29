# SPDX-License-Identifier: Apache-2.0
"""Deploy short IndexPool rotation to a fresh copy of the SWA trial."""

import argparse
import hashlib
import shutil
from pathlib import Path

ROOT = Path("hcu_vllm_das/models/hy_v4_flash")
PINS = {
    "swa.py": "8c0ef0dd09d85b3bbfae28920a9eada01c9aaa53c491c8da618e20679f58c095",
    "_d_window.py": "52313e147eee2d1dbc44d09ed1d95e483d220fb7e1193e6b01be8c564eceb046",
    "compressed_indexer.py": "f527ddfa28d574756f35d2fa020be9b69e0135738c41e05e656c0b642aa54f3b",
    "indexpool_ops.py": "83bee758d2f2fcbf1cb7e927fb341f81dd377d13ded67c9c1ad958f2da1b1b15",
}
ANCHOR = "def rotate_indexer(x, positions, rope_dim, parameters):\n"
FAST = """    from ._d_rope import rotate_short
    result = rotate_short(x, positions, rope_dim, parameters)
    if result is not None:
        return result
"""


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Choose a fresh sibling output")
    for file, h in PINS.items():
        p = src / ROOT / file
        if (
            p.resolve(strict=True) != p
            or hashlib.sha256(p.read_bytes()).hexdigest() != h
        ):
            raise ValueError(f"Requalify {file}")
    body = (src / ROOT / "indexpool_ops.py").read_text()
    if body.count(ANCHOR) != 1:
        raise ValueError("Expected one rotation function")
    body = body.replace(ANCHOR, ANCHOR + FAST)
    compile(body, "indexpool_ops.py", "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    with (dst / ROOT / "_d_rope.py").open("xb") as f:
        f.write(Path(__file__).with_name("d_rope.py").read_bytes())
    (dst / ROOT / "indexpool_ops.py").write_text(body)
    for file in ["_d_rope.py", "indexpool_ops.py"]:
        print(file, hashlib.sha256((dst / ROOT / file).read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
