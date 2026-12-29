# SPDX-License-Identifier: Apache-2.0
"""Stage the window fast path in a new TP4 trial tree."""

import argparse
import hashlib
import shutil
from pathlib import Path

SWAPATH = Path("hcu_vllm_das/models/hy_v4_flash/swa.py")
PIN = "9197113ccf430179b982fe397bc009f9186109b1a7eeea0c068e548d016880ac"
ROW = "        rows = torch.arange(output.shape[0], device=output.device)"
FAST = """        from ._d_window import try_window
        if try_window(output, self.window, meta):
            return output
"""


def read(src):
    path = src / SWAPATH
    if (
        path.resolve(strict=True) != path
        or hashlib.sha256(path.read_bytes()).hexdigest() != PIN
    ):
        raise ValueError("Expected pinned SWA source")
    return path.read_text()


def stage(src, dst):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Choose a fresh sibling output")
    text = read(src)
    if text.count(ROW) != 1:
        raise ValueError("Missing unique indexer anchor")
    text = text.replace(ROW, FAST + ROW)
    compile(text, "swa.py", "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    path = dst / SWAPATH
    with path.with_name("_d_window.py").open("xb") as f:
        f.write(Path(__file__).with_name("d_window.py").read_bytes())
    path.write_text(text)
    for p in [path, path.with_name("_d_window.py")]:
        print(p.name, hashlib.sha256(p.read_bytes()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("dst", type=Path)
    args = parser.parse_args()
    stage(args.src, args.dst)
