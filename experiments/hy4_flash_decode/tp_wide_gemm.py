# SPDX-License-Identifier: Apache-2.0
"""Prepare a private, shape-bounded rocBLAS probe for TP4 > 128 rows."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from stage_d8_peer import change, checked

DIGEST = {
    "roc.cpp": "8251c0ee6821b8edc6e5d7bb20ce85d751d3a9822328243f05e9862cefc9f2a6",
    "roc80.py": "0a7d2ca9fcc60a63b94b304c810ac7c79bdc484b2fd32c8ba0b9952743cb31ab",
    "probe127.py": "748d947ba5095212e9e06b8a9ff621e2b50ff208a8ea21308f50a445e5a725cb",
    "local_sweep.py": "0e90270940cb53ff4cc5f3b8c4bf584207ed9aae90371c055ee982ab9b93a52f",
}
WIDE = (144, 168, 192, 216, 240, 264, 288, 312, 336, 360, 384)


def prepare(home):
    base = home / "tune80"
    original = {
        key: checked(base / key, value).decode() for key, value in DIGEST.items()
    }
    original["roc.cpp"] = change(original["roc.cpp"], "rows>128", "rows>384")
    original["roc80.py"] = change(
        original["roc80.py"],
        "if not file.exists():file=Path('/workspace/d80/roc.so')",
        "if not file.is_file():raise FileNotFoundError(file)",
    )
    original["local_sweep.py"] = change(
        original["local_sweep.py"], "'latent_down','qa','kv'", "'latent_down'"
    )
    original["local_sweep.py"] = change(
        original["local_sweep.py"],
        "    m=int(sys.argv[1])",
        "    m=int(sys.argv[1])\n    if m not in "
        + repr(WIDE)
        + ':raise ValueError("untested row count")',
    )
    out = home / "tune384"
    out.mkdir(exist_ok=False)
    for dst, text in original.items():
        if dst.endswith(".py"):
            compile(text, dst, "exec")
        (out / dst).write_text(text)
    return out


def build(out):
    src = out / "roc.cpp"
    if (out / "roc.so").exists():
        raise FileExistsError("roc.so")
    expected = change(
        checked(out.parent / "tune80" / "roc.cpp", DIGEST["roc.cpp"]).decode(),
        "rows>128",
        "rows>384",
    )
    if src.read_text() != expected or src.is_symlink():
        raise ValueError("Probe differs from expected")
    cmd = [
        "hipcc",
        "-O3",
        "-fPIC",
        "-shared",
        "--offload-arch=gfx938",
        "roc.cpp",
        "-o",
        "roc.so",
        "-lrocblas",
    ]
    subprocess.run(cmd, cwd=out, check=True)
    digest = hashlib.sha256((out / "roc.so").read_bytes()).hexdigest()
    with (out / "build.json").open("x") as fh:
        json.dump({"cmd": cmd, "sha256": digest}, fh)
    print("ready", digest)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--build", action="store_true")
    args = ap.parse_args()
    root = args.folder.resolve(strict=True)
    if args.build:
        build(root / "tune384")
    else:
        print(prepare(root))
