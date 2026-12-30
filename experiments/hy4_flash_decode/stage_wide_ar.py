# SPDX-License-Identifier: Apache-2.0
"""Requalify TP4 IPC reductions above the 48-row DFly5 specialization."""

import ast
import json
import shutil
import sys
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_tp_ar import select
from stage_tp_gemm import MODEL, install

M = (24, 30, 36, 42, 48, 60, 72, 84, 90, 96, 120, 144, 192)
COVER = {(m, k) for m in M for k in (1536, 3072)}


def patch(body, log, *, shapes=COVER, only_above=0):
    (old,) = [
        line
        for line in body.splitlines()
        if line.startswith("        install_ar(vllm_config, ")
    ]
    known = set(
        ast.literal_eval(
            old.strip().removeprefix("install_ar(vllm_config, ").removesuffix(", 4)")
        )
    )
    for line in log.read_text().splitlines():
        if line.startswith('{"world":'):
            record = json.loads(line)
            if record["dispatch"] != {
                "mode": "off",
                "max_bytes": 67108864,
                "transport": "ipc",
            }:
                raise ValueError("requalify AITER runtime")
    winning = {k for k in select(log, 4, shapes=shapes) if k[0] > only_above}
    if not winning:
        raise ValueError("No verified extension")
    allowed = sorted((known - {k for k in shapes if k[0] > only_above}) | winning)
    print("AR wins", sorted(winning))
    return change(
        body, old, "        install_ar(vllm_config, " + repr(tuple(allowed)) + ", 4)"
    )


def stage(root):
    reference = install(checked(root / "lm304" / ROOT / "model.py", MODEL).decode())
    src = root / "rt304"
    if (src / ROOT / "model.py").read_text() != reference:
        raise ValueError("Requalify TP4 graph")
    body = patch(reference, root.parent / "arwide30" / "diag.log")
    dst = root / "rtw304"
    compile(body, str(dst / ROOT / "model.py"), "exec")
    if (root / "gortw304.sh").exists():
        raise FileExistsError("gortw304.sh")
    shutil.copytree(
        src,
        dst,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    (dst / ROOT / "model.py").write_text(body)
    with (root / "gortw304.sh").open("x") as f:
        f.write(change((root / "gort304.sh").read_text(), "$PWD/rt304", "$PWD/rtw304"))


BASE = {
    "lw304": (
        "aw304",
        "74b144bbcaf312c5b71aec20a414294ed663f7ac6233046f0890873091df74ff",
    ),
    "lg304": (
        "ag304",
        "bf7f42d830d4124d84da0230e8c005e101bae8a01b380d61daf0541cd61d9307",
    ),
}
M384 = (
    6,
    12,
    18,
    24,
    30,
    36,
    42,
    48,
    96,
    144,
    168,
    192,
    216,
    240,
    264,
    288,
    312,
    336,
    360,
    384,
)
COVER384 = {(m, k) for m in M384 for k in (1536, 3072)}


def extend(root, source):
    """Add TP4 candidates beyond 192 rows. Keep previously measured decisions intact."""
    target, expected = BASE[source]
    ref = checked(root / source / ROOT / "model.py", expected).decode()
    body = patch(
        ref, root.parent / "ar384call30" / "diag.log", shapes=COVER384, only_above=192
    )
    shell = change(
        (root / f"go{source}.sh").read_text(), "$PWD/" + source, "$PWD/" + target
    )
    dst = root / target
    compile(body, str(dst / ROOT / "model.py"), "exec")
    if (root / f"go{target}.sh").exists():
        raise FileExistsError(target)
    shutil.copytree(
        root / source,
        dst,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    (dst / ROOT / "model.py").write_text(body)
    with (root / f"go{target}.sh").open("x") as f:
        f.write(shell)


if __name__ == "__main__":
    work = Path(sys.argv[1]).resolve(strict=True)
    if len(sys.argv) == 2:
        stage(work)
    else:
        extend(work, sys.argv[2])
