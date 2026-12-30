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


def patch(body, log):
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
    winning = set(select(log, 4, shapes=COVER))
    allowed = sorted((known - COVER) | winning)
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


if __name__ == "__main__":
    stage(Path(sys.argv[1]).resolve(strict=True))
