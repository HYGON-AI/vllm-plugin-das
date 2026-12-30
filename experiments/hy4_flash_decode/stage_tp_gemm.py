# SPDX-License-Identifier: Apache-2.0
"""Add the verified replicated router and latent GEMMs to a TP4 DFly5 trial."""

import json
import shutil
import sys
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_d8_tuned import select

MODEL = "f4691592acc7e19dfadcaef2bcca452ee6367d6ccce619c973ca5d049543287a"
MOE = "64a0e268b24942f3ae062cf3c2b21a45319c382922cc814da44a08ae307e615b"
BIND = "f391a247d3ec827ec361cb2e562321d56707938e1043ed8eb4e9e0fd6dede347"
ROC = "ed806d7b8661ce633d0a401c1522100804a32f799c6d9bef93d87d0677301657"
DLL = "95253791d97164d77b01a8efcbacbaf937fce18c7d4612f87e792ad16bd2bd77"


def install(code):
    hook = "    def verify_loaded_parts(self) -> None:"
    return change(
        code,
        hook,
        hook + "\n        from .bind80 import bind\n        bind(self.layers)",
    )


def main(root, src, dst, rows):
    if (src, dst) not in [("lm304", "rt304"), ("lm304s", "rt304s")]:
        raise ValueError("Unrecognized TP4 source")
    op = root.parent / "tune80"
    checked(op / "roc.so", DLL)
    data = []
    for m in rows:
        if f"LOCAL_END {m}\n" not in (op / f"ret{m}.log").read_text():
            raise ValueError("Incomplete")
        for line in (op / f"retest{m}.jsonl").read_text().splitlines():
            row = json.loads(line)
            if row["m"] != m:
                raise ValueError("M mismatch")
            data.append(row)
    rules = select(data, allowed=frozenset(rows))
    if not all(("router", m) in rules for m in [6, 12, 24, 48]):
        raise ValueError("No small router gain")
    body = install(checked(root / src / ROOT / "model.py", MODEL).decode())
    checked(root / src / ROOT / "core_moe.py", MOE)
    bind = checked(root / "tx48d" / ROOT / "bind80.py", BIND)
    roc = checked(root / "tx48d" / ROOT / "roc80.py", ROC)
    target = root / dst / ROOT
    shutil.copytree(
        root / src,
        root / dst,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    (target / "model.py").write_text(body)
    (target / "bind80.py").write_bytes(bind)
    (target / "roc80.py").write_bytes(roc)
    (target / "plan80.py").write_text("RULES=" + repr(rules) + "\n")
    script = (root / ("go" + src + ".sh")).read_text()
    (root / ("go" + dst + ".sh")).write_text(
        change(script, "$PWD/" + src, "$PWD/" + dst)
    )
    print(dst, sorted(rules))


if __name__ == "__main__":
    main(Path.cwd(), sys.argv[1], sys.argv[2], list(map(int, sys.argv[3:])))
