# SPDX-License-Identifier: Apache-2.0
"""Extend the private TP4 DFly5 service for C24..C64 after measuring this machine."""

import ast
import hashlib
import json
import shutil
import sys
from pathlib import Path

from stage_d8_peer import ROOT, change, checked
from stage_d8_tuned import SHAPES, select
from tp_wide_gemm import DIGEST, WIDE

BIND = "f391a247d3ec827ec361cb2e562321d56707938e1043ed8eb4e9e0fd6dede347"
INDEX = "8aa7ca0ef3fbaf4b27bdf11d12569cf9aafd74be7a5dd14897b1c231c362b56b"
PINS = {
    "nw304": (
        "lw304",
        "a76c20221a608bf54d7c4c4660f14c0df3a5855a613f5de2c5cd7a31c62d5f75",
    ),
    "nm304": (
        "lg304",
        "456729316888bc87f9ccdeebcbdd354db5195bde4927d8847ef0559325e66d31",
    ),
}


def approved_h16(probes):
    required = {(m, n) for m in (198, 240, 288, 384) for n in (65536, 81920)}
    if {(item["m"], item["n"]) for item in probes} != required or len(probes) != len(
        required
    ):
        raise ValueError("Missing or duplicated H16 point")
    for item in probes:
        checks = item["checks"]
        if (
            item["stride"] != 2015232
            or item["match"] is not True
            or len(checks) != 5
            or {r["case"] for r in checks}
            != {"ties", "uniform", "ragged0", "ragged1", "ragged2"}
            or any(r["tokens"] != 0 or r["rows"] != 0 for r in checks)
            or not 0 < item["after_us"] < item["before_us"]
        ):
            raise ValueError("Unqualified H16 result")


def get_rules(folder):
    data = []
    for m in WIDE:
        if f"LOCAL_END {m}\n" not in (folder / f"ret{m}.log").read_text():
            raise ValueError(f"unfinished row count {m}")
        for raw in (folder / f"retest{m}.jsonl").read_text().splitlines():
            r = json.loads(raw)
            if r["m"] != m:
                raise ValueError("Crossed probe files")
            data.append(r)
    rules = select(data, WIDE, max_rows=384)
    if not all((role, m) in rules for role in SHAPES for m in [192, 384]):
        raise ValueError("No exact large GEMM win")
    return rules


def make_binding(s):
    s = change(
        s,
        "from .roc80 import call\n",
        "from .roc80 import call\nfrom .roc384 import call as wide_call\n",
    )
    # Only rules compiled from tune384 may use the larger handle. Small shapes
    # still use their own handles, streams and original workspace.
    return change(
        s,
        "    result=call(x,weight,n,k,layout,idx)",
        "    result=(wide_call if m>128 else call)(x,weight,n,k,layout,idx)",
    )


def stage(work, name):
    new, table_hash = PINS[name]
    origin = work / name
    folder = work.parent / "tune384"
    newroot = work / new
    script = work / f"go{new}.sh"
    if any(p.exists() or p.is_symlink() for p in [newroot, script]):
        raise FileExistsError(new)
    approved_h16(json.loads((work.parent / "verifyHx30" / "result.json").read_text()))
    index = checked(origin / ROOT / "compressed_indexer.py", INDEX).decode()
    index = change(
        index,
        "and 0 < tokens <= 192 and tokens % 6 == 0",
        "and 0 < tokens <= 384 and tokens % 6 == 0\n                and (tokens <= 192 or (cache.stride(0)==2015232 and width in (65536,81920)))",
    )
    library = folder / "roc.so"
    build = json.loads((folder / "build.json").read_text())
    checked(library, build["sha256"])
    expected = change(
        checked(work.parent / "tune80" / "roc.cpp", DIGEST["roc.cpp"]).decode(),
        "rows>128",
        "rows>384",
    )
    if (folder / "roc.cpp").read_text() != expected:
        raise ValueError("Unrecognized probe")
    roc = checked(work.parent / "tune80" / "roc80.py", DIGEST["roc80.py"]).decode()
    roc = change(
        roc,
        "    file=Path(__file__).with_name('roc.so')\n    if not file.exists():file=Path('/workspace/d80/roc.so')",
        "    file=Path("
        + repr(str(library))
        + ")\n    import hashlib\n    if hashlib.sha256(file.read_bytes()).hexdigest()!="
        + repr(build["sha256"])
        + ":raise ValueError('roc384 binary changed')",
    )
    table = checked(origin / ROOT / "plan80.py", table_hash).decode()
    rules = ast.literal_eval(table.split("=", 1)[1])
    if any(m > 128 for _, m in rules):
        raise ValueError("Expected unmodified small-row plan")
    extra = get_rules(folder)
    rules.update(extra)
    parts = {
        "compressed_indexer.py": index,
        "_tp_index.py": Path(__file__).with_name("tp_index.py").read_text(),
        "roc384.py": roc,
        "plan80.py": "RULES=" + repr(rules) + "\n",
        "bind80.py": make_binding(checked(origin / ROOT / "bind80.py", BIND).decode()),
    }
    for part, value in parts.items():
        src = origin / ROOT / part
        if src.is_symlink() or (part == "roc384.py" and src.exists()):
            raise ValueError("Unexpected source path")
        compile(value, part, "exec")
    launcher = change(
        (work / f"go{name}.sh").read_text(), "$PWD/" + name, "$PWD/" + new
    )
    shutil.copytree(
        origin,
        newroot,
        symlinks=True,
        ignore=shutil.ignore_patterns("triton_tmp_dir", "__pycache__", "*.pyc"),
    )
    for part, value in parts.items():
        (newroot / ROOT / part).write_text(value)
    with script.open("x") as f:
        f.write(launcher)
    print(
        "Prepared",
        new,
        "added rules",
        len(extra),
        hashlib.sha256(parts["plan80.py"].encode()).hexdigest(),
    )


if __name__ == "__main__":
    stage(Path.cwd(), sys.argv[1])
