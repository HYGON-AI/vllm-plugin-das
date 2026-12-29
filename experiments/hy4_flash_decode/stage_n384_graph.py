# SPDX-License-Identifier: Apache-2.0
"""Isolate the graph-tested 48-row W4A8 lookup on the tuned N384 D branch."""

import csv
import hashlib
import shutil
import sys
from pathlib import Path

from stage_moe import REL, TABLE, TABLE_SHA, verify


def stage(src, dst):
    src = src.resolve(strict=True)
    if dst.exists() or src in dst.resolve().parents:
        raise ValueError("Use a fresh external tree")
    owner = (src / REL).with_name("hy4_n384.py")
    table = owner.with_name(TABLE)
    if any(p.resolve() != p for p in (owner, table)):
        raise ValueError("Cannot stage through symlinks")
    verify(table, TABLE_SHA)
    with table.open() as f:
        rows = list(csv.DictReader(f))
    (row,) = [r for r in rows if r["token"] == "48"]
    if row["sol_id"] != "11203102+21203102" or owner.read_text().count(TABLE_SHA) != 1:
        raise ValueError("Unexpected lookup")
    row.update(sol_id="11201102+21201102", time_us="")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("*.pyc", "__pycache__")
    )
    out = dst / table.relative_to(src)
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (dst / owner.relative_to(src)).write_text(
        owner.read_text().replace(TABLE_SHA, digest)
    )
    print("Pinned graph table", digest)


if __name__ == "__main__":
    stage(*map(Path, sys.argv[1:]))
