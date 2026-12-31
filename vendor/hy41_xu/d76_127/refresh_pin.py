#!/usr/bin/env python3
"""Refresh pin.py after a table or D76 source bundle change."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


FILES = ("runtime76.py", "roc.so", "lt.so", "bind76.py", "probe.py")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(4 << 20), b""):
            h.update(block)
    return h.hexdigest()


def digest(value: object) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    root = args.root.resolve()
    table = root / "table.json"
    missing = [name for name in (*FILES, "table.json") if not (root / name).is_file()]
    if missing:
        parser.error(f"missing bundle files under {root}: {', '.join(missing)}")
    pin = root / "pin.py"
    code = {"files": list(FILES)}
    code["digest"] = digest({name: sha(root / name) for name in FILES})
    table_sha = sha(table)
    pin.write_text(
        "TABLE_SHA=" + repr(table_sha) + "\n"
        "CODE_SHA=" + repr(code) + "\n",
        encoding="utf-8",
    )
    print(f"D76_PIN_REFRESHED root={root} table_sha={table_sha} code_sha={code['digest']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
