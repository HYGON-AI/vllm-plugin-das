# SPDX-License-Identifier: Apache-2.0
"""Validate the repository's dedicated runner assignments before scheduling."""
import json
import os
from pathlib import Path
import re
import runpy


def matrix(raw):
    root = Path(__file__).resolve().parents[3]
    tiers = runpy.run_path(str(root / "tools/run_v036_ci.py"))["MULTI_HCU_TESTS"]
    entries = json.loads(raw)
    if not isinstance(entries, list) or not entries:
        raise ValueError("expected a nonempty list of dedicated HCU pools")
    jobs = []
    seen = set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) != {"pool", "tiers"}:
            raise ValueError("expected pool and tiers")
        pool, names = entry["pool"], entry["tiers"]
        if (not isinstance(pool, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", pool)
                or pool.lower() in seen or not isinstance(names, list) or not names):
            raise ValueError("invalid or duplicate pool, or empty allocation")
        seen.add(pool.lower())
        if (not all(isinstance(t, str) and t in tiers for t in names)
                or len(set(names)) != len(names) or len({tiers[t][0] for t in names}) != 1):
            raise ValueError("each pool requires distinct multi-HCU tiers of one size")
        jobs.extend(dict(pool=pool, tier=t) for t in names)
    return {"include": jobs}


if __name__ == "__main__":
    print("matrix=" + json.dumps(matrix(os.environ["ALLOCATIONS"]), separators=(",", ":")))
