# SPDX-License-Identifier: Apache-2.0
"""Select only measured NN rocBLAS LM projections that matched the original FP32 output."""

import hashlib
import json
import math
import statistics
from collections import defaultdict


def digest(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def collect(folder, tp):
    if tp not in (1, 2, 4):
        raise ValueError(tp)
    groups = defaultdict(dict)
    configs = set()
    hw = None
    for path in sorted(folder.glob("*.log")):
        if not path.name.startswith(("roc", "lt")):
            continue
        if path.resolve() != path:
            raise ValueError(path)
        entries = [
            json.loads(s)
            for s in path.read_text().splitlines()
            if s.lstrip().startswith("{") and '"event"' in s
        ]
        if (
            not entries
            or entries[0]["event"] != "meta"
            or entries[-1]["event"] != "done"
        ):
            raise ValueError(path)
        meta = entries[0]
        hw = meta["hardware"]
        if (
            hw["cu"] != 64
            or hw["arch"].split(":")[0] != "gfx938"
            or meta["weight_bytes"] != 120832 * 3072 * 2 // tp
        ):
            raise ValueError("wrong LM profile")
        configs.add((meta["sha256"], digest(hw)))
        for m in meta["rows"]:
            if type(m) is not int or not 1 <= m <= 96:
                raise ValueError("invalid M")
            for layout in ("NN", "TN"):
                k = (meta["provider"], layout)
                if k in groups[m]:
                    raise ValueError("duplicate provider trial")
                records = [
                    r for r in entries if r.get("m") == m and r.get("layout") == layout
                ]
                if (
                    not records
                    or records[0]["event"] != "start"
                    or records[-1]["event"] != "best"
                    or any(r["provider"] != k[0] for r in records)
                    or len(records) != 2 + records[0]["ids"]
                    or len({r["idx"] for r in records[1:-1]}) != records[0]["ids"]
                ):
                    raise ValueError("incomplete trial")
                exact = [r for r in records if r["event"] == "exact"]
                if len(exact) != records[-1]["exact"]:
                    raise ValueError("solution count mismatch")
                groups[m][k] = (records[0]["torch_us"], exact)
    if len(configs) != 1:
        raise ValueError("multiple hardware or runtime signatures")
    best = []
    for m, records in sorted(groups.items()):
        if set(records) != {
            (p, layout) for p in ("roc", "lt") for layout in ("NN", "TN")
        }:
            raise ValueError("incomplete backend coverage")
        base = statistics.median([v[0] for v in records.values()])
        exact = records[("roc", "NN")][1]
        for row in sorted(exact, key=lambda r: r["us"]):
            a, b = row["native"], row["control"]
            if (
                len(a) != 5
                or len(b) != 5
                or not all(math.isfinite(t) and t > 0 for t in a + b)
                or statistics.median(a) != row["us"]
                or statistics.median(b) != row["torch_us"]
            ):
                raise ValueError("timing mismatch")
            if (
                type(row["idx"]) is int
                and row["idx"] > 0
                and 0 < row["us"] < 0.93 * min(row["torch_us"], base)
                and row["pct"] > 0
            ):
                best.append({**row, "exact": len(exact)})
                break
    if not best:
        raise ValueError("no qualified candidates")
    return {
        "version": 76,
        "hardware": hw,
        "sha256": next(iter(configs))[0],
        "mapping": best,
    }
