# SPDX-License-Identifier: Apache-2.0
import json
import re
import sys
from pathlib import Path

names = (
    "prefix_cache_hits_total",
    "prefix_cache_queries_total",
    "num_preemptions_total",
    "spec_decode_num_draft_tokens_total",
    "spec_decode_num_accepted_tokens_total",
)


def snap(p):
    result = {}
    for line in p.read_text().splitlines():
        m = re.match(r"^vllm:(\w+)\{(.*)\}\s+(\S+)", line)
        if not m or m[1] not in names:
            continue
        engine = re.search('engine="([0-9]+)"', m[2])
        if engine:
            key = (int(engine[1]), m[1])
            if key in result:
                raise ValueError("duplicate counter " + str(key))
            result[key] = float(m[3])
    return result


def audit(d, dp):
    checks = {}
    for p in sorted(d.glob("*_after.txt")):
        key = p.name.removesuffix("_after.txt")
        a = snap(p.with_name(key + "_before.txt"))
        b = snap(p)
        stats = {}
        for i in range(dp):
            if not all((i, k) in a and (i, k) in b for k in names):
                stats[i] = {"missing": True}
                continue
            h, q, pr, dt, at = (b[i, k] - a[i, k] for k in names)
            stats[i] = {
                "queries": q,
                "hits": h,
                "pc": h / q if q else None,
                "preemptions": pr,
                "draft_tokens": dt,
                "accepted": at,
                "valid": 0 <= h <= q and pr >= 0 and 0 <= at <= dt,
            }
        rows = [v for v in stats.values() if v.get("queries", 0) > 0]
        checks[key] = {
            "active_engines": len(rows),
            "worst_pc": min((v["pc"] for v in rows), default=None),
            "by_engine": stats,
            "clean": bool(rows)
            and all(v.get("valid") and v["preemptions"] == 0 for v in stats.values())
            and all(v["pc"] >= 0.999 and v["draft_tokens"] > 0 for v in rows),
        }
    return checks


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), int(sys.argv[2])), indent=2))
