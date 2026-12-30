# SPDX-License-Identifier: Apache-2.0
"""Prepare a separate TP4 copy only after a complete, faster HCU graph probe."""

import argparse
import hashlib
import json
import math
import shutil
import statistics
import textwrap
from pathlib import Path

from stage_ihc import ROOT, check
from stage_pool_write import PINS
from stage_score_bank import once

FILE = "aiter_w4a8_moe.py"
REF = "w4a8_route_prepare.py"
ROUTE_PINS = {
    **PINS,
    FILE: "87ee87410762538f9cd06aacb3a0ca8fc086c7707be4f9d77d55ba09c096f46d",
    REF: "ebee1333ed319d2b936c46458ea940723df7f3333123ae77e07d56734d733f1a",
}
ENTRY = """        from ._d_routes import supported, checked
        if (not raw_offload and x.is_cuda and self.hidden == 1536
                and self.moe.experts_per_token == 16
                and supported(x, topk_weights, topk_ids, experts)):
            values, weights, ids, active = checked(x, topk_weights, topk_ids)
            if torch.cuda.is_current_stream_capturing() and x.shape[0]==32:
                init_logger("vllm").info_once("HY4 D checked route graph rows=32", scope="process")
        else:
"""
START = "        torch._assert_async(torch.all((topk_ids >= -1)"
END = "        if raw_offload:\n            native_weights = "


def qualified(log):
    rows = {}
    for line in log.splitlines():
        if not line.startswith('{"rows":'):
            continue
        r = json.loads(line)
        n = r["rows"]
        pair = r["samples_us"]
        if (
            n in rows
            or r["byte_equal"] is not True
            or r["rejected_invalid"] != 3
            or len(pair) != 2
            or any(
                len(v) != 9 or not all(math.isfinite(t) and t > 0 for t in v)
                for v in pair
            )
            or list(map(statistics.median, pair)) != r["median_us"]
        ):
            raise ValueError("Incomplete or inconsistent route comparison")
        rows[n] = r["median_us"]
    if sorted(rows) != [1, 4, 7, 8, 12, 16, 24, 32, 48, 64, 96, 128] or any(
        y >= x for x, y in rows.values()
    ):
        raise ValueError("Need faster paired replay at each size")


def rewrite(s):
    if s.count(START) != 1 or s.count(END) != 1 or s.index(START) >= s.index(END):
        raise ValueError("Review route preconditions")
    block = s[s.index(START) : s.index(END)]
    updated = once(s, block, ENTRY + textwrap.indent(block, "    "))
    compile(updated, FILE, "exec")
    return updated


def stage(src, dst, log):
    qualified(log.read_text(errors="replace"))
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Need a fresh sibling")
    check(src / ROOT, ROUTE_PINS)
    body = rewrite((src / ROOT / FILE).read_text())
    impl = Path(__file__).with_name("d_routes.py").read_bytes()
    if (
        hashlib.sha256(impl).hexdigest()
        != "eff46657f0b5a1888ea53522152684afa3d4f3ca4c0ead5193422c11244005b1"
    ):
        raise ValueError("Requalify implementation")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    with (dst / ROOT / "_d_routes.py").open("xb") as f:
        f.write(impl)
    (dst / ROOT / FILE).write_text(body)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "dst", "log"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    stage(a.src, a.dst, a.log)
