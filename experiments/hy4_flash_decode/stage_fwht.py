# SPDX-License-Identifier: Apache-2.0
"""Stage only exact, repeatedly faster IndexPool FWHT sizes in the TP4 trial."""

import argparse
import json
import math
import shutil
import statistics
from pathlib import Path

from stage_ihc import ROOT, check
from stage_pool_write import PINS
from stage_score_bank import once

NAME = "indexpool_triton.py"
DIGEST = "d7c5ece4fbc58d25b3a4be4e5f5a35a7f70fe9c3aaa45273f0bfa1fc83505205"
SIZES = (
    1,
    4,
    7,
    12,
    14,
    20,
    28,
    36,
    64,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
)


def select(log):
    seen = set()
    chosen = {}
    for line in log.splitlines():
        if not line.startswith('{"rows":'):
            continue
        row = json.loads(line)
        n = row["rows"]
        samples = row["samples_us"]
        if (
            type(n) is not int
            or n in seen
            or row["cases"] != 7
            or row["byte_equal"] is not True
            or set(samples) != {"4", "2", "1"}
            or any(
                len(v) != 9 or not all(math.isfinite(t) and t > 0 for t in v)
                for v in samples.values()
            )
        ):
            raise ValueError("Missing or invalid HCU samples")
        seen.add(n)
        med = {k: statistics.median(v) for k, v in samples.items()}
        if med != row["median_us"]:
            raise ValueError("Check raw timing")
        good = [
            k
            for k in ("1", "2")
            if med[k] < med["4"]
            and sum(x < y for x, y in zip(samples[k], samples["4"], strict=True)) >= 8
        ]
        if good:
            chosen[n] = int(min(good, key=med.get))
    if seen != set(SIZES):
        raise ValueError("Incomplete FWHT probe")
    return chosen


def rewrite(source, table):
    if not table or not all(n in SIZES and k in (1, 2) for n, k in table.items()):
        raise ValueError("No admitted overrides")
    text = once(
        source,
        "def fwht_quantize_triton(vectors):",
        f"_d_waves = {dict(sorted(table.items()))!r}\n_d_seen = set()\n\n\ndef fwht_quantize_triton(vectors):",
    )
    text = once(
        text,
        "        _fwht_quantize[(rows,)](",
        """        waves = _d_waves.get(rows, 4) if (
            vectors.shape[1:] == (128,) and vectors.dtype == torch.bfloat16
            and vectors.stride() == (128, 1)
        ) else 4
        if waves != 4 and rows not in _d_seen and torch.cuda.is_current_stream_capturing():
            import logging
            _d_seen.add(rows)
            logging.getLogger("vllm").info("HY4 IndexPool FWHT graph rows=%d waves=%d", rows, waves)
        _fwht_quantize[(rows,)](""",
    )
    text = once(
        text,
        "            num_warps=4,\n            enable_fp_fusion=False,",
        "            num_warps=waves,\n            enable_fp_fusion=False,",
    )
    compile(text, NAME, "exec")
    return text


def stage(src, dst, log):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents:
        raise ValueError("Expected a fresh sibling")
    check(src / ROOT, {**PINS, NAME: DIGEST})
    table = select(log.read_text(errors="replace"))
    body = rewrite((src / ROOT / NAME).read_text(), table)
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / ROOT / NAME).write_text(body)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("src", "dst", "log"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    print(json.dumps(stage(a.src, a.dst, a.log)))
