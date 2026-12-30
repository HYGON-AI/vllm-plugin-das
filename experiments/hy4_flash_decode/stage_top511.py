# SPDX-License-Identifier: Apache-2.0
"""Optimize only postprocessing of the HY4 Flash Top512 native result."""

import argparse
import hashlib
import json
import math
import shutil
import statistics
from pathlib import Path

from stage_score_bank import once

SRC = Path("hcu_adapter/kernels/indexer_topk_lightop.py")
REF = "7d1e95754f6a97cc2a389db32f516224dc43e035e35d5b9d4472c9ab66344761"
START = "    ranked = tl.sort(tl.where(valid, packed, 0), descending=True)"
END = "    ordered = tl.sort(tl.where(keep, selected, 2147483647), descending=False)"
REPLACE = """    # Discard one lowest rank, then sort the surviving offsets once.
    # An invalid candidate ranks below every legal key. On a duplicate,
    # discard only one lane so multiplicity matches the original sort.
    rank = tl.where(valid, packed, 0).to(tl.uint64)
    worst = tl.min(rank, 0)
    discard = tl.max(tl.where(rank == worst, lane, -1), 0)
    keep = valid & (lane != discard)
    selected = idx
"""
DIMS = (4, 8, 12, 16, 24, 32, 48, 64)
WIDTHS = (32768, 81920, 262144)
TAGS = ("base", "w1", "w2", "w4")
CALL = """    _indexpool_top511_output[(rows,)](
        logits, indices, lengths, output, width, logits.stride(0), num_warps=4)"""


def code(source):
    if hashlib.sha256(source.read_bytes()).hexdigest() != REF:
        raise ValueError("Recheck native top511 source")
    text = source.read_text()
    start = text.index(START)
    end = text.index(END, start)
    return text, text[:start] + REPLACE + text[end:]


def choose(log):
    entries = {}
    for line in log.splitlines():
        if not line.startswith('{"top511":'):
            continue
        row = json.loads(line)
        key = (row["rows"], row["width"])
        if (
            key in entries
            or row["top511"] != REF
            or row["byte_equal"] is not True
            or row["cases"] != 10
        ):
            raise ValueError("Invalid or duplicate trial")
        samples = row["us"]
        if set(samples) != set(TAGS) or any(
            len(s) != 9 or any(not math.isfinite(t) or t <= 0 for t in s)
            for s in samples.values()
        ):
            raise ValueError("Incomplete timing")
        entries[key] = samples
    if set(entries) != {(n, w) for n in DIMS for w in WIDTHS}:
        raise ValueError("Missing postprocess trials")
    result = {}
    for n in DIMS:
        group = [entries[n, w] for w in WIDTHS]
        choices = []
        for tag in TAGS[1:]:
            ratios = [
                statistics.median(g[tag]) / statistics.median(g["base"]) for g in group
            ]
            if max(ratios) < 0.98 and all(
                sum(a < b for a, b in zip(g[tag], g["base"], strict=True)) >= 8
                for g in group
            ):
                choices.append((max(ratios), int(tag[1:])))
        if choices:
            result[n] = min(choices)[1]
    return result


def stage(src, dst, log):
    src, dst = src.resolve(strict=True), dst.resolve()
    if dst.exists() or src in dst.parents or (src / SRC).is_symlink():
        raise ValueError("Need fresh sibling and regular source")
    table = choose(log.read_text(errors="replace"))
    if not {4, 32, 64}.issubset(table):
        raise ValueError("Unqualified primary DFly3 sizes")
    original, edited = code(src / SRC)
    begin = edited.rindex(
        "@triton.jit", 0, edited.index("def _indexpool_top511_output(")
    )
    stop = edited.index("def _indexpool_supported_device", begin)
    helper = edited[begin:stop].replace(
        "def _indexpool_top511_output(", "def _d_top511_output("
    )
    body = once(
        original,
        "def _indexpool_supported_device",
        helper + "_d_seen = set()\n\ndef _indexpool_supported_device",
    )
    wrapper = f"""    waves = {table!r}.get(rows)
    if waves and width in {WIDTHS!r} and torch.cuda.get_device_properties(logits.device).gcnArchName.split(':')[0]=='gfx938':
        if torch.cuda.is_current_stream_capturing() and rows not in _d_seen:
            import logging
            _d_seen.add(rows)
            logging.getLogger("vllm").info("HY4 top511 reduction rows=%d width=%d waves=%d",rows,width,waves)
        _d_top511_output[(rows,)](
            logits, indices, lengths, output, width, logits.stride(0), num_warps=waves)
    else:
"""
    body = once(
        body, CALL, wrapper + "\n".join("    " + line for line in CALL.splitlines())
    )
    compile(body, str(SRC), "exec")
    shutil.copytree(
        src, dst, symlinks=True, ignore=shutil.ignore_patterns("__pycache__", "*.pyc")
    )
    (dst / SRC).write_text(body)
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("src", "dst", "log"):
        p.add_argument(k, type=Path)
    a = p.parse_args()
    print(stage(a.src, a.dst, a.log))
