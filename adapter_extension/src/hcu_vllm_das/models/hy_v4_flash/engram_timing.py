# SPDX-License-Identifier: Apache-2.0
"""Opt-in measurements of shared HY4 Flash Engram registration on one host.

Set HCU_HY4_ENGRAM_TIMING_DIR to an absolute path in the worker environment.
Run `python3 engram_timing.py DIR [--run-id ID]` after the workers attach.
All intervals use monotonic clocks. Sums across ranks include simultaneous
work and waiting. Only wall_ms measures the span of a group of attachments.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import logging
import os
from pathlib import Path
from statistics import median
import sys


logger = logging.getLogger(__name__)
ENV = "HCU_HY4_ENGRAM_TIMING_DIR"
LAYERS = (2, 12, 22, 32)
_MARKS = ("started_ns", "received_ns", "checked_ns", "locked_ns",
          "registered_ns", "validated_ns", "ended_ns")
_PHASES = ("receive", "check", "lock_wait", "register", "validate", "release")


def _rank():
    # The workers already have a group. Do not import or initialize a runtime
    # from the standalone collector or the shared-memory owner.
    dist = sys.modules.get("vllm.distributed")
    if dist is not None:
        try:
            return dist.get_ep_group().rank_in_group
        except (AssertionError, AttributeError, RuntimeError):
            pass
    for name in ("RANK", "LOCAL_RANK"):
        value = os.environ.get(name, "")
        if value.isdecimal():
            return int(value)
    return None


def _intervals(row):
    times = [row[k] for k in _MARKS]
    if any(type(t) is not int or t < 0 for t in times) or times != sorted(times):
        raise ValueError("Engram timestamps must be nondecreasing monotonic nanoseconds")
    result = {phase: (b - a) / 1e6 for phase, a, b in zip(_PHASES, times, times[1:])}
    result["total"] = (times[-1] - times[0]) / 1e6
    return result


def record_attach(*, layer_id, inode, mapped_bytes, run_id, mode, started_ns,
                  received_ns, checked_ns, locked_ns, registered_ns, validated_ns, ended_ns):
    """Record an already-completed attachment outside the registration lock."""
    directory = os.environ.get(ENV)
    if not directory:
        return
    try:
        root = Path(directory)
        if not root.is_absolute():
            raise ValueError(f"{ENV} must be an absolute directory")
        row = dict(run_id=run_id, pid=os.getpid(), rank=_rank(), mode=mode,
                   layer_id=layer_id, inode=inode, mapped_bytes=mapped_bytes,
                   started_ns=started_ns, received_ns=received_ns, checked_ns=checked_ns,
                   locked_ns=locked_ns, registered_ns=registered_ns,
                   validated_ns=validated_ns, ended_ns=ended_ns)
        row["elapsed_ms"] = _intervals(row)
        line = json.dumps(row, separators=(",", ":"), allow_nan=False)
        logger.info("Flash Engram attach %s", line)
        root.mkdir(parents=True, exist_ok=True)
        with (root / f"engram-{row['pid']}.jsonl").open("a", encoding="utf-8") as output:
            output.write(line + "\n")
    except (OSError, TypeError, ValueError) as exc:
        # Diagnostics must never invalidate a successfully registered table.
        logger.warning("Cannot record Flash Engram layer %s timing: %s", layer_id, exc)


def _summary(rows):
    if not rows:
        return {}
    intervals = [_intervals(row) for row in rows]
    phases = {}
    for phase in (*_PHASES, "total"):
        values = [entry[phase] for entry in intervals]
        phases[phase] = dict(min=min(values), median=median(values), max=max(values),
                             sum=round(sum(values), 6))
    start = min(r["started_ns"] for r in rows)
    end = max(r["ended_ns"] for r in rows)
    # Half-open intervals: back-to-back registrations do not overlap.
    events = []
    for r in rows:
        if r["locked_ns"] < r["registered_ns"]:
            events.extend(((r["locked_ns"], 1), (r["registered_ns"], -1)))
    last = start
    active = peak = covered = 0
    for stamp, change in sorted(events):
        if active:
            covered += stamp - last
        last = stamp
        active += change
        peak = max(peak, active)
    return dict(started_ns=start, ended_ns=end, wall_ms=(end - start) / 1e6, phases_ms=phases,
                register_union_ms=covered / 1e6, register_peak_concurrency=peak)


def summarize(directory, *, run_id=None, expected_ranks=16, layers=LAYERS):
    """Check one run. Reject mixed runs, missing rows and conflicting table identities."""
    if expected_ranks <= 0 or not layers or len(set(layers)) != len(layers):
        raise ValueError("Expected a positive rank count and distinct layer IDs")
    rows = []
    for path in sorted(Path(directory).glob("engram-*.jsonl")):
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                try:
                    row = json.loads(line)
                    if run_id is not None and row["run_id"] != run_id:
                        continue
                    _intervals(row)
                    if type(row["layer_id"]) is not int or type(row["rank"]) is not int:
                        raise ValueError("missing or invalid layer or EP rank")
                    rows.append(row)
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    if not rows:
        raise ValueError("No matching Engram attachment records")
    if len({row["run_id"] for row in rows}) != 1:
        raise ValueError("Multiple runs found, select one with --run-id")
    expected = set(range(expected_ranks))
    by_layer = {}
    issues = []
    modes = {r["mode"] for r in rows}
    if len(modes) != 1:
        issues.append("inconsistent registration modes")
    for layer in sorted(set(layers) | {r["layer_id"] for r in rows}):
        group = [r for r in rows if r["layer_id"] == layer]
        counts = Counter(r["rank"] for r in group)
        missing = sorted(expected - counts.keys())
        extra = sorted(counts.keys() - expected)
        duplicates = sorted(rank for rank, n in counts.items() if n > 1)
        tables = {(r["inode"], r["mapped_bytes"]) for r in group}
        if layer not in layers or missing or extra or duplicates or len(tables) != 1:
            issues.append(f"layer {layer}: check rank coverage and table identity")
        by_layer[str(layer)] = dict(
            count=len(group), ranks=sorted(counts), missing=missing, duplicates=duplicates,
            unexpected=extra, tables=[dict(inode=i, mapped_bytes=b) for i, b in sorted(tables)],
            workers=[dict(pid=r["pid"], rank=r["rank"], started_ns=r["started_ns"],
                          ended_ns=r["ended_ns"], elapsed_ms=_intervals(r))
                     for r in sorted(group, key=lambda row: row["rank"])],
            **_summary(group),
        )
    return dict(run_id=rows[0]["run_id"], modes=sorted(modes), count=len(rows),
                expected_ranks=expected_ranks, complete=not issues, issues=issues,
                layers=by_layer, **_summary(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--expected-ranks", type=int, default=16)
    parser.add_argument("--layers", type=int, nargs="+", default=LAYERS)
    args = parser.parse_args(argv)
    try:
        result = summarize(**vars(args))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0 if result["complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
