# SPDX-License-Identifier: Apache-2.0
"""Diagnostic-only external graph events. Never load in performance runs."""

import itertools
import json
import math
import re
from pathlib import Path

# Cover SWA, DSA, an Engram boundary and a DFly snapshot. Keep the number
# of external events small. Compare only markers on the same HCU stream.
LAYERS = (4, 5, 6, 11, 12, 13, 24, 25, 26, 40, 41)
N = 8
WIDTH = 4
SAMPLES = 12
_current = None
_marks = []
_generation = None
_count = 0
_armed = False


def mark(name, tensor, owner=None):
    import torch

    global _current, _marks, _generation
    if tensor.shape[0] != N * WIDTH or not torch.cuda.is_current_stream_capturing():
        return
    if owner is not None:
        found = re.fullmatch(
            r"language_model\.model\.layers\.(\d+)\.self_attn\.attn", owner
        )
        _current = int(found.group(1)) if found else None
        if _current == 0:
            # Later captures replace the profiling graph. Keep this counter
            # alive and require fresh device execution before reading events.
            _marks = []
            _generation = torch.empty((), device=tensor.device, dtype=torch.int64)
            _generation.fill_(0)
    if _current not in LAYERS or _generation is None:
        return
    stream = torch.cuda.current_stream()
    event = torch.cuda.Event(enable_timing=True, external=True)
    event.record(stream)
    _marks.append((_current, name, stream.cuda_stream, event))
    if _current == 41 and name == "post_done":
        _generation.fill_(1)
        _current = None


def intervals(markers):
    rows = []
    for a, b in itertools.pairwise(markers):
        layer, left, s, event = a
        other, right, u, end = b
        if layer != other and other != layer + 1:
            continue
        if s != u:
            rows.append([layer, left, right, None])
            continue
        value = 1000 * event.elapsed_time(end)
        if not math.isfinite(value) or value < 0:
            raise ValueError("Invalid graph interval")
        rows.append([layer, left, right, value])
    return rows


def snapshot(batch, dummy_run, is_profile):
    import torch

    global _count, _armed
    if (
        dummy_run
        or is_profile
        or _count >= SAMPLES
        or batch.num_reqs != N
        or batch.num_tokens != N * WIDTH
        or batch.num_tokens_after_padding != N * WIDTH
        or torch.cuda.is_current_stream_capturing()
    ):
        return
    if _generation is None or not _marks:
        return
    path = Path(__file__).with_name("diagnostics")
    if not _armed:
        if not (path / "arm").is_file():
            return
        _generation.zero_()
        _armed = True
        return
    # Reading the counter synchronizes with the last target layer only on
    # the diagnostic trial. A stale captured graph must never be counted.
    if int(_generation.item()) != 1:
        return
    _generation.zero_()
    torch.cuda.synchronize()
    rank = torch.distributed.get_rank()
    rows = intervals(_marks)
    data = {
        "rank": rank,
        "sample": _count,
        "markers": [[i, n, s] for i, n, s, e in _marks],
        "num_reqs": N,
        "rows": N * WIDTH,
        "intervals_us": rows,
    }
    with (path / f"rank{rank}_{_count:02d}.json").open("x") as f:
        json.dump(data, f)
    _count += 1
