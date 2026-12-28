# SPDX-License-Identifier: Apache-2.0
"""Build a HY4 Flash EP8/EP16 placement from logical routing counts.

Each map row is indexed by physical slot, with 512 / EP slots per rank.
There is no expert replication. The summary estimates load on the captured
requests only. This module uses the Python standard library.
"""
import hashlib
import json
import os
import tempfile
import time
from itertools import accumulate
from pathlib import Path


MODEL_TYPE = "hy_v4_flash"
LAYER_INDICES = tuple(range(1, 42))
EP_SIZE = 16
NUM_EXPERTS = 512
IDENTITY = tuple(range(NUM_EXPERTS))


def _validate_ep_size(role, ep_size):
    if type(ep_size) is not int or ep_size not in (4, 8, 16) or (role == "d" and ep_size != 16):
        raise ValueError("Flash calibration supports P EP4/EP8/EP16 or D EP16")


def _merge_counts(paths, role, ep_size=EP_SIZE):
    if role not in ("p", "d"):
        raise ValueError("role must be p or d")
    _validate_ep_size(role, ep_size)
    if len(paths) != ep_size:
        raise ValueError(f"expected exactly {ep_size} rank files, got {len(paths)}")
    merged = [[0] * NUM_EXPERTS for _ in LAYER_INDICES]
    sources = {}
    for path in paths:
        raw = path.read_bytes()
        try:
            doc = json.loads(raw)
        except ValueError as exc:
            raise ValueError(f"{path}: invalid JSON") from exc
        if not isinstance(doc, dict) or doc.get("model_type") != MODEL_TYPE:
            raise ValueError(f"{path}: expected model_type={MODEL_TYPE}")
        if doc.get("role") != role:
            raise ValueError(f"{path}: expected role={role}")
        rank = doc.get("rank")
        if type(rank) is not int or not 0 <= rank < ep_size or rank in sources:
            raise ValueError(f"{path}: invalid or duplicate rank {rank!r}")
        counts = doc.get("counts")
        if not isinstance(counts, list) or len(counts) != len(LAYER_INDICES):
            raise ValueError(f"{path}: expected counts for layers 1..41")
        if "layer_indices" in doc and doc["layer_indices"] != list(LAYER_INDICES):
            raise ValueError(f"{path}: expected layer_indices 1..41 in order")
        total = 0
        for layer, row, target in zip(LAYER_INDICES, counts, merged):
            if not isinstance(row, list) or len(row) != NUM_EXPERTS:
                raise ValueError(f"{path}: layer {layer} must have {NUM_EXPERTS} counts")
            for expert, count in enumerate(row):
                if type(count) is not int or count < 0:
                    raise ValueError(
                        f"{path}: layer {layer} expert {expert} needs a nonnegative integer")
                target[expert] += count
                total += count
        sources[rank] = dict(rank=rank, file=path.name, routes=total,
                             sha256=hashlib.sha256(raw).hexdigest())
    missing = [layer for layer, row in zip(LAYER_INDICES, merged) if not any(row)]
    if missing:
        raise ValueError(f"no observed routes for layers {missing}")
    return merged, [sources[rank] for rank in range(ep_size)]


def _loads(row, counts, ep_size=EP_SIZE):
    local_experts = NUM_EXPERTS // ep_size
    return [sum(counts[e] for e in row[i:i + local_experts])
            for i in range(0, NUM_EXPERTS, local_experts)]


def _peaks(loads):
    # Each prefix is the total load of the k most loaded ranks.
    return list(accumulate(sorted(loads, reverse=True)))


def _placement(counts, cumulative, ep_size=EP_SIZE):
    """Keep identity unless we can improve load without worsening any top-k sum."""
    local_experts = NUM_EXPERTS // ep_size
    old = _loads(IDENTITY, counts, ep_size)
    if max(old) - min(old) <= 1:
        return list(IDENTITY)
    # Each round assigns one expert per rank. Break ties in favour of the
    # least loaded ranks so successive layers don't all favour rank zero.
    order = sorted(IDENTITY, key=counts.__getitem__, reverse=True)
    priority = sorted(range(ep_size), key=cumulative.__getitem__)
    bins = [[] for _ in range(ep_size)]
    loads = [0] * ep_size
    for start in range(0, NUM_EXPERTS, ep_size):
        ranks = sorted(priority, key=loads.__getitem__)
        for rank, expert in zip(ranks, order[start:start + ep_size]):
            bins[rank].append(expert)
            loads[rank] += counts[expert]
    before, after = _peaks(old), _peaks(loads)
    if before == after or any(new > prev for new, prev in zip(after, before)):
        bins = [list(IDENTITY[i:i + local_experts])
                for i in range(0, NUM_EXPERTS, local_experts)]
        loads = old

    # A swap transfers delta from the heaviest rank to the lightest.
    # 0 < delta < gap strictly decreases the sum of squares while keeping
    # every top-k sum nonincreasing. Bound CPU work for noisy histograms.
    for _ in range(64):
        high = max(range(ep_size), key=loads.__getitem__)
        low = min(range(ep_size), key=loads.__getitem__)
        gap = loads[high] - loads[low]
        if gap <= 1:
            break
        best_gain = 0
        for i, a in enumerate(bins[high]):
            for j, b in enumerate(bins[low]):
                delta = counts[a] - counts[b]
                gain = delta * (gap - delta)
                if gain > best_gain:
                    best_gain = gain
                    best = i, j, delta
        if best_gain == 0:
            break
        i, j, delta = best
        bins[high][i], bins[low][j] = bins[low][j], bins[high][i]
        loads[high] -= delta
        loads[low] += delta
    return [expert for group in bins for expert in sorted(group)]


def _plan(merged, role, ep_size=EP_SIZE):
    _validate_ep_size(role, ep_size)
    rows, layers = [], []
    cumulative = [0] * ep_size
    local_experts = NUM_EXPERTS // ep_size
    for layer, counts in zip(LAYER_INDICES, merged):
        row = _placement(counts, cumulative, ep_size)
        old, new = _loads(IDENTITY, counts, ep_size), _loads(row, counts, ep_size)
        if sorted(row) != list(IDENTITY) or any(
                b > a for a, b in zip(_peaks(old), _peaks(new))):
            raise RuntimeError(f"invalid R0 placement at layer {layer}")
        rows.append(row)
        cumulative = [a + b for a, b in zip(cumulative, new)]
        total = sum(counts)
        layers.append(dict(
            layer=layer, routes=total,
            identity_rank_load=old, proposed_rank_load_estimate=new,
            identity_max_over_mean=max(old) * ep_size / total,
            proposed_max_over_mean_estimate=max(new) * ep_size / total,
            moved_experts=sum(slot // local_experts != expert // local_experts
                              for slot, expert in enumerate(row)),
        ))
    plan = dict(format="hy4_flash_static_v1", role=role, model_type=MODEL_TYPE,
                num_logical_experts=NUM_EXPERTS, num_redundant_experts=0,
                ep_size=ep_size, layer_indices=list(LAYER_INDICES),
                physical_to_logical_map=rows)
    return plan, layers


def _write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    f = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with f:
            f.write(data)
        os.replace(f.name, path)
    finally:
        Path(f.name).unlink(missing_ok=True)


def calibrate(input_dir, role, output, *, ep_size=EP_SIZE, source_ep_size=None):
    """Plan for EP size using measured routes from EP8 or EP16 workers.

    Expert IDs are logical and global, so their aggregate counts remain
    usable when planning a different number of physical ranks. The summary
    records both topologies; a cross-topology plan is an estimate until run.
    """
    start = time.perf_counter()
    _validate_ep_size(role, ep_size)
    if source_ep_size is None:
        source_ep_size = ep_size
    _validate_ep_size(role, source_ep_size)
    output = Path(output).absolute()
    summary_path = output.with_suffix(".summary.json")
    paths = sorted(p for p in Path(input_dir).absolute().glob("*.json")
                   if p not in (output, summary_path))
    merged, sources = _merge_counts(paths, role, source_ep_size)
    loaded = time.perf_counter()
    plan, layers = _plan(merged, role, ep_size)
    elapsed = time.perf_counter()
    data = (json.dumps(plan, separators=(",", ":")) + "\n").encode()
    routes = sum(layer["routes"] for layer in layers)
    old = sum(max(layer["identity_rank_load"]) for layer in layers)
    new = sum(max(layer["proposed_rank_load_estimate"]) for layer in layers)
    metrics = dict(
        routes=routes, changed_layers=sum(bool(layer["moved_experts"]) for layer in layers),
        identity_weighted_max_over_mean=old * ep_size / routes,
        proposed_weighted_max_over_mean_estimate=new * ep_size / routes,
        estimated_peak_sum_reduction=1 - new / old,
        read_merge_ms=1000 * (loaded - start), plan_ms=1000 * (elapsed - loaded),
    )
    summary = dict(role=role, ep_size=ep_size, source_ep_size=source_ep_size,
                   cross_topology_estimate=source_ep_size != ep_size,
                   model_type=MODEL_TYPE, proposed_load_is_measured=False,
                   plan_sha256=hashlib.sha256(data).hexdigest(), sources=sources,
                   metrics=metrics, layers=layers)
    _write_atomic(summary_path, (json.dumps(summary, indent=2) + "\n").encode())
    _write_atomic(output, data)
    return dict(output=str(output), summary=str(summary_path), role=role,
                ep_size=ep_size, source_ep_size=source_ep_size,
                sha256=summary["plan_sha256"], **metrics)
