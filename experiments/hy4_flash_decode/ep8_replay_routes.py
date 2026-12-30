# SPDX-License-Identifier: Apache-2.0
"""Replay split-64 routing load on unseen steps. No online change to router choices."""

import argparse
import hashlib
import json
from pathlib import Path


def read(root):
    import numpy as np

    # Verify one complete data group. Check against cumulative deltas so
    # a capture/warm-up frame cannot be silently counted as a measured step.
    total = np.zeros((41, 512), dtype=np.int64)
    group = None
    fingerprints = []
    for kind in ("counts", "steps", "ready", "padding"):
        suffix = "npz" if kind == "steps" else "json"
        expected = {f"rank_{r:02d}.{suffix}" for r in range(8)}
        if {f.name for f in (root / kind).iterdir()} != expected:
            raise ValueError(f"Missing or mixed {kind} ranks")
    if (root / "errors").exists():
        raise ValueError("Failed snapshot")
    for rank in range(8):
        key = f"rank_{rank:02d}"

        def doc(path, rank=rank):
            raw = path.read_bytes()
            fingerprints.append(hashlib.sha256(raw).hexdigest())
            row = json.loads(raw)
            if type(row.get("rank")) is not int or row["rank"] != rank:
                raise ValueError("Wrong rank in route snapshot")
            return row

        ready = doc(root / "ready" / (key + ".json"))
        pad = doc(root / "padding" / (key + ".json"))
        c = doc(root / "counts" / (key + ".json"))
        if ready["role"] != "d" or c["role"] != "d" or c["model_type"] != "hy_v4_flash":
            raise ValueError("Wrong model or role")
        path = root / "steps" / (key + ".npz")
        fingerprints.append(hashlib.sha256(path.read_bytes()).hexdigest())
        with np.load(path, allow_pickle=False) as data:
            n = int(data["iterations"].item())
            if (
                data["rank"].item() != rank
                or n < 1
                or data["counts"].dtype != np.uint16
            ):
                raise ValueError("Invalid step record")
            if data["counts"].shape != (41, min(n, 512), 513):
                raise ValueError("Invalid step geometry")
            a = data["counts"].astype(np.int32)
        v = np.asarray(c["counts"])
        b = np.asarray(pad["slots"])
        if (
            v.shape != (41, 512)
            or b.shape != (41,)
            or v.dtype.kind != "i"
            or b.dtype.kind != "i"
            or v.min() < 0
            or b.min() < 0
        ):
            raise ValueError("Invalid counter values")
        bins = np.column_stack((b, v))
        measured = a.sum(1, dtype=np.int64)
        if np.any(measured > bins) or (n <= 512 and np.any(measured != bins)):
            raise ValueError("Window counters disagree with cumulative routing")
        counts = a[:, :, 1:].sum(2)
        if (
            np.any(counts != counts[0])
            or np.any(counts % 16)
            or np.any(a.sum(2) > 128 * 16)
            or np.any(a.sum(2) % 16)
            or np.any(a[:, :, 1:].max(2) > counts // 16)
            or np.any(v.sum(1) != v[0].sum())
            or np.any(v.sum(1) % 16)
        ):
            raise ValueError("Steps disagree across layers or violate top-16")
        if group is None:
            iters = n
            group = np.zeros_like(a)
        if iters != n:
            raise ValueError("Ranks are not step aligned")
        total += v
        group += a
    if not np.all(total.sum(1) > 0):
        raise ValueError("No real routes")
    return (
        group[:, :, 1:],
        total,
        hashlib.sha256("".join(fingerprints).encode()).hexdigest(),
    )


def validate_rows(rows):
    if len(rows) != 41 or any(
        len(row) != 512
        or any(type(i) is not int for i in row)
        or sorted(row) != list(range(512))
        for row in rows
    ):
        raise ValueError("Expected 41 independent permutations of 512 expert slots")


def metrics(counts, rows):
    import numpy as np

    validate_rows(rows)
    vals = {}
    # Each sample has all ranks in the same generation step. Do not pool
    # histogram totals before computing per-layer peaks.
    for name, span in (("routes", 1), ("tiles16", 16), ("splits64", 64)):
        per = []
        for x, perm in zip(counts, rows, strict=True):
            cost = (x + span - 1) // span
            per.append(cost[:, perm].reshape(len(x), 8, 64).sum(-1).max(-1))
        a = np.array(per)
        vals[name] = {
            "mean_step_peak": float(a.sum(0).mean()),
            "p95_step_peak": float(np.percentile(a.sum(0), 95)),
        }
    return vals


def balanced(x):
    import numpy as np

    # Use only the fit window. Mix token load, 16-row alignment cost and
    # split-64 blocks at equal aggregate weight for one additional candidate.
    raw = x.sum(axis=0, dtype=np.int64)
    tiles = ((x + 15) // 16).sum(0, dtype=np.int64)
    blocks = ((x + 63) // 64).sum(0, dtype=np.int64)
    v = np.stack((raw, tiles, blocks))
    w = v / np.maximum(v.sum(1, keepdims=True), 1)
    order = np.argsort(-w.sum(0), kind="stable")
    bins = [[] for _ in range(8)]
    load = np.zeros((3, 8))
    for i in order:
        a = int(
            np.argmin(
                np.where(
                    [len(b) < 64 for b in bins],
                    np.sum((load + w[:, i, None]) ** 2, axis=0),
                    np.inf,
                )
            )
        )
        bins[a].append(int(i))
        load[:, a] += w[:, i]
    return [i for b in bins for i in sorted(b)]


def fit(counts, placement):
    import numpy as np

    steps = counts.shape[1]
    if steps < 48:
        raise ValueError("Need at least 48 aligned frames")
    # Reserve the last quarter before selecting candidate layouts.
    cut = steps * 3 // 4
    fit_x = counts[:, :cut]
    test = counts[:, cut:]
    if np.any(fit_x.sum((1, 2)) <= 0) or np.any(test.sum((1, 2)) <= 0):
        raise ValueError("Empty training or held-out split")
    layouts = {
        "identity": [list(range(512)) for _ in range(41)],
        "histogram": placement(fit_x.sum(1, dtype=np.int64).tolist(), "d", 8)[0][
            "physical_to_logical_map"
        ],
        "tiles": [balanced(x) for x in fit_x],
    }
    stats = {name: metrics(fit_x, rows) for name, rows in layouts.items()}

    def cost(name):
        return sum(
            stats[name][k]["mean_step_peak"] / stats["identity"][k]["mean_step_peak"]
            for k in stats[name]
        )

    best = min(layouts, key=cost)
    report = {
        "train": stats,
        "steps": steps,
        "fit_steps": cut,
        "selected_from_training": best,
        "held_out": {name: metrics(test, rows) for name, rows in layouts.items()},
    }
    return layouts, report


def main(source, out, planner):
    import runpy

    counts, total, digest = read(source)
    plan = runpy.run_path(str(planner))["_plan"]
    layouts, report = fit(counts, plan)
    report.update(
        sources_sha256=digest,
        all_routes=int(total.sum()),
        estimates_only=True,
        files={},
    )
    out.mkdir(parents=True, exist_ok=False)
    for name, rows in layouts.items():
        validate_rows(rows)
        doc = {
            "format": "hy4_flash_static_v1",
            "role": "d",
            "model_type": "hy_v4_flash",
            "ep_size": 8,
            "layer_indices": list(range(1, 42)),
            "num_logical_experts": 512,
            "num_redundant_experts": 0,
            "physical_to_logical_map": rows,
        }
        raw = (json.dumps(doc, separators=(",", ":")) + "\n").encode()
        (out / (name + ".json")).write_bytes(raw)
        report["files"][name] = hashlib.sha256(raw).hexdigest()
    (out / "report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n"
    )
    print(report["selected_from_training"], report["held_out"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--plugin", type=Path, default=Path("lr98"))
    args = p.parse_args()
    main(
        args.source,
        args.out,
        args.plugin / "hcu_vllm_das/models/hy_v4_flash/flash_static_calibration.py",
    )
