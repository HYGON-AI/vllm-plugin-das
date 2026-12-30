# SPDX-License-Identifier: Apache-2.0
"""Offline audit and startup checks for the gfx938 Flash EP8 direct path."""

import argparse
import json
import os
from pathlib import Path

# DFly5 performs one target row and five draft verification rows per sequence.
ROWS = tuple(range(6, 49, 6))
CASES = tuple((n, "spread") for n in ROWS) + (
    (6, "single"),
    (12, "skew"),
    (24, "holes"),
    (36, "tail"),
    (48, "skew"),
    (48, "idle"),
)


def log(rank, layer, kind, rows):
    folder = Path(os.environ["HY4_EP8_CHECK_ROOT"])
    record = {
        "rank": rank,
        "layer": layer,
        "kind": kind,
        "rows": rows,
        "variant": int(os.getenv("DG_HY41_EP8_TAIL", "5")),
    }
    # One append-only file per rank. Never write on graph replay.
    with (folder / f"ep{rank}.jsonl").open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(record, separators=(",", ":")) + "\n")


def capture(rank, layer, n):
    log(rank, layer, "capture", n)


def inputs(torch, rank, plan, x, logical, weights):
    dev = x.device
    active = torch.ones((48, 1), device=dev, dtype=torch.bool)
    route = (
        torch.arange(16, dtype=torch.long, device=dev)[None, :]
        .expand(48, 16)
        .contiguous()
    )
    row = torch.arange(48, device=dev).view(-1, 1)
    for n, kind in CASES:
        mask = active
        ids = logical
        if kind == "skew":
            ids = route
        elif kind == "single":
            mask = active if rank == 0 else ~active
        elif kind == "holes":
            mask = (row + rank) % 3 != 0
        elif kind == "tail":
            mask = row < n - 3 * rank
        elif kind == "idle":
            mask = ~active
        yield x[:n], ids[:n], weights[:n], (mask[:n], plan)


def qualify(self, ep, plan, x, logical, weights):
    import torch

    if torch.cuda.is_current_stream_capturing() or ep.world_size != 8:
        raise ValueError("Require pre-capture eight-rank replay")
    if x.shape != (48, 1536) or logical.shape != (48, 16) or weights.shape != (48, 16):
        raise ValueError("Invalid probe geometry")
    if (
        os.environ.get("DG_HY41_EP8_TAIL") != "5"
        or os.environ.get("DG_HY41_EP8_COOP_A") != "1"
    ):
        raise RuntimeError("Expected LDS setup before qualification")
    batch = list(inputs(torch, ep.rank_in_group, plan, x, logical, weights))

    def sweep():
        return [self.run(h, i, w, wire=wire).clone() for h, i, w, wire in batch]

    # Compare the two paths from the same binary in identical collective order.
    # The earlier full DeepEP and COOP_A=0 checks remain intact.
    torch.cuda.synchronize()
    try:
        os.environ["DG_HY41_EP8_TAIL"] = "3"
        before = sweep()
        torch.cuda.synchronize()
    finally:
        os.environ["DG_HY41_EP8_TAIL"] = "5"
    after = sweep()
    torch.cuda.synchronize()
    ok = torch.stack(
        [
            (a.view(torch.int16) == b.view(torch.int16)).all() & torch.isfinite(b).all()
            for a, b in zip(before, after, strict=True)
        ]
    ).to(torch.int32)
    torch.distributed.all_reduce(
        ok, op=torch.distributed.ReduceOp.MIN, group=ep.device_group
    )
    failed = [CASES[j] for j, value in enumerate(ok.tolist()) if value != 1]
    if failed:
        raise RuntimeError(
            f"EP8 topology or output differs between variants 3 and 5: {failed}"
        )
    log(ep.rank_in_group, self._probe_layer, "qualified", CASES)


def audit(directory, *, capture_rows=ROWS, variant=5):
    import re

    rows = set(capture_rows)
    if not rows or not rows.issubset(ROWS) or variant not in (3, 5):
        raise ValueError("Invalid captured rows")
    required = set(range(1, 42))
    for rank in range(8):
        marked = set()
        captured = set()
        file = directory / f"ep{rank}.jsonl"
        for line in file.read_text().splitlines():
            record = json.loads(line)
            match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$", record["layer"])
            if (
                not match
                or int(match[1]) not in required
                or record["rank"] != rank
                or record["variant"]
                != (5 if record["kind"] == "qualified" else variant)
            ):
                raise ValueError("Unexpected layer, rank or implementation")
            layer = int(match[1])
            if record["kind"] == "qualified":
                if layer in marked or record["rows"] != [list(s) for s in CASES]:
                    raise ValueError("Mixed attempts or insufficient dispatch coverage")
                marked.add(layer)
            elif record["kind"] == "capture":
                n = record["rows"]
                if layer not in marked or n not in ROWS or (layer, n) in captured:
                    raise ValueError("Unexpected graph marker")
                captured.add((layer, n))
            else:
                raise ValueError("Unknown event")
        if marked != required or not {(i, n) for i in required for n in rows}.issubset(
            captured
        ):
            raise ValueError(f"Incomplete EP8 proof for rank {rank}")
    return {
        "ranks": 8,
        "layers": len(required),
        "cases": len(CASES),
        "capture_rows": sorted(rows),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--variant", type=int, choices=(3, 5), default=5)
    args = parser.parse_args()
    print(json.dumps(audit(args.directory, variant=args.variant)))
