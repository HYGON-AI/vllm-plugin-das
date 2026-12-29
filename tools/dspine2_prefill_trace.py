# SPDX-License-Identifier: Apache-2.0
"""Convert a completed producer trace to one CSV row per contiguous prefill."""

import argparse
import csv
import json
from pathlib import Path
import sys


def parse(path, rank):
    inflight, requests = {}, {}
    steps = 0
    for line in path.read_text().splitlines():
        kind, t, key, *data = json.loads(line)
        if kind == "enqueue":
            requests[key] = dict(
                rank=rank, request_id=key, enqueue=t, length=data[0], chunks=[]
            )
        elif kind == "batch":
            waiting, chunks = data
            if key in inflight:
                raise ValueError(f"duplicate batch in {path}")
            steps += 1
            inflight[key] = (t, steps, waiting, chunks)
        else:
            if kind != "done":
                raise ValueError(f"unknown event: {kind}")
            sent, step, waiting, chunks = inflight.pop(key)
            size = sum(n for _, _, n in chunks)
            for rid, start, n in chunks:
                r = requests[rid]
                if start >= r["length"]:
                    continue
                r["chunks"].append(
                    dict(
                        step=step,
                        start=start,
                        n=n,
                        waiting=waiting,
                        batch_tokens=size,
                        sent=sent,
                        ready=t,
                        updated=data[0],
                    )
                )
    return list(requests.values())


def summarize(r):
    chunks = r["chunks"]
    if (
        not chunks
        or chunks[-1]["start"] + chunks[-1]["n"] != r["length"]
        or any(a["start"] + a["n"] != b["start"] for a, b in zip(chunks, chunks[1:]))
    ):
        raise ValueError("incomplete or replayed prefill")
    start = chunks[0]["sent"]
    end = chunks[-1]["ready"]
    gaps = sum(max(b["sent"] - a["ready"], 0) for a, b in zip(chunks, chunks[1:]))
    return dict(
        rank=r["rank"],
        enqueue_ns=r["enqueue"],
        request_id=r["request_id"],
        prompt=r["length"],
        hit=chunks[0]["start"],
        num_chunks=len(chunks),
        queue_ms=(start - r["enqueue"]) / 1e6,
        service_ms=(end - start) / 1e6,
        gaps_ms=gaps / 1e6,
        engine_ms=(end - r["enqueue"]) / 1e6,
        sizes=" ".join(str(c["n"]) for c in chunks),
        batch_tokens=" ".join(str(c["batch_tokens"]) for c in chunks),
        waiting=" ".join(str(c["waiting"]) for c in chunks),
        step_ids=" ".join(str(c["step"]) for c in chunks),
        outstanding_ms=" ".join(
            f"{(c['ready'] - c['sent']) / 1e6:.3f}" for c in chunks
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "files", type=Path, nargs="+", help="prefill-<rank>-<pid>.jsonl"
    )
    args = parser.parse_args()
    writer = None
    for path in args.files:
        rank = int(path.stem.split("-")[1])
        skipped = 0
        for req in parse(path, rank):
            try:
                row = summarize(req)
            except ValueError:
                skipped += 1
                continue
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
        if skipped:
            print(
                f"{path}: skipped {skipped} incomplete or replayed prefills",
                file=sys.stderr,
            )


if __name__ == "__main__":
    main()
