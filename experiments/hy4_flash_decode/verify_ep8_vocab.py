# SPDX-License-Identifier: Apache-2.0
"""Isolated DP8 DFly head test. This module never installs a model hook."""

import argparse
import datetime
import json
import os
import statistics
import sys
from pathlib import Path

VOCAB = 120832
K = 3072


def top_pair(t, logits):
    # The local column fits exactly in FP32. torch.max picks the first tied id.
    best, idx = logits.max(-1)
    return t.stack((best, idx.float()), -1).contiguous()


def recover(t, all_pairs, rank, width):
    parts, queries, dim = all_pairs.shape
    if (
        parts not in (2, 4, 8)
        or not 0 <= rank < parts
        or queries % parts
        or width <= 0
        or width >= 1 << 24
        or not queries
        or dim != 2
        or all_pairs.dtype != t.float32
    ):
        raise ValueError("Invalid ordered vocabulary shards")
    n = queries // parts
    candidates = all_pairs[:, rank * n : (rank + 1) * n, :]
    # The first equal score wins here too. Global contiguous id order follows rank order.
    winners = candidates[:, :, 0].argmax(0)
    offsets = candidates[:, :, 1].gather(0, winners[None, :]).view(n)
    return winners * width + offsets.long()


def cooperative(t, dist, x, local_w, group, rank, parts):
    m = x.shape[0]
    joined = x.new_empty((parts * m, K))
    dist.all_gather_into_tensor(joined, x, group=group)
    logits = t.mm(joined, local_w.t(), out_dtype=t.float32)
    pairs = top_pair(t, logits)
    recv = pairs.new_empty((parts * parts * m, 2))
    dist.all_gather_into_tensor(recv, pairs, group=group)
    ids = recover(t, recv.view(parts, -1, 2), rank, VOCAB // parts)
    return ids, logits


def capture(t, fn):
    for _ in range(5):
        fn()
    t.cuda.synchronize()
    graph = t.cuda.CUDAGraph()
    with t.cuda.graph(graph, stream=t.cuda.current_stream()):
        out = fn()
    return graph, out


def clock(t, replay, repeat):
    a, b = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(repeat):
        replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b) * 1000 / repeat


def perf(t, dist, base, new):
    times = [[], []]
    worst = [[], []]
    for i in range(10):
        for k in (i % 2, 1 - i % 2):
            call = (base, new)[k].replay
            dist.barrier()
            for _ in range(5):
                call()
            value = clock(t, call, 25)
            times[k].append(value)
            tick = t.tensor([value], dtype=t.float32, device="cuda")
            dist.all_reduce(tick, op=dist.ReduceOp.MAX)
            worst[k].append(tick.item())
    return {
        "local_us": [statistics.median(x) for x in times],
        "max8_us": [statistics.median(x) for x in worst],
    }


def check(t, d, m, group, parts, rank, head, shard, layout):
    local = rank % parts
    x = t.zeros((m, K), device="cuda", dtype=t.bfloat16)

    def control():
        logits = head.project(x)
        return logits.argmax(-1), logits

    a, (a_id, a_log) = capture(t, control)
    b, (b_id, b_log) = capture(
        t, lambda: cooperative(t, d, x, shard, group, local, parts)
    )
    labels = []
    generator = t.Generator(device=x.device).manual_seed(3910 + rank + 16 * m)
    for i in range(12):
        if i == 0:
            x.zero_()
        elif i == 1:
            x.fill_(1.0)
        elif i == 2:
            x.copy_(head.source[rank * m : (rank + 1) * m])
        elif i == 3:
            x.zero_()
            x[:, 0] = 1.0
        else:
            x.normal_(0, 2.0 ** ((i % 5) - 2), generator=generator)
        a.replay()
        b.replay()
        # All reference columns must agree with the candidate. This all-gather
        # is for validation only and does not occur in a timed replay.
        ref = a_log.new_empty((m * parts, VOCAB))
        d.all_gather_into_tensor(ref, a_log, group=group)
        expected = ref.chunk(parts, 1)[local]
        if not (t.isfinite(expected).all() and t.isfinite(b_log).all()):
            raise RuntimeError("Nonfinite logits")
        labels.append(
            [
                int((a_id != b_id).sum()),
                int((expected.view(t.int32) != b_log.view(t.int32)).sum()),
                float((expected - b_log).abs().max()),
            ]
        )
    mismatch = t.tensor(labels, dtype=t.float64, device=x.device).amax(dim=0)
    d.all_reduce(mismatch, op=d.ReduceOp.MAX)
    report = {
        "rank": rank,
        "parts": parts,
        "rows": m,
        "layout": layout,
        "errors": mismatch.tolist(),
    }
    report.update(perf(t, d, a, b))
    report["strict"] = not any(report["errors"])
    return report


def main(args):
    import torch as t
    import torch.distributed as d
    from safetensors import safe_open

    root = args.src.resolve() / "hcu_vllm_das/models/hy_v4_flash"
    sys.path.insert(0, str(root))
    from lm76.runtime76 import Head

    rank = int(os.environ["LOCAL_RANK"])
    if (
        int(os.environ["WORLD_SIZE"]) != 8
        or int(os.environ["RANK"]) != rank
        or t.cuda.device_count() != 8
    ):
        raise RuntimeError("Use one isolated 8-card group on one host")
    t.cuda.set_device(rank)
    d.init_process_group(backend="nccl", timeout=datetime.timedelta(seconds=100))
    try:
        path = args.model
        names = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        file = (path / names["lm_head.weight"]).resolve(strict=True)
        if not file.is_relative_to(path.resolve()):
            raise ValueError("Unexpected shard")
        with t.inference_mode(), t.cuda.stream(t.cuda.Stream()):
            with safe_open(file, framework="pt", device="cpu") as f:
                full = f.get_tensor("lm_head.weight").to(device="cuda").contiguous()
            if full.dtype != t.bfloat16 or full.shape != (VOCAB, K):
                raise ValueError("Wrong shared head")
            head = Head(full)
            out = args.out / f"head_{rank}.jsonl"
            with out.open("x") as fp:
                for parts in args.parts:
                    group = None
                    for i in range(0, 8, parts):
                        ranks = list(range(i, i + parts))
                        new = d.new_group(
                            ranks,
                            backend="nccl",
                            timeout=datetime.timedelta(seconds=100),
                        )
                        if rank in ranks:
                            group = new
                    if group is None or d.get_rank(group) != rank % parts:
                        raise RuntimeError("Incorrect group order")
                    for layout in ("TN", "NN"):
                        shard = full.chunk(parts)[rank % parts]
                        if layout == "NN":
                            shard = shard.t().contiguous().t()
                        for m in args.rows:
                            result = check(
                                t, d, m, group, parts, rank, head, shard, layout
                            )
                            if rank == 0:
                                print("HEAD_MAX", result, flush=True)
                            fp.write(json.dumps(result, allow_nan=False) + "\n")
                            fp.flush()
                        del shard
                    d.barrier()
            t.cuda.synchronize()
            head.close()
    finally:
        d.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--parts", type=int, nargs="+", choices=[2, 4, 8], default=[8, 4, 2])
    p.add_argument(
        "--rows", type=int, nargs="+", choices=[1, 2, 4, 6, 8], default=[2, 4, 8]
    )
    main(p.parse_args())
