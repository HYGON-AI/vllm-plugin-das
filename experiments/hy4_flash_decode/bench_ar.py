# SPDX-License-Identifier: Apache-2.0
"""Probe TP all-reduce with alternating HCU graph replay, outside the server."""

import argparse
import contextlib
import json
import os
import statistics
from datetime import timedelta


def assess(inputs, outputs):
    """Count deviations from a CPU double sum rounded once to the output dtype."""
    import torch

    if not inputs or any(
        x.shape != inputs[0].shape
        or x.dtype != torch.bfloat16
        or x.device.type != "cpu"
        for x in (*inputs, *outputs.values())
    ):
        raise ValueError("Need matching host BF16 data")
    oracle = torch.stack(inputs).double().sum(0).bfloat16()
    return {
        key: {
            "mismatch": int(torch.count_nonzero(t != oracle)),
            "max_abs": (t.float() - oracle.float()).abs().max().item(),
        }
        for key, t in outputs.items()
    }


def dispatch_info(impl):
    configured = os.environ.get("AITER_AR_SMALL_MESSAGE", "off").strip().lower()
    actual = impl.small_ar_mode
    if actual != configured:
        raise ValueError(f"Requested {configured}, active {actual}")
    cap = min(impl.max_size // 2, impl._all_reduce_max_size)
    if "AITER_AR_MAX_SIZE_MB" in os.environ:
        requested = int(os.environ["AITER_AR_MAX_SIZE_MB"]) * 2**20
        if cap != requested:
            raise ValueError("AITER AR threshold is limited by the IPC buffer")
    return {"mode": actual, "max_bytes": cap, "transport": impl.transport}


def main(chain, diagnose=False, wide=False):
    rows = (4, 12, 24, 32, 48, 64)
    if wide:
        from stage_wide_ar import M

        rows = M
        if not diagnose or chain != 16 or os.environ.get("WORLD_SIZE") != "4":
            raise ValueError("Use four cards, --chain 16 and --diagnose")
    import hashlib

    failed = []
    import torch
    from torch import distributed as dist
    from vllm.distributed.device_communicators.aiter_custom_all_reduce import (
        AiterCustomAllreduce,
    )
    from vllm.distributed.device_communicators.pynccl import PyNcclCommunicator

    n = int(os.environ["WORLD_SIZE"])
    r = int(os.environ["LOCAL_RANK"])
    if not torch.version.hip or torch.cuda.device_count() != n or n not in (2, 4):
        raise ValueError("Require 2 or 4 dedicated HCUs")
    torch.cuda.set_device(r)
    dev = torch.device("cuda", r)
    props = torch.cuda.get_device_properties(dev)
    if props.gcnArchName.split(":")[0] != "gfx938" or props.multi_processor_count != 64:
        raise ValueError("Unqualified device")
    dist.init_process_group("gloo", timeout=timedelta(seconds=90))
    nc, ar = None, None
    try:
        group = dist.group.WORLD
        nc = PyNcclCommunicator(group, dev)
        ar = AiterCustomAllreduce(group, dev)
        if nc.disabled or ar.disabled:
            raise RuntimeError("Unavailable communicator")
        info = dispatch_info(ar.aiter_ca)
        settings = [None] * n
        dist.all_gather_object(settings, info)
        if not all(item == info for item in settings):
            raise ValueError("Inconsistent AITER protocol across ranks")
        functions = {"rccl": nc.all_reduce, "aiter": ar.custom_all_reduce}
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for m in rows:
                for h in (1536, 3072):
                    x = torch.empty((m, h), dtype=torch.bfloat16, device=dev)
                    if not ar.should_custom_ar(x):
                        raise ValueError((m, h))
                    torch.manual_seed(1033 + r)
                    x.normal_()
                    graphs = {}
                    outputs = {}
                    for name, fn in functions.items():
                        for _ in range(5):
                            fn(x)
                        stream.synchronize()
                        dist.barrier()
                        graph = torch.cuda.CUDAGraph()
                        ctx = (
                            ar.capture()
                            if name == "aiter"
                            else contextlib.nullcontext()
                        )
                        with ctx, torch.cuda.graph(graph, stream=stream):
                            for _ in range(chain):
                                out = fn(x)
                        graphs[name] = graph
                        outputs[name] = out
                    samples = {name: [] for name in graphs}
                    diagnostic = []
                    exact = True
                    max_diff = 0.0
                    for rep in range(10):
                        if rep == 0:
                            x.fill_(r + 1)
                        else:
                            x.normal_()
                        for name in (
                            list(graphs) if rep % 2 == 0 else list(graphs)[::-1]
                        ):
                            g = graphs[name]
                            for _ in range(3):
                                g.replay()
                            stream.synchronize()
                            dist.barrier()
                            a, b = (
                                torch.cuda.Event(enable_timing=True),
                                torch.cuda.Event(enable_timing=True),
                            )
                            a.record()
                            for _ in range(64):
                                g.replay()
                            b.record()
                            b.synchronize()
                            costs = [None] * n
                            dist.all_gather_object(
                                costs, a.elapsed_time(b) * 1000 / (64 * chain)
                            )
                            if rep:
                                samples[name].append(max(costs))
                        ref, candidate = outputs.values()
                        if rep == 0 and not (
                            torch.all(ref == n * (n + 1) // 2)
                            and torch.equal(ref, candidate)
                        ):
                            raise ValueError("Constant input graph replay failed")
                        if not (
                            torch.isfinite(ref).all()
                            and torch.isfinite(candidate).all()
                        ):
                            raise ValueError("Non-finite output")
                        max_diff = max(
                            max_diff,
                            (candidate.float() - ref.float()).abs().max().item(),
                        )
                        exact = exact and torch.equal(ref, candidate)
                        if diagnose and rep:
                            # Use the actual input from each rank, after both
                            # graph timings. No samples are dropped on failure.
                            host = x.cpu()
                            inputs = [torch.empty_like(host) for _ in range(n)]
                            dist.all_gather(inputs, host)
                            observed = {key: t.cpu() for key, t in outputs.items()}
                            digests = {
                                key: hashlib.sha256(
                                    t.contiguous().view(torch.uint8).numpy().tobytes()
                                ).hexdigest()
                                for key, t in observed.items()
                            }
                            all_digests = [None] * n
                            dist.all_gather_object(all_digests, digests)
                            if not all(d == digests for d in all_digests):
                                raise ValueError("Rank disagreement")
                            diagnostic.append(
                                {
                                    "rep": rep,
                                    "elements": host.numel(),
                                    "oracle": assess(inputs, observed),
                                    "peer_mismatches": int(
                                        torch.count_nonzero(
                                            observed["rccl"] != observed["aiter"]
                                        )
                                    ),
                                    "rank_consistent": True,
                                }
                            )
                    parity = [None] * n
                    dist.all_gather_object(parity, (exact, max_diff))
                    ok = all(a[0] for a in parity)
                    if r == 0:
                        print(
                            json.dumps(
                                {
                                    "world": n,
                                    "operations_per_graph": chain,
                                    "dispatch": info,
                                    "m": m,
                                    "h": h,
                                    "exact": ok,
                                    "max_abs": max(a[1] for a in parity),
                                    "median_us": {
                                        k: statistics.median(v)
                                        for k, v in samples.items()
                                    },
                                    "samples_us": samples,
                                    "diagnostic": diagnostic,
                                }
                            ),
                            flush=True,
                        )
                    if not ok:
                        failed.append((m, h))
                        if not diagnose:
                            raise ValueError("All-reduce exact parity failed")
        torch.cuda.synchronize()
        dist.barrier()
        if failed:
            raise ValueError(f"All-reduce exact parity failed for {failed}")
    finally:
        if ar is not None:
            ar.close()
        if nc is not None:
            nc.destroy()
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chain", choices=(1, 16), type=int, default=1)
    parser.add_argument(
        "--diagnose",
        action="store_true",
        help="Record every shape and compare with rounded CPU FP64. Exact parity remains mandatory.",
    )
    parser.add_argument(
        "--wide", action="store_true", help="Requalify TP4 DFly5 under load"
    )
    args = parser.parse_args()
    main(args.chain, args.diagnose, args.wide)
