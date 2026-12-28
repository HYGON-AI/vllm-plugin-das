# SPDX-License-Identifier: Apache-2.0
"""Measure Qwen4 HiSparse cache phases on one gfx936 with HIP graph replay."""

import argparse
import json
import statistics

import torch

from hcu_vllm_das.attention.qwen4_host_cache import QsaHostCache
from hcu_vllm_das.attention.qwen4_stage import expire_active


def measure(fn, states, repeats):
    # The caller supplies the actual layers of this probe, not a multiplier.
    def run():
        for state in states:
            fn(*state)

    for _ in range(3):
        run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    graph.replay()
    values = []
    for _ in range(5):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(repeats):
            graph.replay()
        end.record()
        end.synchronize()
        values.append(start.elapsed_time(end) * 1000 / repeats)
    return round(statistics.median(values), 3)


@torch.inference_mode()
def probe(active, layers, repeats):
    dev = torch.device("cuda", torch.cuda.current_device())
    page = 2176
    nr = 32
    rows = active * 4
    ids = torch.arange(active, device=dev, dtype=torch.int32).repeat_interleave(4)
    table = torch.arange(1, active + 1, device=dev, dtype=torch.int32)[:, None]
    logical = torch.arange(2051, dtype=torch.int32, device=dev).repeat(rows, 1)
    slots = (ids.long() + 1) * page + torch.arange(rows, device=dev) % 4
    states = []
    for _ in range(layers):
        host = QsaHostCache(nr, 8256, 4, dev, resident_size=4352)
        host.logical_page = page
        descriptor = torch.empty(nr + 1, 2, 1, 512, device=dev, dtype=torch.uint8)
        host.bind(descriptor)
        host.host.zero_()
        host.invalidate(slots)
        host.resolve(rows, logical, ids, table)
        resident = host.resident_table(table)
        buffers = tuple(torch.empty_like(logical) for _ in range(4))
        counts, copies = torch.empty_like(ids), torch.empty_like(ids)
        states.append((host, descriptor, resident, buffers, counts, copies))

    ops = torch.ops._C_cache_ops

    def expire(host, *_):
        expire_active(host.mapped, host.written, host.checked, host.write_clock, ids)

    def resolve(host, descriptor, resident, buffers, counts, copies):
        physical, positions, src, dst = buffers
        ops.hisparse_resolve_residency(
            host.host, host.hot, host.table, logical, positions, host.mapped, host.lru,
            host.state, host.capacity, 4 * 2051, None, None, physical, 64, ids, table,
            page, None, counts, src, dst, copies, resident, 64, 0,
        )

    def gather(host, descriptor, resident, buffers, counts, copies):
        ops.hisparse_gather_compact(host.host, host.hot, buffers[2], buffers[3], copies)

    def step(host, *_):
        host.invalidate(slots)
        host.resolve(rows, logical, ids, table)

    def us(fn):
        return measure(fn, states, repeats)

    # Replaying the isolated resolver repeatedly turns misses into hits.
    # Materialize the four replacement misses again before timing gather.
    result = dict(active=active, layers=layers, unit="us per replay",
                  invalidate=us(lambda h, *_: h.invalidate(slots)),
                  expire_active=us(expire),
                  resident_table=us(lambda h, *_: h.resident_table(table)),
                  resolve_hot=us(resolve))
    for state in states:
        state[0].invalidate(slots)
        expire(*state)
        resolve(*state)
        assert state[-1].sum().item() == rows
    result["gather_replacements"] = us(gather)
    result["write_and_resolve"] = us(step)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays", type=int, default=50)
    args = parser.parse_args()
    if args.replays < 1:
        parser.error("--replays must be positive")
    for layers in (1, 4, 8):
        for active in (1, 8, 32):
            print(json.dumps(probe(active, layers, args.replays)), flush=True)
