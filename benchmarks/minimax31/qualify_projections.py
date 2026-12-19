# SPDX-License-Identifier: Apache-2.0
"""Qualify row-major VERIFY output and gate/up plans against deployed transposed Lt."""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
from lightop._lmslim_native.quantize.quant_ops import hipblaslt_w8a8_channelwise_gemm
from lightop.minimax31_decode_lt import _library, project


def capture(fn):
    # Keep both graph and output alive until all the replays finish.
    fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = fn()
    graph.replay()
    return graph, output


def time_us(graph, repeats):
    start = torch.cuda.Event(enable_timing=True)
    stop = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        graph.replay()
    stop.record()
    stop.synchronize()
    return start.elapsed_time(stop) * 1000 / repeats


def enumerate_solutions(w, ws, q, qs):
    lib = _library(None)
    plan = lib.create_plan(w.size(0), q.size(0), w.size(1), ws.data_ptr(), qs.data_ptr(), 0)
    if not plan:
        return []
    try:
        return sorted({lib.solution_id(plan, i) for i in range(lib.plan_count(plan))
                       if lib.solution_workspace(plan, i) == 0})
    finally:
        lib.destroy_plan(plan)


@torch.inference_mode()
def screen(rows, width, k, trials):
    q = torch.empty((rows, k), dtype=torch.int8, device="cuda")
    w = torch.empty((width, k), dtype=torch.int8, device="cuda")
    qs = torch.empty((rows, 1), dtype=torch.float32, device="cuda")
    ws = torch.empty((width, 1), dtype=torch.float32, device="cuda")

    def refill():
        q.random_(-127, 128)
        w.random_(-127, 128)
        qs.uniform_(0.0005, 0.005)
        ws.uniform_(0.0005, 0.005)

    def deployed():
        ok, out = hipblaslt_w8a8_channelwise_gemm(
            w, q, ws, qs, width, rows, k, "NT", torch.bfloat16
        )
        if not ok or not out.is_contiguous() or out.dtype != torch.bfloat16:
            raise RuntimeError("The transposed deployment reference is unavailable")
        return out.view(width, rows).t()

    refill()
    candidates = enumerate_solutions(w, ws, q, qs)
    # Reject unsupported solutions before graph capture on this stream.
    valid = []
    for solution in candidates:
        try:
            project(None, w, ws, q, qs, solution)
        except RuntimeError:
            continue
        valid.append(solution)
    graphs = {"deployed": capture(deployed)}
    for solution in valid:
        graphs[solution] = capture(lambda: project(None, w, ws, q, qs, solution))

    for _ in range(trials):
        refill()
        for graph, _ in graphs.values():
            graph.replay()
        expected = graphs["deployed"][1]
        if not torch.isfinite(expected).all().item():
            raise ValueError("Non-finite deployment reference")
        for solution in list(graphs):
            if solution != "deployed" and not torch.equal(graphs[solution][1], expected):
                del graphs[solution]

    timing = {key: [] for key in graphs}
    for i in range(6):
        for key in list(graphs)[::1 if i % 2 == 0 else -1]:
            timing[key].append(time_us(graphs[key][0], 28))
    medians = {key: median(values) for key, values in timing.items()}
    options = [s for s in medians if s != "deployed"]
    best = min(options, key=medians.get) if options else None
    # The downstream path consumes row-major output directly, avoiding a copy.
    return dict(candidates=len(candidates), verified=len(options), median_us=medians,
                selected=best, trials=trials)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", required=True, type=int)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--k", required=True, nargs="+", type=int)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--seed", type=int, default=112183)
    args = parser.parse_args()
    if min(args.rows, args.width, *args.k) <= 0 or args.trials < 3:
        parser.error("Use positive dimensions and at least three independent inputs")
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    report = dict(rows=args.rows, width=args.width, seed=args.seed, torch=str(torch.__version__),
                  hip=torch.version.hip, device=torch.cuda.get_device_name(), results={})
    choices = {}
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for k in args.k:
            result = screen(args.rows, args.width, k, args.trials)
            report["results"][k] = result
            if result["selected"] is not None:
                choices[k] = result["selected"]
    stream.synchronize()
    (args.output / "screen.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.output / f"verify-lt-m{args.rows}.json").write_text(json.dumps(choices) + "\n")
    print(json.dumps(choices))


if __name__ == "__main__":
    main()
