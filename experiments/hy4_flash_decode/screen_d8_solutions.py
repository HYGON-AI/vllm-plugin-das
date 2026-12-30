# SPDX-License-Identifier: Apache-2.0
"""Probe TN / NN with the local gfx938 library. Use in a standalone private tuning directory."""

import ctypes as c
import json
import sys
from pathlib import Path

from probe127 import F, T, bits, load, torch, trial
from roc80 import call, handle, lib


def solutions(x, t, n, k, shape):
    dll = lib()
    dll.d74_query.argtypes = [c.c_void_p] * 4 + [c.POINTER(c.c_int)] * 2
    y = x.new_empty((x.shape[0], n))
    p = handle(
        x.device,
        T.current_stream().cuda_stream,
        x.size(0),
        shape,
        n,
        k,
        x.dtype == torch.float32,
    )
    size = c.c_int(0)
    a = (p, t.data_ptr(), x.data_ptr(), y.data_ptr())
    assert dll.d74_query(*a, None, c.byref(size)) == 0 and 0 < size.value < 100000
    q = (c.c_int * size.value)()
    assert dll.d74_query(*a, q, c.byref(size)) == 0
    return list(q)[: size.value]


def screen(m, op, weight):
    n, k = weight.shape
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16).to(weight.dtype)

    def reference():
        return F.linear(x, weight)

    ref = reference()

    def timeus(fn, repeats=9):
        g = T.CUDAGraph()
        with T.graph(g, stream=T.current_stream()):
            z = fn()
        g.replay()
        if not bits(z, ref):
            return 1e6
        a, b = T.Event(enable_timing=True), T.Event(enable_timing=True)
        a.record()
        for i in range(repeats):
            g.replay()
        b.record()
        b.synchronize()
        return a.elapsed_time(b) * 1000 / repeats

    baseline = timeus(reference, 40)
    shortlist = []
    for layout, t in [("TN", weight), ("NN", weight.T.contiguous())]:
        indices = solutions(x, t, n, k, layout)
        print("FAMILY", op, m, layout, len(indices), flush=True)
        passes = 0
        for idx in indices:
            try:

                def compute(t=t, layout=layout, idx=idx):
                    return call(x, t, n, k, layout, idx)

                y = compute()
                if not bits(y, ref):
                    continue
            except RuntimeError as ex:
                if "launch failed" in str(ex):
                    continue
                raise
            passes += 1
            us = timeus(compute, 18)
            if us < baseline * 1.6:
                shortlist.append((us, layout, idx))
        print(
            "CANDIDATES",
            op,
            m,
            layout,
            passes,
            "baseline",
            round(baseline, 2),
            sorted(shortlist)[:3],
            flush=True,
        )
    return [
        {"op": op, "n": n, "k": k, "m": m, "layout": layout, "solution": i}
        for _, layout, i in sorted(shortlist)[:6]
    ]


def main():
    m = int(sys.argv[1])
    if m not in (3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 36, 42, 48, 60, 72, 84, 96):
        raise ValueError("unsupported geometry")
    torch.manual_seed(4280)
    assert T.get_device_properties(0).gcnArchName.split(":")[0] == "gfx938"
    stream = T.Stream()
    stream.wait_stream(T.current_stream())
    with torch.inference_mode(), T.stream(stream):
        weights = [load(i) for i in range(1, 42)]
        with Path(f"retest{m}.jsonl").open("x") as f:
            for op in ("router", "latent_up", "latent_down", "qa", "kv"):
                selected = screen(m, op, weights[0][op])
                for item in selected:
                    r = trial(item, weights)
                    print(json.dumps(r), flush=True, file=f)
                    if r.get("exact", False):
                        print("EXACT", r, flush=True)
        print("LOCAL_END", m, flush=True)


if __name__ == "__main__":
    main()
