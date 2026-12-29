# SPDX-License-Identifier: Apache-2.0
"""Replay changing metadata against the pinned eager implementation and graph."""

import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

from d_window import try_window
from stage_window import read


def run(source):
    context = SimpleNamespace()
    scope = {"torch": torch, "nn": torch.nn, "get_forward_context": lambda: context}
    exec(source[source.index("def window_indices(") :], scope)  # noqa: S102 - read() verifies the pinned digest
    torch.cuda.set_per_process_memory_fraction(0.05)
    for rows, n, width in [
        (4, 1, 512),
        (4, 1, 2048),
        (8, 2, 2048),
        (16, 4, 2048),
        (32, 8, 2048),
        (32, 8, 512),
        (64, 16, 2048),
        (64, 16, 512),
        (96, 24, 2048),
        (128, 31, 2048),
    ]:
        buf = torch.full((rows + 1, width + 8), -73, device="cuda", dtype=torch.int32)
        out = buf[:rows, :width]
        hidden = buf[:rows, :1]
        module = scope["FlashWindowIndexer"](512, out, "swa")
        starts = torch.arange(n + 1, dtype=torch.int32, device="cuda") * 4
        lengths = torch.full((n,), 306688, device="cuda", dtype=torch.int32)
        meta = SimpleNamespace(
            query_start_loc=starts,
            seq_lens=lengths,
            num_actual_tokens=rows - 1 if n == 31 else rows,
        )
        context.attn_metadata = {"swa": meta}

        def baseline(module=module, hidden=hidden):
            module(hidden, None, None)

        def fast(out=out, meta=meta):
            assert try_window(out, 512, meta)

        graphs = []
        for fn in [baseline, fast]:
            for _ in range(3):
                fn()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                fn()
            graphs.append(g)
        for sample in range(6):
            h = torch.arange(n, dtype=torch.int32)
            counts = [h * 0 + 4, h % 5, h * 0, h % 3 + 1, h * 0 + 1, 4 - h % 5][sample]
            starts.copy_(
                torch.cat(
                    (
                        torch.zeros(1, dtype=torch.int32),
                        counts.cumsum(0, dtype=torch.int32),
                    )
                )
            )
            lengths.copy_((h % 4) * 103521 + counts + sample)
            ref = None
            for fn in [baseline, fast, graphs[0].replay, graphs[1].replay]:
                buf.fill_(-73)
                fn()
                got = buf.cpu()
                if ref is None:
                    ref = got
                assert torch.equal(ref, got), (rows, n, width, sample, fn)
        assert not try_window(out, 511, meta)
        assert not try_window(out[:, :511], 512, meta)
        assert not try_window(
            out,
            512,
            SimpleNamespace(
                query_start_loc=starts, seq_lens=lengths[:0], num_actual_tokens=rows
            ),
        )
        lat = [[], []]
        for r in range(10):
            for i in [r % 2, 1 - r % 2]:
                a, b = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                a.record()
                for _ in range(100):
                    graphs[i].replay()
                b.record()
                b.synchronize()
                lat[i].append(a.elapsed_time(b) * 10)
        print(
            json.dumps(
                {
                    "rows": rows,
                    "n": n,
                    "width": width,
                    "equal": 6,
                    "median_us": [statistics.median(v) for v in lat],
                    "raw_us": lat,
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run(read(Path(sys.argv[1]).resolve()))
