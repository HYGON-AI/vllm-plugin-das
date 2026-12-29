# SPDX-License-Identifier: Apache-2.0
"""Check Core's BF16 MLA query copy, including strided RoPE and changed graph inputs."""

import itertools
import json


def check(torch, op, rows, heads, strided, stream):
    def buf(*shape):
        return torch.randn(shape, dtype=torch.bfloat16, device="cuda")

    nope = buf(heads, rows, 512).transpose(0, 1) if strided else buf(rows, heads, 512)
    rope = buf(rows, heads, 256)[..., 192:]
    workspace = torch.full(
        (rows + 2, heads, 576), float("nan"), device="cuda", dtype=nope.dtype
    )
    out = workspace[1:-1]
    before = workspace[0]
    after = workspace[-1]

    def run():
        out.fill_(float("nan"))
        op(nope, rope, out)

    def count():
        if not bool(torch.isnan(before).all() and torch.isnan(after).all()):
            raise RuntimeError("Workspace guard changed")
        expected = torch.cat([nope, rope], dim=-1)
        return [int(torch.isnan(out).sum()), int((out != expected).sum())]

    run()
    eager = count()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        run()
    errors = []
    for _ in range(3):
        nope.normal_()
        rope.normal_()
        g.replay()
        errors.append(count())
    return {
        "rows": rows,
        "heads": heads,
        "nope_stride": nope.stride(),
        "rope_stride": rope.stride(),
        "eager": eager,
        "replay": errors,
    }


def main():
    import torch
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin

    hcu_runtime_plugin()
    from vllm.v1.attention.backends.mla.flashmla_sparse import ops

    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Assign one HCU")
    torch.manual_seed(132)
    stream = torch.cuda.Stream()
    errors = 0
    with torch.cuda.stream(stream):
        for args in itertools.product(
            (1, 4, 6, 24, 32, 48, 64, 96, 512), (8, 16, 32, 64), (False, True)
        ):
            row = check(torch, ops.concat_mla_q, *args, stream)
            print(json.dumps(row), flush=True)
            errors += row["eager"][1] + sum(t[1] for t in row["replay"])
    print("Mismatched values", errors, flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
