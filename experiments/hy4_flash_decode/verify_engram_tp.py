# SPDX-License-Identifier: Apache-2.0
"""Compare the pinned FlashEngram forward methods with Gloo or RCCL collectives."""

import argparse
import ast
import os
from pathlib import Path
from types import SimpleNamespace

from stage_engram_tp import REL, convert


def forward(text, torch, reduce):
    (cls,) = [
        c
        for c in ast.parse(text).body
        if isinstance(c, ast.ClassDef) and c.name == "FlashEngram"
    ]
    (fn,) = [
        f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "forward"
    ]
    scope = {"torch": torch, "tensor_model_parallel_all_reduce": reduce}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(REL), "exec"), scope)  # noqa: S102 -- restricted to SHA-pinned forward methods
    return scope["forward"]


def main(src, rccl):
    import torch
    from torch import distributed as dist
    from torch import nn

    torch.set_num_threads(1)
    if rccl:
        if not torch.version.hip or torch.cuda.device_count() != int(
            os.environ["WORLD_SIZE"]
        ):
            raise ValueError("Require one visible HCU per rank")
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        torch.set_default_device("cuda")
    dist.init_process_group("nccl" if rccl else "gloo")
    try:
        tp, rank = dist.get_world_size(), dist.get_rank()
        assert tp in (2, 4)
        calls = []

        def reduce(x):
            calls.append(list(x.shape))
            if ordered:
                parts = [torch.empty_like(x) for _ in range(tp)]
                dist.all_gather(parts, x)
                for part in parts[1:]:
                    parts[0].add_(part)
                return parts[0]
            out = x.clone()
            dist.all_reduce(out)
            return out

        source = (src / REL).read_bytes()
        old, new = [
            forward(code, torch, reduce) for code in (source.decode(), convert(source))
        ]
        h = 3072
        torch.manual_seed(3)

        class Lookup:
            tp_size = tp
            head_start = rank * 2
            head_end = head_start + 2

            def __call__(self, hashes):
                return rows

        m = SimpleNamespace(
            hidden_size=h,
            hc_mult=4,
            multi_head_embedding=Lookup(),
            lookup_per_head_norms=[nn.RMSNorm(32) for _ in range(2)],
            norm_key=[nn.RMSNorm(h) for _ in range(4)],
            norm_query=[nn.RMSNorm(h) for _ in range(4)],
            unified_pre_gamma=torch.randn(h),
            unified_per_hc_scales=[torch.randn(h) for _ in range(4)],
        )
        failures = 0
        with torch.no_grad():
            for dtype in [torch.bfloat16, torch.float32]:
                torch.manual_seed(42 + rank)
                m.key_projs = [nn.Linear(64, h, dtype=dtype) for _ in range(4)]
                m.value_proj = nn.Linear(64, h, dtype=dtype)
                if rank:
                    for p in [*m.key_projs, m.value_proj]:
                        p.bias.zero_()
                for n in [1, 3, 12, 32, 48, 64, 85, 256, 512]:
                    torch.manual_seed(n)
                    hidden = torch.randn(n, 4, h, dtype=dtype)
                    hashes = torch.randint(0, 100, (n, 2 * tp))
                    hashes[0, 0] = -1
                    if n > 1:
                        hashes[-1] = -1
                    torch.manual_seed(n + rank)
                    rows = torch.randn(n, 2, 32)
                    for ordered in (True, False):
                        calls.clear()
                        a = old(m, hidden, hashes)
                        b = new(m, hidden, hashes)
                        assert calls == [[n, h]] * 5 + [[5 * n, h]]
                        assert (
                            a.dtype == b.dtype
                            and torch.isfinite(a).all()
                            and torch.isfinite(b).all()
                        )
                        if n > 1:
                            assert torch.equal(b[-1], hidden[-1])
                        match = torch.equal(a, b)
                        failures += int(not match)
                        if rank == 0:
                            delta = (a.float() - b.float()).abs()
                            print(
                                tp,
                                dtype,
                                n,
                                "ordered" if ordered else ("rccl" if rccl else "gloo"),
                                "exact" if match else "mismatch",
                                delta.max().item(),
                                torch.count_nonzero(delta).item(),
                                flush=True,
                            )
        if failures:
            raise ValueError(f"{failures} comparisons failed exact parity")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("src", type=Path)
    parser.add_argument("--rccl", action="store_true")
    args = parser.parse_args()
    main(args.src, args.rccl)
