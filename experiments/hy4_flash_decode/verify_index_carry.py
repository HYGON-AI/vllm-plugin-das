# SPDX-License-Identifier: Apache-2.0
"""Check real HY4 IndexPool group/tail kernels across synthetic chunk boundaries."""

import argparse
import hashlib
import importlib.util
import json
import os
import tempfile
from pathlib import Path

import torch

SHA = "8c884cdb4c8b22b014c544e501b107e56da7e4cf409b3bac2a1d521da7e7554a"
RATIO = 4
RING = 8


def load(src):
    if hashlib.sha256(src.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unknown kernel")
    with tempfile.TemporaryDirectory() as temp:
        file = Path(temp) / "carry.py"
        file.write_text(
            src.read_text().replace(
                "from vllm.triton_utils import tl, triton",
                "import triton\nimport triton.language as tl",
            )
        )
        spec = importlib.util.spec_from_file_location("carry", file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        yield mod


def material(block, logical, device, dtype):
    c = torch.arange(128, device=device)
    keys = ((logical[:, None] * 37 + c * 17 + block * 83) % 239 - 119).to(dtype)
    xyz = torch.stack((logical, logical + 123, logical + block * 991))
    return keys, xyz


def exercise(mod, device, dtype, shift):
    # Two different physical ring blocks. Subsequent steps re-index the
    # second request as row zero. Cap the score block at exactly 512.
    tail = torch.full((7, RING, 131), float("nan"), device=device)

    def step(chunks):
        counts = [n for _, _, n in chunks]
        starts = torch.tensor([0, *counts], device=device, dtype=torch.int32).cumsum(
            0, dtype=torch.int32
        )
        lengths = torch.tensor(
            [base + n for _, base, n in chunks], device=device, dtype=torch.int32
        )
        table = torch.tensor(
            [[b, 0, 0] for b, _, _ in chunks], device=device, dtype=torch.int32
        )[:, :1]
        data = [
            material(b, torch.arange(base, base + n, device=device), device, dtype)
            for b, base, n in chunks
        ]
        x = torch.cat([u for u, _ in data])
        pos = torch.cat([u for _, u in data], dim=-1)
        out = mod.prepare_pool_groups(
            x, pos, tail, table, starts, lengths, x.shape[0], RATIO
        )
        raw, coords, owners, groups, live = out
        req, logical, upper, active = mod.prepare_query_metadata(
            starts, lengths, x.shape[0], RATIO
        )
        if (
            not active.all()
            or not torch.equal(logical, pos[0])
            or not torch.equal(upper, logical // RATIO)
        ):
            raise ValueError("Query offset mismatch")
        if req.tolist() != [i for i, n in enumerate(counts) for _ in range(n)]:
            raise ValueError("Request mapping mismatch")
        expected = [
            (i, g)
            for i, (_, base, n) in enumerate(chunks)
            for g in range(base // RATIO, (base + n) // RATIO)
        ]
        got = list(zip(owners[live].tolist(), groups[live].tolist(), strict=True))
        if got != expected:
            raise ValueError("Causal group assignment mismatch")
        for j, (i, g) in enumerate(expected):
            a, b = material(
                chunks[i][0],
                torch.arange(g * 4, g * 4 + 4, device=device),
                device,
                dtype,
            )
            if not torch.equal(a, raw[j]) or not torch.equal(b[:, 0], coords[:, j]):
                raise ValueError(("Group contents", chunks, j, i, g))
        mod.write_tails(x, pos, tail, table, starts, lengths)
        for block, start, n in chunks:
            if not n:
                continue
            ids = torch.arange(max(0, start + n - RING), start + n, device=device)
            keys, at = material(block, ids, device, dtype)
            if not torch.equal(
                tail[block, ids % RING], torch.cat((keys.float(), at.T.float()), 1)
            ):
                raise ValueError(("Circular state mismatch", block, start, n))
        return len(expected)

    steps = []
    if shift:
        # 8192-token aligned prefix of the leading request was cached.
        steps.append([(5, 8192, shift), (2, 0, 512 - shift)])
    else:
        steps.append([(2, 0, 512)])
    n = 512 - shift
    steps.extend([[(2, n, 512)], [(2, n + 512, shift or 4)]])
    # The 103424 prefix is block aligned. Cross into the final 97 tokens,
    # then verify draft and rollback by accepting only a single token.
    steps.extend(
        [[(2, 103424, 97)], [(2, 103521, 4)], [(2, 103522, 4)], [(2, 103524, 4)]]
    )
    return sum(step(s) for s in steps)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("--cpu", action="store_true")
    a = parser.parse_args()
    torch.set_num_threads(1)
    if a.cpu:
        if os.getenv("TRITON_INTERPRET") != "1":
            raise ValueError("Use Triton interpreter")
        # The interpreter can broadcast i1 predicates into an integer NumPy
        # array. Its native loader accepts only boolean masks. Refuse any
        # value outside {0,1}. This process runs no service or timed kernels.
        import numpy as np
        from triton.runtime.interpreter import _interpreter

        native_load = _interpreter.load
        native_store = _interpreter.store

        def predicate(mask):
            if mask.dtype != np.bool_:
                if not np.isin(mask, [0, 1]).all():
                    raise ValueError(
                        ("Not a boolean predicate", mask.dtype, mask.min(), mask.max())
                    )
                mask = mask.astype(np.bool_)
            return mask

        def checked_load(ptrs, mask, *rest):
            return native_load(ptrs, predicate(mask), *rest)

        def checked_store(ptrs, values, mask):
            return native_store(ptrs, values, predicate(mask))

        _interpreter.load = checked_load
        _interpreter.store = checked_store
        dev = "cpu"
    else:
        if not torch.version.hip or torch.cuda.device_count() != 1:
            raise ValueError("Select one HCU")
        dev = "cuda"
    for mod in load(a.source):
        for shift in (0, 97, 96, 128, 194):
            groups = exercise(mod, dev, torch.bfloat16, shift)
            print(
                json.dumps(
                    {
                        "device": dev,
                        "shift": shift,
                        "groups": groups,
                        "steps": 7,
                        "matched": True,
                    }
                ),
                flush=True,
            )
