# SPDX-License-Identifier: Apache-2.0
"""Compare the exact pinned CPU voting function with a recorded SUM. No GPU needed."""

import argparse
import ast
from enum import Enum
from pathlib import Path
from random import Random
from statistics import median
from time import perf_counter
from types import SimpleNamespace as Obj

from ep8_vote import build, validate


class Mode(Enum):
    NONE = 0
    PIECEWISE = 1
    FULL = 2


class Group:
    world_size = 8
    rank_in_group = 0
    check = True
    calls = 0
    bypass = False

    def cpu_all_reduce_(self, votes):
        import torch

        self.calls += 1
        if self.check:
            rank = self.rank_in_group
            expected = torch.zeros_like(self.total)
            expected[:, rank] = self.total[:, rank]
            if (
                votes.stride() != (8, 1)
                or not torch.equal(votes, expected)
                or votes.dtype != expected.dtype
            ):
                raise AssertionError("Incorrect local vote or storage")
        votes.copy_(self.total)


def dispatch(requests, tokens, uniform, num_active_loras, max_query_len):
    return Obj(
        cg_mode=Mode.FULL,
        num_tokens=((tokens + 5) // 6) * 6,
        num_reqs=requests,
        uniform=uniform,
        max_query_len=max_query_len,
        num_active_loras=num_active_loras,
    )


def reference(path, t, group):
    raw = validate(path)
    fn = next(
        f
        for f in ast.parse(raw).body
        if isinstance(f, ast.FunctionDef) and f.name == "sync_cudagraph_and_dp_padding"
    )
    obj = Obj(
        __file__=str(path),
        CUDAGraphMode=Mode,
        BatchExecutionDescriptor=Obj,
        DPSyncState=Obj,
        should_skip_dp_coordination=lambda: group.bypass,
    )
    env = dict(torch=t, get_dp_group=lambda: group, **vars(obj))
    exec(  # noqa: S102 - only the pinned function from the validated bytes
        compile(
            "from __future__ import annotations\n" + ast.unparse(fn), str(path), "exec"
        ),
        env,
    )
    base = env[fn.name]
    return base, build(base, obj, group)


def compare(path):
    import torch as t

    t.set_num_threads(1)
    rng = Random(412)
    group = Group()
    base, fast = reference(path, t, group)
    manager = Obj(dispatch=dispatch)

    def params(col, rank):
        tokens, mode, uniform, mx, _, req, skip = col
        return (
            manager,
            Obj(cg_mode=Mode(mode), num_active_loras=2),
            tokens,
            req,
            uniform or None,
            8,
            rank,
            None if mx == -1 else mx,
            2,
            None,
            False,
            False,
            bool(skip),
        )

    regular = (12, 2, 6, 6, 0, 2, 0)
    cases = [
        [(0, 0, 0, -1, 0, 0, 0)] * 8,
        [regular] * 8,
        [(6, 2, 6, -1, 0, 1, 1)] * 8,
        [regular] * 7 + [(0, 0, 0, -1, 0, 0, 1)],
    ]
    for _ in range(300):
        minimum = rng.randint(0, 2)
        values = []
        for _ in range(8):
            requests = rng.randrange(9)
            values.append(
                (
                    requests * 6 + rng.randrange(5),
                    rng.randint(minimum, 2),
                    rng.choice([0, 6]),
                    rng.choice([-1, 6, 9]),
                    0,
                    requests,
                    rng.randrange(2),
                )
            )
        cases.append(values)
    checks = 0
    retained = None
    for i, cols in enumerate(cases):
        group.total = t.tensor(cols, dtype=t.int32).t().contiguous()
        group.bypass = i % 17 == 0
        for rank, col in enumerate(cols):
            group.rank_in_group = rank
            args = params(col, rank)
            if retained and not t.equal(retained[0], retained[1]):
                raise AssertionError("Vote was overwritten")
            group.calls = 0
            left, u = base(*args)
            right, v = fast(*args)
            if (
                left != right
                or (u is None) != (v is None)
                or group.calls != 2 * int(not group.bypass)
            ):
                raise AssertionError("Descriptor, state or SUM count changed")
            if u is not None:
                a, b = vars(u).copy(), vars(v).copy()
                tokens = b.pop("num_tokens_across_dp")
                if not t.equal(a.pop("num_tokens_across_dp"), tokens) or a != b:
                    raise AssertionError("Incorrect synchronization")
                retained = (tokens, tokens.clone())
            checks += 1
    group.check = False
    group.rank_in_group = 0
    group.bypass = False
    group.total = t.tensor([regular] * 8, dtype=t.int32).t().contiguous()
    args = params(regular, 0)
    costs = [[], []]
    for rep in range(10):
        for ix in (rep % 2, 1 - rep % 2):
            call = (base, fast)[ix]
            t0 = perf_counter()
            for _ in range(500):
                call(*args)
            costs[ix].append((perf_counter() - t0) * 2000)
    print(
        "mock vote CPU only",
        checks,
        "native_us",
        round(median(costs[0]), 2),
        "vector_us",
        round(median(costs[1]), 2),
    )


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    arg.add_argument("dp_utils", type=Path)
    compare(arg.parse_args().dp_utils)
