# SPDX-License-Identifier: Apache-2.0
"""Replay pinned vLLM descriptor selection and DP votes. CPU only, no timed gains."""

import argparse
import ast
from collections import defaultdict
from dataclasses import dataclass
from itertools import groupby, product
from pathlib import Path
from types import SimpleNamespace as Obj

from stage_d8_peer import checked
from stage_ep8_admission import BASE, WIDE
from verify_ep8_vote import Group, Mode, reference

SHA = "3d0d295f7a1ec6fb1e1e4a9d49ca13f3a1c6e8ca30ea8ac735f2fae9e48bea52"


def load_manager(path):
    raw = checked(path, SHA)
    nodes = ast.parse(raw).body
    selected = [
        n
        for n in nodes
        if getattr(n, "name", "")
        in {"BatchExecutionDescriptor", "_is_compatible", "CudaGraphManager"}
    ]
    assert [n.name for n in selected] == [
        "BatchExecutionDescriptor",
        "_is_compatible",
        "CudaGraphManager",
    ]
    cls = selected[-1]
    cls.bases = []
    cls.decorator_list = []
    cls.body = [
        fn
        for fn in cls.body
        if getattr(fn, "name", "")
        in {
            "_resolve_effective_loras",
            "_maybe_ubatch_twin",
            "_init_candidates",
            "dispatch",
        }
    ]
    env = {
        "__name__": __name__,
        "dataclass": dataclass,
        "CUDAGraphMode": Mode,
        "defaultdict": defaultdict,
        "round_up": lambda n, k: (n + k - 1) // k * k,
        "groupby": groupby,
        "product": product,
    }
    exec(  # noqa: S102 - only the hash-verified dispatch methods
        compile(
            "from __future__ import annotations\n"
            + "\n".join(ast.unparse(n) for n in selected),
            str(path),
            "exec",
        ),
        env,
    )
    return env["CudaGraphManager"]


def manager(cls, sizes, varlen=False):
    m = cls()
    m._graphs_captured = True
    m._candidates = {}
    m._capture_descs = {}
    m.varlen_decode = varlen
    m.ubatch_runner = None
    m.max_num_reqs = 8
    m.decode_query_len = 6
    m.lora_capture_cases = (0,)
    m.compilation_config = Obj(
        cudagraph_capture_sizes=sizes, max_cudagraph_capture_size=max(sizes)
    )
    m.cudagraph_mode = Obj(
        decode_mode=lambda: Mode.FULL,
        mixed_mode=lambda: Mode.PIECEWISE,
        separate_routine=lambda: True,
    )
    m.vllm_config = Obj(
        cache_config=Obj(use_kda_recoverssm=False),
        speculative_config=Obj(uses_dynamic_speculative_decoding=lambda: False),
    )
    m._init_candidates()
    return m


def run(path):
    import torch

    torch.set_num_threads(1)
    cls = load_manager(path / "cudagraph_utils.py")
    group = Group()
    ordinary, shortcut = reference(path / "dp_utils.py", torch, group)
    count = 0
    for varlen in (False, True):
        for sizes in (BASE, WIDE):
            cg = manager(cls, sizes, varlen)
            assert {
                d.num_tokens for d in cg._capture_descs[Mode.FULL] if d.num_tokens >= 6
            } == set(range(6, 49, 6))
            for active in (1, 2, 4, 6, 8):
                # One incoming suffix plus active-1 decodes. If needed, the
                # scheduler limits the first chunk to the remaining budget.
                for suffix in [0, 60, 61, *range(91, 98), 128]:
                    width = (
                        min(128, suffix + (active - 1) * 6) if suffix else active * 6
                    )
                    batch = [
                        (active, width, None, None) if suffix else (active, width, 6, 6)
                    ] + [(active, active * 6, 6, 6)] * 7
                    votes = [
                        cg.dispatch(req, n, u, 0, max_query_len=mx)
                        for req, n, u, mx in batch
                    ]
                    group.total = (
                        torch.tensor(
                            [
                                [n, v.cg_mode.value, u or 0, mx or -1, 0, req, 0]
                                for (req, n, u, mx), v in zip(batch, votes)
                            ],
                            dtype=torch.int32,
                        )
                        .t()
                        .contiguous()
                    )
                    for rank, ((req, n, u, mx), desired) in enumerate(
                        zip(batch, votes)
                    ):
                        group.rank_in_group = rank
                        args = (cg, desired, n, req, u, 8, rank, mx)
                        original, sa = ordinary(*args)
                        candidate, sb = shortcut(*args)
                        assert (original.cg_mode, original.num_tokens, sa.eager) == (
                            candidate.cg_mode,
                            candidate.num_tokens,
                            sb.eager,
                        )
                        assert torch.equal(
                            sa.num_tokens_across_dp, sb.num_tokens_across_dp
                        )
                        mode = (
                            Mode.NONE
                            if width > max(sizes)
                            else (Mode.PIECEWISE if suffix else Mode.FULL)
                        )
                        assert original.cg_mode == mode, (
                            varlen,
                            rank,
                            width,
                            original,
                            mode,
                        )
                        expected = (
                            n
                            if mode == Mode.NONE
                            else min(i for i in sizes if i >= width)
                        )
                        assert original.num_tokens == expected
                        count += 1
    print(
        f"{count} synchronized rank choices matched. Decode stays FULL, long suffix switches NONE to PIECEWISE."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gpu_code", type=Path)
    run(p.parse_args().gpu_code)
