# SPDX-License-Identifier: Apache-2.0
"""Portable DFly greedy dispatch checks with the real Plugin method."""
import ast
from pathlib import Path
from types import SimpleNamespace as NS

import pytest


@pytest.fixture(scope="module")
def greedy():
    src = (Path(__file__).resolve().parents[2] / "adapter_extension/src"
           / "hcu_vllm_das/models/hy_v4_flash/dfly.py")
    cls = next(n for n in ast.parse(src.read_text()).body
               if getattr(n, "name", None) == "HYV4DFlyForCausalLM")
    fn = next(n for n in cls.body if getattr(n, "name", None) == "greedy_draft_tokens")
    ns = {"is_hcu_platform": lambda: True, "torch": NS(bfloat16="bf16")}
    exec("from __future__ import annotations\n" + ast.unparse(fn), ns)
    return ns[fn.name]


@pytest.mark.parametrize("rows,wide,expected", [
    (0, True, "full"), (1, False, "full"), (1, True, "local"),
    (4, True, "local"), (7, True, "local"), (7, False, "full"), (8, False, "local"),
    (16, False, "local"), (17, False, "full"), (17, True, "local"),
    (64, True, "local"), (128, True, "local"), (129, True, "full"),
])
def test_greedy_reduction_scope(greedy, rows, wide, expected):
    head = NS(tp_size=4, num_embeddings=120832, org_vocab_size=120832,
              num_embeddings_per_partition=30208)
    proc = NS(org_vocab_size=120832, use_all_gather=True, scale=1.0,
              soft_cap=None, logits_as_input=False, get_top_tokens=lambda h, x: "local")
    owner = NS(lm_head=head, logits_processor=proc, _wide_local_argmax=wide,
               compute_logits=lambda x: NS(argmax=lambda dim: "full"))
    x = NS(shape=(rows, 3072), dtype="bf16")
    assert greedy(owner, x) == expected
    head.num_embeddings += 4
    assert greedy(owner, x) == "full"
    head.num_embeddings -= 4
    proc.soft_cap = 1.0
    assert greedy(owner, x) == "full"
