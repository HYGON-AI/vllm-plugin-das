# SPDX-License-Identifier: Apache-2.0
"""Real QSA E5M2 writes/reads with non-unit scales and changed-input Graph."""

import json
import math
import os
from types import SimpleNamespace
import pytest
import torch

pytestmark = [
    pytest.mark.hcu,
    pytest.mark.skipif(
        os.getenv("VLLM033_HCU_TEST") != "1" or not torch.cuda.is_available(),
        reason="set VLLM033_HCU_TEST=1 on a prepared HCU node",
    ),
]


@pytest.mark.parametrize("heads,kvheads", ((8, 2), (6, 1)), ids=("base", "tp4"))
@pytest.mark.parametrize("dim", (128, 256))
@torch.inference_mode()
def test_qsa_e5m2_changed_input_graph(dim, heads, kvheads):
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin

    hcu_runtime_plugin()
    from hcu_vllm_das.qwen38_qsa import Qwen38QSAImpl
    from hcu_vllm_das.qwen38_qsa_activation import check_health

    check_health()
    dev = "cuda"
    page = 64
    n = 4
    cache = torch.empty(8, kvheads, page, 2 * dim, dtype=torch.uint8, device=dev)
    k = torch.randn(256, kvheads, dim, device=dev, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    q = torch.randn(n, heads, dim, device=dev, dtype=torch.bfloat16)
    slots = torch.arange(256, device=dev, dtype=torch.int64)
    # request0 owns blocks0,1; request1 owns blocks2,3.
    table = torch.tensor([[0, 1], [2, 3]], device=dev, dtype=torch.int32)
    reqs = torch.tensor([0, 0, 1, 1], device=dev, dtype=torch.int32)
    indices = torch.stack(
        [torch.arange(64, device=dev, dtype=torch.int32) + i * 7 for i in range(n)]
    )
    indices[:, -3:] = -1
    output = torch.empty_like(q)
    ks = torch.tensor([0.75], device=dev)
    vs = torch.tensor([1.25], device=dev)
    owner = SimpleNamespace(topk_indices_buffer=indices, _k_scale=ks, _v_scale=vs)
    impl = Qwen38QSAImpl(
        heads, dim, 1 / math.sqrt(dim), kvheads, None, None, "fp8_e5m2"
    )
    metadata = SimpleNamespace(num_actual_tokens=n, block_table=table)

    def execute():
        impl.do_kv_cache_update(owner, k, v, cache, slots)
        impl.forward_qsa(owner, q, k, v, cache, metadata, output, reqs)

    def reference():
        # Independent CPU attention from input tensors rounded to the storage format.
        ck = (k.float().cpu() / 0.75).to(torch.float8_e5m2).float() * 0.75
        cv = (v.float().cpu() / 1.25).to(torch.float8_e5m2).float() * 1.25
        cq = q.float().cpu()
        ix = indices.cpu()
        rr = []
        for row in range(n):
            ids = ix[row]
            ids = ids[ids >= 0].long() + (0 if row < 2 else 128)
            kk = ck[ids].repeat_interleave(heads // kvheads, dim=1)
            vv = cv[ids].repeat_interleave(heads // kvheads, dim=1)
            scores = torch.einsum("hd,shd->hs", cq[row], kk) / math.sqrt(dim)
            rr.append(torch.einsum("hs,shd->hd", scores.softmax(-1), vv))
        return torch.stack(rr)

    checks = []
    for _ in range(3):
        execute()
    torch.cuda.synchronize()
    for mode in ["eager", "graph"]:
        if mode == "graph":
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                execute()
        for seed in [71, 89, 107]:
            torch.manual_seed(seed)
            q.copy_(torch.randn_like(q))
            k.copy_(torch.randn_like(k))
            v.copy_(torch.randn_like(v))
            graph.replay() if mode == "graph" else execute()
            torch.cuda.synchronize()
            expected = reference()
            actual = output.float().cpu()
            err = (actual - expected).abs().max().item()
            torch.testing.assert_close(actual, expected, atol=0.01, rtol=0.03)
            checks.append(
                {
                    "mode": mode,
                    "seed": seed,
                    "max_abs_error": err,
                    "sum": actual.sum().item(),
                }
            )
    assert len({round(x["sum"], 4) for x in checks}) >= 3
    print("QSA_NATIVE_CHECKS", json.dumps(checks), flush=True)
