# SPDX-License-Identifier: Apache-2.0
"""Exercise real grouped routers on a single HCU without loading model weights."""

import json
import statistics
from types import SimpleNamespace as NS
from unittest.mock import patch


def main():
    import torch
    from hcu_adapter.bridges.vllm import hcu_runtime_plugin

    hcu_runtime_plugin()
    from hcu_vllm_das.models.hy_v4_flash import fused_routing as gate
    from hcu_vllm_das.models.hy_v4_flash.aiter_w4a8_moe import HYV4FlashAiterW4A8Config
    from hcu_vllm_das.models.hy_v4_flash.router import stable_sigmoid_topk
    from vllm import config
    from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import (
        GroupedTopKRouter,
    )

    print("Loaded gate", gate.__file__, flush=True)
    if not torch.version.hip or torch.cuda.device_count() != 1:
        raise RuntimeError("Assign exactly one HCU")
    torch.manual_seed(128)
    bias = torch.linspace(-0.1, 0.1, 512, device="cuda")
    scale = 3.998

    def router():
        return GroupedTopKRouter(
            top_k=16,
            global_num_experts=512,
            num_expert_group=1,
            topk_group=1,
            renormalize=True,
            scoring_func="sigmoid",
            routed_scaling_factor=scale,
            e_score_correction_bias=bias,
            skip_padding=True,
        )

    stock = router()
    cfg = NS(
        parallel_config=NS(
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            enable_expert_parallel=False,
            enable_elastic_ep=False,
            enable_eplb=False,
        ),
        kernel_config=NS(moe_backend="aiter"),
        model_config=NS(hf_text_config=NS(model_type="hy_v4_flash")),
        speculative_config=NS(method="dfly"),
        kv_transfer_config=None,
        offload_config=NS(uva=NS(cpu_offload_gb=0), prefetch=NS(offload_group_size=0)),
    )
    quant = object.__new__(HYV4FlashAiterW4A8Config)
    with patch.object(config, "get_current_vllm_config", return_value=cfg):
        for tp, dp in ((4, 1), (2, 2), (1, 4)):
            cfg.parallel_config.tensor_parallel_size = tp
            cfg.parallel_config.data_parallel_size = dp
            r = router()
            gate.bind_native_fused_router(r, quant)
            if (r._compute_routing.__func__ is gate._compute_routing) != (tp > 1):
                raise RuntimeError(f"Invalid binding for {tp=} {dp=}")
            if tp == 4:
                fused = r

    for m in (6, 24, 32, 48, 64, 96):
        hidden = torch.ones(m, 1536, dtype=torch.bfloat16, device="cuda")
        x = torch.randn(m, 512, device="cuda")
        other = torch.randn_like(x)
        logits = x.clone()

        def capture(r, hidden=hidden, logits=logits):
            for _ in range(4):
                r._compute_routing(hidden, logits, torch.int32)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, stream=torch.cuda.current_stream()):
                w, i = r._compute_routing(hidden, logits, torch.int32)
            return g, w, i

        graphs = [capture(r) for r in (stock, fused)]
        if m not in fused._hcu_d4_router_capture_rows:
            raise RuntimeError("Fused gate never captured")
        sets = order = drift = 0
        for seq, values in enumerate((x, other, x, other, x)):
            logits.copy_(values)
            for g, _, _ in graphs:
                g.replay()
            _, w, i = graphs[1]
            ew, ei = stable_sigmoid_topk(logits, bias, 16, True, scale)
            torch.testing.assert_close(i, ei, rtol=0, atol=0)
            torch.testing.assert_close(w, ew, rtol=2e-6, atol=2e-7)
            _, _sw, si = graphs[0]
            sets += int((i.sort().values != si.sort().values).any(-1).sum())
            order += int((i != si).any(-1).sum())
            if seq == 0:
                s0 = si.clone()
                f0, w0 = i.clone(), w.clone()
            elif seq % 2 == 0:
                drift += int((s0 != si).any(-1).sum())
                torch.testing.assert_close(i, f0, rtol=0, atol=0)
                torch.testing.assert_close(w, w0, rtol=0, atol=0)
        times = [[], []]
        for loop in range(9):
            for j in [loop % 2, 1 - loop % 2]:
                a, b = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                a.record()
                for _ in range(100):
                    graphs[j][0].replay()
                b.record()
                b.synchronize()
                times[j].append(a.elapsed_time(b) * 10)
        print(
            json.dumps(
                {
                    "m": m,
                    "rows": 5 * m,
                    "sets_changed": sets,
                    "slots_changed": order,
                    "stock_repeat_slot_changes": drift,
                    "stock_us": statistics.median(times[0]),
                    "stable_us": statistics.median(times[1]),
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    import torch

    with torch.cuda.stream(torch.cuda.Stream()):
        main()
