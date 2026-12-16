"""Check actual Flash LL router attachment, padding and compiled replay."""
import json
import os
from types import SimpleNamespace as NS
from unittest.mock import patch

os.environ['HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS'] = '1'
# Native LL owns negative-ID padding, independently of generic Core flags.
os.environ['VLLM_MOE_SKIP_PADDING'] = '0'

import torch
import vllm.config
import vllm.forward_context as context_module
from vllm.model_executor.layers.fused_moe.router.grouped_topk_router import GroupedTopKRouter

from hcu_vllm_das.models.hy_v4_flash import fused_routing as target
from hcu_vllm_das.models.hy_v4_flash.w4a8 import HYV4FlashW4A8Config


def make_router():
    return GroupedTopKRouter(
        top_k=16, global_num_experts=512, num_expert_group=1, topk_group=1,
        renormalize=True, scoring_func='sigmoid', routed_scaling_factor=3.998,
        e_score_correction_bias=torch.linspace(-.1, .1, 512, device='cuda'),
        skip_padding=False)


def check(router, logits, padding, actual, dtype):
    scores = torch.sigmoid(logits)
    chosen = torch.argsort(scores + router.e_score_correction_bias,
                          dim=-1, descending=True, stable=True)[:, :16]
    weights = scores.gather(1, chosen)
    weights = weights / weights.sum(1, keepdim=True) * router.routed_scaling_factor
    chosen = chosen.masked_fill(padding[:, None], -1)
    weights = weights.masked_fill(padding[:, None], 0)
    assert actual[1].dtype == (torch.int32 if dtype == torch.int32 else torch.int64)
    torch.testing.assert_close(actual[1].long(), chosen, rtol=0, atol=0)
    torch.testing.assert_close(actual[0], weights, rtol=2.e-6, atol=2.e-7)
    assert torch.isfinite(actual[0]).all()


def main():
    torch.cuda.set_device(0)
    config = NS(
        parallel_config=NS(tensor_parallel_size=1, pipeline_parallel_size=1,
            data_parallel_size=8, prefill_context_parallel_size=1,
            decode_context_parallel_size=1, enable_expert_parallel=True,
            all2all_backend='deepep_low_latency', enable_eplb=False,
            enable_elastic_ep=False),
        model_config=NS(hf_text_config=NS(flash_deepep_native1536=True)),
        offload_config=NS(uva=NS(cpu_offload_gb=0),
                          prefetch=NS(offload_group_size=0)))
    quant = HYV4FlashW4A8Config.__new__(HYV4FlashW4A8Config)
    results = []
    with patch.object(vllm.config, 'get_current_vllm_config', lambda: config):
        for rows in (1, 6, 12, 18, 24, 30, 66, 72, 128):
            torch.manual_seed(1230 + rows)
            hidden = torch.randn(rows, 1536, dtype=torch.bfloat16, device='cuda')
            logits = torch.randn(rows, 512, device='cuda')
            padding = torch.arange(rows, device='cuda') % 3 == 1
            context = NS(is_padding=padding)
            router = make_router()
            target.bind_native_fused_router(router, quant)
            assert router._hcu_flash_native_ll
            assert router._compute_routing.__func__ is target._compute_routing
            with patch.object(context_module, 'is_forward_context_available', lambda: True), \
                    patch.object(context_module, 'get_forward_context', lambda: context):
                for dtype in (None, torch.int32, torch.int64):
                    check(router, logits, padding, router._compute_routing(hidden, logits, dtype), dtype)
                if rows in (6, 18, 66):
                    compiled = torch.compile(
                        lambda x, l: router._compute_routing(x, l, torch.int64), fullgraph=True)
                    compiled(hidden, logits)
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        actual = compiled(hidden, logits)
                    for delta in (.03125, -.0625):
                        logits.add_(delta)
                        padding.copy_(torch.arange(rows, device='cuda') % 3 == 0)
                        logits[padding] = float('nan')
                        graph.replay()
                        check(router, logits, padding, actual, torch.int64)
                        logits[padding] = 0
                    padding.fill_(True)
                    logits.fill_(float('nan'))
                    graph.replay()
                    check(router, logits, padding, actual, torch.int64)
                    results.append(dict(rows=rows, fullgraph_changed_replay=True))
                else:
                    results.append(dict(rows=rows, all_index_dtypes=True))
        # The opt-in is required on this topology.
        os.environ.pop('HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS')
        unbound = make_router()
        target.bind_native_fused_router(unbound, quant)
        assert unbound._compute_routing.__func__ is GroupedTopKRouter._compute_routing
    print(json.dumps({'result': 'passed', 'actual_native_ll_attachment': True,
                      'cases': results}, indent=2), flush=True)


if __name__ == '__main__':
    main()
