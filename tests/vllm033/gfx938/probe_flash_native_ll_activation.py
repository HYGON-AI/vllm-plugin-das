"""Qualify Flash activation against installed native arithmetic, not text output."""
import inspect
import json
import os
from pathlib import Path

import lightop
import torch

from hcu_vllm_das.models.hy_v4_flash.deepep1536_ll_rows import activate_quantize


def reference(x, counts):
    op = getattr(lightop, 'fuse_silu_mul_clamp_quant_ep', None)
    if not callable(op):
        raise RuntimeError('Installed native masked activation is unavailable')
    q, scale = op(x, limit=10., mask_m=counts, expect_m=x.shape[1])
    return q.view(*x.shape[:-1], 1536), scale.view(*x.shape[:-1], 1)


def check(actual, expected, counts):
    q, scale = actual
    gold, gold_scale = expected
    mask = torch.arange(q.shape[1], device=q.device)[None, :] < counts[:, None]
    if not mask.any():
        return {'live_rows': 0, 'different_int8_values': 0, 'max_scale_error': 0}
    mismatch = int((q[mask] != gold[mask]).sum())
    scale_error = float((scale[mask] - gold_scale[mask]).abs().max())
    assert mismatch == 0, ('INT8 byte mismatch', mismatch)
    torch.testing.assert_close(scale[mask], gold_scale[mask], rtol=0, atol=0)
    return {'live_rows': int(mask.sum()), 'different_int8_values': mismatch,
            'max_scale_error': scale_error}


def main():
    torch.cuda.set_device(0)
    os.environ['HCU_HY4_FLASH_NATIVE_LL_OPTIMIZATIONS'] = '1'
    results = []
    for experts, rows in ((64, 512), (64, 1024), (128, 512)):
        torch.manual_seed(421 + experts + rows)
        x = torch.randn(experts, rows, 3072, device='cuda', dtype=torch.bfloat16) * 12
        y = torch.empty(experts, rows, 1536, device='cuda', dtype=torch.bfloat16)
        pattern = [0, 1, 7, 16, 31, 128, 129, rows]
        counts = torch.tensor([pattern[i % len(pattern)] for i in range(experts)],
                              device='cuda', dtype=torch.int32)
        gold = reference(x, counts)
        for workers in (16, 32, 64, 128):
            os.environ['HCU_HY4_FLASH_LL_ACTIVATION_WORKERS'] = str(workers)
            check(activate_quantize(x, y, counts), gold, counts)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = activate_quantize(x, y, counts)
            graph.replay()
            detail = check(output, gold, counts)
            # Replay with different values and a hot row beyond a 128-row hint.
            x.normal_()
            counts.fill_(0)
            counts[0] = min(rows, 257)
            new_gold = reference(x, counts)
            graph.replay()
            changed = check(output, new_gold, counts)
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(100):
                graph.replay()
            stop.record()
            stop.synchronize()
            results.append(dict(experts=experts, rows=rows, workers=workers,
                                initial=detail, changed=changed,
                                hot_expert_graph_microseconds=start.elapsed_time(stop) * 10))
            # Restore the full pattern for the next worker configuration.
            counts.copy_(torch.tensor([pattern[i % len(pattern)] for i in range(experts)],
                                      device='cuda', dtype=torch.int32))
            gold = reference(x, counts)
        counts.zero_()
        check(activate_quantize(x, y, counts), reference(x, counts), counts)
    print(json.dumps({'result': 'passed', 'native_int8_and_scales_exact': True,
                      'cases': results}, indent=2), flush=True)


if __name__ == '__main__':
    main()
