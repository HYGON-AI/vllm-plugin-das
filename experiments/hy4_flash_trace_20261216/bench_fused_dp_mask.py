"""Standalone one-device graph equivalence and timing checks for fused_dp_mask."""
import argparse
import importlib
import json
import os
from pathlib import Path
import statistics
import sys
import types
from unittest.mock import patch

import torch

HERE = Path(__file__).resolve().parent
# No vLLM side effects or model imports.
package = types.ModuleType('mask_trial')
package.__path__ = [str(Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')]
sys.modules[package.__name__] = package
phase = importlib.import_module('mask_trial.deepep1536_phase')
kernel = importlib.import_module('mask_trial.fused_dp_mask')
FLAG = 'HCU_HY4_FLASH_FUSED_DP_MASK'
ENV = 'HCU_HY4_FLASH_EXPERIMENTAL_SUPERNODE16'


def base(active, x, weights, ids):
    return (torch.where(active, x, 0), torch.where(active, weights, 0),
            torch.where(active, ids, -1))


def inputs(n):
    flag = torch.ones((), dtype=torch.bool, device='cuda')
    x = torch.randn((n, 1536), device='cuda', dtype=torch.bfloat16)
    w = torch.randn((n, 16), device='cuda', dtype=torch.float32)
    ids = torch.randint(-1, 512, (n, 16), device='cuda', dtype=torch.long)
    if n:
        x.view(torch.int16)[0, :9] = torch.tensor(
            [0, -32768, 1, -32767, 0x7F80, -128, 0x7FC0, 0x7FE1, -1],
            dtype=torch.int16, device='cuda')
        w.view(torch.int32)[0, :9] = torch.tensor(
            [0, -2147483648, 1, -2147483647, 0x7F800000, -8388608,
             0x7FC00000, 0x7FABCDEF, -1], dtype=torch.int32, device='cuda')
        ids[0, :6] = torch.tensor([-1, 0, 511, 512, 1 << 45, -(1 << 45)],
                                   device='cuda', dtype=torch.long)
    return flag, x, w, ids


def check(actual, expected):
    assert len(actual) == len(expected) == 3
    for u, v in zip(actual, expected):
        assert u.shape == v.shape and u.dtype == v.dtype and u.device == v.device
        assert torch.equal(u.contiguous().view(torch.uint8), v.contiguous().view(torch.uint8)), u.dtype


def fallback_checks():
    a, x, w, i = inputs(60)
    cases = [inputs(0), inputs(129), (a,x[:,:1535],w,i),
             (a,x,w[:,:15].contiguous(),i[:,:15].contiguous()),
             (a,x,w,i[:,:15].contiguous()), (a,x,w[:,:15].contiguous(),i),
             (a,x.t().contiguous().t(),w,i), (a,x,w.t().contiguous().t(),i),
             (a,x,w,i.t().contiguous().t()), (a,x.float(),w,i), (a,x,w.double(),i),
             (a,x,w,i.int())]
    with patch.object(kernel, 'fused_dp_mask', side_effect=AssertionError('unexpected fast path')):
        for vals in cases:
            assert not phase._can_fuse_graph_mask(*vals)
            for live in (False, True):
                vals[0].fill_(live)
                check(phase.mask_graph_inputs(*vals), base(*vals))
        for key in (FLAG, ENV):
            with patch.dict(os.environ, {key: '0'}):
                check(phase.mask_graph_inputs(a,x,w,i), base(a,x,w,i))
        for invalid in [a.reshape(1),a.int(),torch.ones((),dtype=torch.bool)]:
            try:
                phase.mask_graph_inputs(invalid,x,w,i)
            except RuntimeError as ex:
                assert 'must share its input device' in str(ex)
            else:
                raise AssertionError('invalid active mask accepted')
    return len(cases)


def capture(fn, data, layers):
    stream = torch.cuda.current_stream()
    for _ in range(5):
        fn(*data)
    stream.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        for _ in range(layers):
            out = fn(*data)
    return graph, out


def pair(n, layers, loops, rounds):
    data = inputs(n)
    a, x, w, ids = data
    assert phase._can_fuse_graph_mask(*data)
    baseline = capture(base, data, layers)
    fused = capture(phase.mask_graph_inputs, data, layers)
    for j, enabled in enumerate((False, True, False, True, True, False, True)):
        a.fill_(enabled)
        x[-1,-1].fill_(j)
        w[-1,-1].fill_(-j)
        ids[-1,-1].fill_(j*17)
        expected = base(*data)
        for g, out in (baseline, fused):
            g.replay()
            check(out,expected)
    out = {}
    for enabled in (True, False):
        a.fill_(enabled)
        samples = [[],[]]
        for _ in range(4):
            baseline[0].replay()
            fused[0].replay()
        torch.cuda.synchronize()
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        end.record()
        end.synchronize()
        for trial in range(rounds):
            for which in ((0,1) if trial % 2 == 0 else (1,0)):
                g = (baseline,fused)[which][0]
                start.record()
                for _ in range(loops):
                    g.replay()
                end.record()
                end.synchronize()
                samples[which].append(start.elapsed_time(end)*1000/(layers*loops))
        def summary(data):
            return {'median_us':statistics.median(data),'min_us':min(data),'max_us':max(data)}
        b, f = map(summary, samples)
        out['live' if enabled else 'idle'] = {
            'base':b, 'fused':f, 'speedup':b['median_us']/f['median_us'],
            'saved_ms_per_41_masks':41*(b['median_us']-f['median_us'])/1000,
            'samples_us':samples}
    print('DP_MASK_GRAPH',n,json.dumps(out),flush=True)


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--loops',type=int,default=16)
    p.add_argument('--rounds',type=int,default=9)
    p.add_argument('--rows',type=int,nargs='+',default=[60,66])
    args = p.parse_args()
    assert __debug__ and args.loops>0 and args.rounds>0
    assert torch.cuda.is_available() and torch.cuda.device_count()==1, 'bind exactly one visible device'
    torch.cuda.set_device(0)
    os.environ[FLAG]=os.environ[ENV]='1'
    torch.manual_seed(24733)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        fallback = fallback_checks()
        print('DP_MASK_FALLBACK_PASS', fallback,flush=True)
        shapes = (1,2,4,6,12,18,24,30,36,42,48,54,60,66,72,128)
        with patch.object(kernel, 'fused_dp_mask', wraps=kernel.fused_dp_mask) as call:
            for n in shapes:
                data=inputs(n)
                saved=[v.clone() for v in data[1:]]
                for live in (True, False):
                    data[0].fill_(live)
                    actual=phase.mask_graph_inputs(*data)
                    check(actual,base(*data))
                    check(data[1:],saved)
                    assert all(v.is_contiguous() and v.data_ptr()!=u.data_ptr()
                               for v,u in zip(actual,data[1:]))
            assert call.call_count==2*len(shapes)
        print('DP_MASK_BITS_PASS', shapes,flush=True)
        for n in args.rows:
            pair(n,41,args.loops,args.rounds)
    stream.synchronize()
    print('DP_MASK_ALL_PASS',flush=True)


if __name__=='__main__':
    main()
