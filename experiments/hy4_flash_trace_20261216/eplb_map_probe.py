"""Isolated CPU or one-card test of the D16 remap and counter only.

The default is CPU. --one-card requires a dedicated device, one visible card,
the static_candidate source tree and torch. No model, vLLM or process group.
"""
import argparse
import json
from pathlib import Path
import statistics as st
import sys
from time import perf_counter
from types import ModuleType


def load():
    package=ModuleType('_isolated_d16')
    package.__path__=[str(Path(__file__).resolve().parents[2]/'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')]
    sys.modules[package.__name__]=package
    from _isolated_d16 import flash_static_routing as rt
    return rt


def probe(n,device,rt):
    import torch
    order=torch.randperm(512,device=device)
    inverse=torch.argsort(order)
    tokens=torch.empty((n,16),dtype=torch.long,device=device)
    padding=torch.empty(n,dtype=torch.bool,device=device)
    active=torch.empty((),dtype=torch.bool,device=device)
    hist=torch.zeros(513,dtype=torch.long,device=device)
    expert_ref=torch.randn(512,32,device=device,dtype=torch.bfloat16)
    physical=expert_ref[order]
    def remap():
        return rt._physical_ids(tokens,inverse)
    def record():
        return rt.record_counts(hist,rt._calibration_ids(tokens,padding,active))
    def fill(i):
        tokens.random_(0,512)
        tokens[:,0]=-1
        tokens[-1,3]=511
        tokens[0,2]=0
        padding.copy_((torch.arange(n,device=device)+i)%7==0)
        active.fill_(i!=1)
    graph=device=='cuda'
    fill(0)
    if graph:
        for _ in range(5):
            remap()
            record()
        torch.cuda.synchronize()
        m=torch.cuda.CUDAGraph()
        r=torch.cuda.CUDAGraph()
        with torch.cuda.graph(m):
            got=remap()
        with torch.cuda.graph(r):
            record()
    for i in range(5):
        fill(i)
        hist.zero_()
        before=tokens.clone()
        if graph:
            m.replay()
            r.replay()
        else:
            got=remap()
            record()
        assert torch.equal(tokens,before)
        assert torch.equal(got<0,tokens<0)
        assert torch.equal(physical[got[got>=0]],expert_ref[tokens[tokens>=0]])
        cpu_tokens=tokens.cpu()
        cpu_tokens[padding.cpu() | (~active.cpu())]=-1
        gold=torch.bincount((cpu_tokens+1).flatten(),minlength=513)
        assert torch.equal(hist.cpu(),gold)
    result=dict(rows=n,device=device,checks=5)
    if graph:
        # Time remapping only. Recording occurs in a different calibration run.
        g=torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            for _ in range(41):
                last=remap()
        for _ in range(5):g.replay()
        torch.cuda.synchronize()
        start=torch.cuda.Event(enable_timing=True)
        stop=torch.cuda.Event(enable_timing=True)
        samples=[]
        for _ in range(9):
            start.record()
            for rep in range(20):g.replay()
            stop.record()
            stop.synchronize()
            samples.append(start.elapsed_time(stop)*1000/(20*41))
        result['median_remap_us_per_layer']=st.median(samples)
        result['median_remap_ms_per_five_steps']=st.median(samples)*205/1000
        result['samples_us_per_layer']=samples
    return result


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--one-card',action='store_true')
    args=p.parse_args()
    if not __debug__:raise RuntimeError('Assertions must be enabled')
    import torch
    rt=load()
    if args.one_card:
        if torch.cuda.device_count()!=1:raise RuntimeError('bind a single idle card')
        torch.cuda.set_device(0)
    torch.random.default_generator.manual_seed(193)
    if args.one_card:torch.cuda.manual_seed(193)
    with torch.no_grad():
        for n in (12,18,24,60,66):
            print('MAP_PROBE',json.dumps(probe(n,'cuda' if args.one_card else 'cpu',rt)))
    if not args.one_card:assert not torch.cuda.is_initialized()
    print('REMAP_AND_COUNTER_PASS', 'ONE_CARD' if args.one_card else 'CPU_ONLY')


if __name__=='__main__':main()
