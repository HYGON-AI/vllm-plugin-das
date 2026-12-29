# SPDX-License-Identifier: Apache-2.0
"""Align inter-step device gaps and allocator retries on a single node."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import re

from audit_alloc import read_events


def union_ms(spans):
    total = 0
    prev = float('-inf')
    for a,b in sorted(spans):
        total += max(0,b-max(a,prev))
        prev = max(prev,b)
    return round(total/1000,3)


def inspect_trace(d, rank, events, budget):
    ev = d['traceEvents']
    origin = d['baseTimeNanoseconds']/1e9
    gpu = [e for e in ev if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset')]
    main = Counter(e['tid'] for e in gpu).most_common(1)[0][0]
    steps = sorted((e for e in ev if e.get('cat')=='gpu_user_annotation'
                    and e['tid']==main and e['name'].startswith('execute_context_')),
                   key=lambda e:e['ts'])
    runtime = [e for e in ev if e.get('cat')=='cuda_runtime']
    mallocs = sorted((e for e in runtime if e['name']=='hipMalloc'),key=lambda e:e['ts'])
    frees = [e for e in runtime if e['name']=='hipFree']
    comm = [e for e in gpu if 'ncclDevKernel' in e['name']]
    for j,(left,right) in enumerate(zip(steps,steps[1:])):
        if not all(f'({budget})_generation_0(0)' in s['name'] for s in (left,right)):
            continue
        a = left['ts']+left['dur']
        b = right['ts']
        if b<=a:
            continue
        def spans(es):
            return [(max(a,e['ts']),min(b,e['ts']+e['dur'])) for e in es
                    if e['ts']<b and e['ts']+e['dur']>a]
        attempts = []
        for epoch,pid,device,size in events:
            if device!=rank or not origin+left['ts']/1e6<=epoch<=origin+b/1e6:
                continue
            matches=[e for e in mallocs if e['tid']==pid and e['args'].get('bytes')==size]
            t=(epoch-origin)*1e6
            near=[e for e in matches if abs(e['ts']+e['dur']-t)<2000]
            if len(near)!=1:
                continue
            following=next((e for e in matches if e['ts']>near[0]['ts'] and e['ts']<=b),None)
            attempts.append(dict(mib=size/2**20,epoch=epoch,
                                 next_same_size_ms=round((following['ts']-t)/1000,3) if following else None))
        c=spans(comm)
        yield dict(rank=rank,index=j,step=left['name'],following=right['name'],
                   begin=origin+a/1e6,end=origin+b/1e6,ms=round((b-a)/1000,3),
                   idle_ms=round((b-a)/1000-union_ms(spans(gpu)),3),
                   hipFree_ms=union_ms(spans(frees)),hipFree_count=len(spans(frees)),
                   collective_ms=union_ms(c),first_collective_ms=round((min(x for x,y in c)-a)/1000,3) if c else None,
                   allocator_warnings=attempts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('log',type=Path)
    p.add_argument('traces',type=Path,nargs=4)
    p.add_argument('--year',type=int,required=True)
    p.add_argument('--budget',type=int,default=40800)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args()
    warnings=list(read_events(args.log,args.year))
    frames={}
    for f in args.traces:
        rank=int(re.search(r'rank(\d+)\.',f.name)[1])
        with gzip.open(f) as stream:
            frames[rank]=list(inspect_trace(json.load(stream),rank,warnings,args.budget))
    if set(frames)!=set(range(4)) or not frames[0] or len(set(map(len,frames.values())))!=1:
        raise ValueError('Need matched complete rank windows')
    for group in zip(*(frames[r] for r in range(4))):
        if len({(x['index'],x['step'],x['following']) for x in group})!=1:
            raise ValueError('Step mismatch')
        if max(x['begin'] for x in group)-min(x['begin'] for x in group)>.05:
            raise ValueError('Unaligned step boundaries')
        print(group[0]['index'],[tuple(x[k] for k in ('ms','idle_ms','hipFree_ms','collective_ms')) for x in group],
              [(x['rank'],a['mib']) for x in group for a in x['allocator_warnings']])
    args.out.write_text(json.dumps(frames,indent=2)+'\n')
