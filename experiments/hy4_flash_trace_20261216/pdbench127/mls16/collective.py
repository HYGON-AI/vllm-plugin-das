"""PCP gathers in separate torch profiles. Attribute overlap, never infer wire time."""
import csv
import gzip
import json
from pathlib import Path
import re
import statistics
import sys
from collections import Counter

def read(path):
    rank=int(re.search(r'_rank(\d+)\.',path.name)[1])
    with gzip.open(path) as f:
        meta=json.load(f)
    events=meta['traceEvents']
    runs=sorted((e for e in events if e.get('cat')=='kernel'
                 and e['args'].get('Collective name')=='_allgather_base'),key=lambda e:e['ts'])
    ids={e['args']['correlation'] for e in runs}
    calls={e['args']['correlation']:e for e in events if e.get('cat')=='cuda_runtime'
           and e.get('args',{}).get('correlation') in ids}
    labels=[e['name'] for e in events if e.get('cat')=='user_annotation' and e['name'].startswith('execute_context_')]
    steps=5-labels.count('execute_context_0(0)_generation_0(0)')
    if len(labels)!=5 or steps<4 or len(runs) not in (109*steps,67*steps) or len(runs)!=len(ids) or len(calls)!=len(runs):
        raise ValueError(f'{path}: check capture metadata, got {len(runs)} gathers, {len(calls)} launches')
    result=[]
    per=len(runs)//steps
    for i in range(steps):
        group=runs[i*per:i*per+per]
        n,r=divmod(group[-1]['args']['In msg nelems'],3072)
        if n<1 or r:
            raise ValueError('missing hidden states')
        tags=[]
        for j,e in enumerate(group):
            a=e['args']
            size=a['In msg nelems']
            if size%n or a['Out msg nelems']!=size*16:
                raise ValueError('unknown exchange width')
            kind=f"{a['dtype']}_{size//n}"
            tags.append(kind)
            host=calls[a['correlation']]
            if 'Launch' not in host['name'] or 'Graph' in host['name']:
                raise ValueError('need eager capture for host correlation')
            result.append((i,j,n,a['Seq'],kind,host['ts'],e['ts'],e['ts']+e['dur']))
        want={'BFloat16_128':12,'Long_3':12,'BFloat16_3072':1}
        if per==109:
            want.update(BFloat16_512=42,BFloat16_64=42)
        else:
            want.update(Byte_656=42)
        if Counter(tags)!=want:
            raise ValueError(Counter(tags))
    return meta['baseTimeNanoseconds'],rank,result

def summary(root):
    group={}
    clocks=set()
    for path in (root/'profiles/p16').glob('*.pt.trace.json.gz'):
        base,rank,rows=read(path)
        group[rank]=rows
        clocks.add(base)
    if len(clocks)!=1 or set(group)!=set(range(16)):
        raise ValueError('need one clock and full group')
    output=[]
    for records in zip(*(group[r] for r in range(16)),strict=True):
        keys={row[:5] for row in records}
        if len(keys)!=1:
            raise ValueError('mismatched shape or sequence')
        step,index,n,seq,kind=next(iter(keys))
        api,start,end=zip(*(r[5:] for r in records))
        def mean_before(t):
            return statistics.mean(max(0,min(t,b)-a) for a,b in zip(start,end))
        output.append(dict(step=step,index=index,rows=n,seq=seq,kind=kind,
            api_range_us=max(api)-min(api),last_api=api.index(max(api)),
            start_range_us=max(start)-min(start),last_gpu=start.index(max(start)),
            mean_us=statistics.mean(end)-statistics.mean(start),
            before_last_host_us=mean_before(max(api)),
            before_last_gpu_us=mean_before(max(start)),
            common_us=max(0,min(end)-max(start))))
    with (root/'gathers.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(output[0]))
        w.writeheader()
        w.writerows(output)
    print(root.name,'per step in ms, mean / before last HIP submit / before last device entry / common')
    for kind in ['all',*sorted({r['kind'] for r in output})]:
        rows=[r for r in output if kind=='all' or r['kind']==kind]
        print(kind,*(round(sum(r[col] for r in rows)/(1000*len({r["step"] for r in rows})),3) for col in
              ['mean_us','before_last_host_us','before_last_gpu_us','common_us']),flush=True)

if __name__=='__main__':
    for arg in sys.argv[1:]:
        summary(Path(arg))
