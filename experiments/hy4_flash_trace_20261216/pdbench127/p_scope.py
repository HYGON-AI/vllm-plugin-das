"""Measure a contiguous trace window using the union of activity on all streams."""
from collections import Counter, defaultdict
import csv
import gzip
import json
from pathlib import Path
import re
import sys

from p_hotspots import charges, group
from prefill_steps import TAG, DEVICE


def measure(file):
    with gzip.open(file) as f:
        trace=json.load(f)['traceEvents']
    annotations=defaultdict(list)
    devices=[]
    for event in trace:
        if event.get('dur',0)<=0:
            continue
        start=event['ts']
        end=start+event['dur']
        if event.get('cat')=='gpu_user_annotation':
            m=TAG.fullmatch(event['name'])
            if m:
                annotations[event['tid']].append((start,end,int(m[1]),int(m[2])))
        if event.get('cat') in DEVICE:
            devices.append((start,end,group(event['name'],event.get('args',{})),None))
    steps=sorted(max(annotations.values(),key=lambda a:sum(y-x for x,y,*_ in a)))
    times=Counter()
    previous=None
    for a,b,n,tokens in steps:
        if previous is not None:
            assert previous<=a
            times['between_idle']+=charges(previous,a,devices)[1]
            times['between']+=a-previous
        previous=b
        events=[x for x in devices if x[0]<b and x[1]>a]
        assert sum(x[2]=='MegaMoE' for x in events)==41
        assert sum(x[2]=='MLA' for x in events)==42
        times['within_idle']+=charges(a,b,events)[1]
    first,last=steps[0][0],steps[-1][1]
    exclusive,idle,multi=charges(first,last,devices)
    assert abs(idle-times['within_idle']-times['between_idle'])<0.01
    times.update(span=last-first,idle=idle,overlap=multi)
    for i,dt in exclusive.items():
        label=devices[i][2]
        if label.startswith('RCCL/'):
            label='AllGather' if label.endswith('_allgather_base') else 'other_RCCL'
        if label not in ('MegaMoE','AllGather','other_RCCL','MLA','MQA','GEMM other','GEMM I8'):
            label='others'
        times[label]+=dt
    assert abs(sum(exclusive.values())+idle+multi-times['span'])<0.01
    return int(re.search(r'_rank(\d+)\.',file.name)[1]),[(n,t) for _,_,n,t in steps],times


def summary(folder):
    all_times=Counter()
    shape=None
    seen=set()
    for path in sorted(folder.glob('*.pt.trace.json.gz')):
        rank,steps,t=measure(path)
        if rank in seen or (shape and steps!=shape):
            raise ValueError('mismatched ranks or trace shapes')
        shape=steps
        seen.add(rank)
        all_times.update(t)
    if seen!=set(range(16)):
        raise ValueError('incomplete trace set')
    total=all_times['span']
    print(folder.name,shape)
    return [dict(item=key,mean_ms=round(value/16000,4),share=round(value/total,7))
            for key,value in all_times.most_common()]


if __name__=='__main__':
    stats=summary(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(stats[0]))
        out.writeheader()
        out.writerows(stats)
    print(' '.join('%s %.2f%%'%(x['item'],100*x['share']) for x in stats))
