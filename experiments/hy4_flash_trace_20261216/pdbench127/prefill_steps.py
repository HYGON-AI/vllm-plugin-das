"""Compare replay steps with their own shapes. One row per complete 16-way step."""
from pathlib import Path
import collections
import csv
import gzip
import json
import re
import statistics
import sys

from inspect_trace import family

TAG = re.compile(r'execute_context_(\d+)\((\d+)\)_generation_0\(0\)')
DEVICE = ('kernel', 'gpu_memcpy', 'gpu_memset')


def analyze_one(path):
    with gzip.open(path) as h:
        events = json.load(h)['traceEvents']
    rank = int(re.search(r'_rank(\d+)\.',path.name)[1])
    ranges = collections.defaultdict(list)
    dev = []
    for event in events:
        cat=event.get('cat')
        if cat not in DEVICE and cat!='gpu_user_annotation':
            continue
        if event.get('dur',0)<=0:
            continue
        start,end = event['ts'], event['ts']+event['dur']
        if cat in DEVICE:
            dev.append((start,end,family(event['name'])))
        else:
            m = TAG.fullmatch(event['name'])
            if m:
                ranges[event['tid']].append((start,end,int(m[1]),int(m[2])))
    # A GPU annotation on a side stream may represent only a small subrange.
    # Select the stream with the largest total annotation coverage on this rank.
    steps = sorted(max(ranges.values(),key=lambda spans:sum(b-a for a,b,*_ in spans)))
    dev.sort()
    out = []
    previous = None
    for a,b,requests,tokens in steps:
        if previous is not None and previous>a:
            raise ValueError('overlapping foreground ranges')
        timers = collections.Counter()
        calls = collections.Counter()
        last = a
        gaps = []
        for start,end,k in dev:
            if end <= a:
                continue
            if start >= b:
                break
            if start > last:
                gaps.append((start-last)/1000)
            last=max(last,end)
            timers[k]+=(min(end,b)-max(start,a))/1000
            calls[k]+=1
        if b>last:
            gaps.append((b-last)/1000)
        if calls['MegaMoE']!=41 or calls['MLA']!=42:
            raise ValueError(f'Incomplete step in {path.name}: {calls}')
        out.append(dict(requests=requests,tokens=tokens,span=(b-a)/1000,idle=sum(gaps),
                        gaps1ms=sum(g for g in gaps if g>=1),max_idle=max(gaps,default=0),
                        between=None if previous is None else (a-previous)/1000,
                        active=(b-a)/1000-sum(gaps),**dict(timers)))
        previous=b
    return rank,out


def summarize(src):
    samples={}
    for f in sorted(src.glob('*.pt.trace.json.gz')):
        rank,steps=analyze_one(f)
        if rank in samples:
            raise ValueError('repeated rank')
        samples[rank]=steps
    if set(samples)!=set(range(16)) or len(set(map(len,samples.values())))!=1:
        raise ValueError('incomplete set of ranks or steps')
    metrics=['span','active','idle','gaps1ms','max_idle','between','MLA','MQA','MegaMoE',
             'RCCL','ihc1','ihc2','copy','other_vector','other']
    for i in range(len(samples[0])):
        step=[samples[r][i] for r in range(16)]
        shapes={(r['requests'],r['tokens']) for r in step}
        if len(shapes)!=1:
            raise ValueError('different shape across ranks')
        n,tokens=next(iter(shapes))
        values=dict(source=src.name,step=i,requests=n,tokens=tokens)
        for k in metrics:
            vals=[r.get(k,0.) for r in step if r.get(k,0.) is not None]
            values[k]=round(statistics.mean(vals),4) if vals else None
        for k in ('RCCL','MegaMoE','MLA'):
            values[k+'_min']=round(min(r[k] for r in step),4)
            values[k+'_max']=round(max(r[k] for r in step),4)
        yield values


if __name__=='__main__':
    rows=list(summarize(Path(sys.argv[1])))
    if not rows:
        raise ValueError('no P steps')
    writer=csv.DictWriter(sys.stdout,fieldnames=list(rows[0].keys()),lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
