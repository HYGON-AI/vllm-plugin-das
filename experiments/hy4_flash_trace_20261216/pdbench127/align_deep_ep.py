"""Compare consecutive, complete DP16 steps within the same diagnostic trace."""
import argparse
import collections
import gzip
import json
from pathlib import Path
import re
from statistics import mean
from inspect_trace import family
from trace_gaps import union, intersect, duration

LAYERS=41
RANKS=16
SKEW_US=200
DEVICE={'kernel','gpu_memcpy','gpu_memset'}


def extract(path):
    with gzip.open(path) as f:
        data=json.load(f)
    gpu=[]
    gloo=[]
    ends=[]
    for e in data['traceEvents']:
        if not e.get('dur',0)>0:
            continue
        n=e['name']
        a=e['ts']
        b=a+e['dur']
        if e.get('cat') in DEVICE:
            gpu.append((a,b,n))
            if 'deep_ep::internode_ll::combine<' in n:
                ends.append(b)
        if n in ('gloo:send', 'gloo:recv'):
            gloo.append((a,b))
    if not ends or len(ends)%LAYERS:
        raise ValueError('Missing or incomplete combine sequence: '+path.name)
    return data['baseTimeNanoseconds'],sorted(ends)[LAYERS-1::LAYERS],sorted(gpu),union(gloo)


def window(r,start,stop):
    _,_,device,gloo=r
    members=collections.Counter()
    calls=collections.Counter()
    events=[]
    for a,b,n in device:
        if a<stop and b>start:
            x=max(start,a)
            y=min(stop,b)
            events.append((x,y))
            key=family(n)
            members[key]+=(y-x)/1000
            calls[key]+=1
    if calls['combine']!=LAYERS or calls['dispatch']!=LAYERS:
        raise ValueError('Misaligned expert boundary')
    active=union(events)
    gaps=[(b,c) for (_,b),(c,_) in zip([(start,start)]+active,active+[(stop,stop)]) if c-b>=1000]
    return dict(span=(stop-start)/1000,active=duration(active),gaps1ms=duration(gaps),
                gloo_overlap_ms=duration(intersect(gaps,gloo)),**members)


def align(folder):
    files=list(folder.glob('*.pt.trace.json.gz'))
    workers={int(re.search(r'_ep(\d+)_',f.name)[1]):extract(f) for f in files}
    if (len(files)!=RANKS or set(workers)!=set(range(RANKS))
            or len({r[0] for r in workers.values()})!=1):
        raise ValueError('Expected all 16 ranks on one host')
    points=sorted((ts,i,n) for i,(_,ends,_,_) in workers.items() for n,ts in enumerate(ends))
    clusters=[]
    for p in points:
        if not clusters or p[0]-clusters[-1][0][0]>SKEW_US:
            clusters.append([])
        clusters[-1].append(p)
    aligned=[]
    all_ranks=set(range(RANKS))
    for g in clusters:
        if len(g)!=len({i for _,i,_ in g}):
            raise ValueError('Ambiguous alignment')
        if len(g)==RANKS:
            aligned.append({i:(ts,n) for ts,i,n in g})
    if len(aligned)<2:
        raise ValueError('Not enough common steps')
    intervals=[]
    for left,right in zip(aligned,aligned[1:]):
        if any(right[i][1]!=left[i][1]+1 for i in all_ranks):
            raise ValueError('Nonconsecutive common steps')
        intervals.extend(window(workers[i],left[i][0],right[i][0]) for i in all_ranks)
    fields=sorted({k for step in intervals for k in step})
    averages={k:round(mean(r.get(k,0) for r in intervals),4) for k in fields}
    return dict(capture=folder.name,layers=LAYERS,ranks=RANKS,
                end_skew_limit_us=SKEW_US,
                boundary_rank_counts=[len(c) for c in clusters],
                boundary_missing=[sorted(all_ranks-{i for _,i,_ in c}) for c in clusters],
                aligned_steps=len(aligned),intervals_per_rank=len(aligned)-1,
                mean_per_step_ms=averages)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('folder',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    r=align(args.folder)
    args.out.write_text(json.dumps(r,indent=2)+'\n')
    print(r['capture'],r['boundary_rank_counts'],r['mean_per_step_ms'])
