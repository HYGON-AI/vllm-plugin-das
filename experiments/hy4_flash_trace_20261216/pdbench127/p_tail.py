"""Inspect client intervals; preserve slow requests and look for concurrent host activity."""
import collections
import csv
import json
import pathlib
import re
import statistics
import sys

def main(path):
    path=path.resolve()
    root=path.parent
    if path.name=='extra_p':
        logs=root/'extra_p.host.csv'
    elif path.name=='p_only':
        root=path.parents[2]/'p'
        logs=root/(path.parents[1].name.split('_')[-1]+'.host.csv')
    else:
        raise ValueError('expected saved P results')
    # Client time.perf_counter() is CLOCK_MONOTONIC on this host. Convert only
    # the mtimes to that scale and keep host run queues distinct from blocking.
    hist=collections.defaultdict(list)
    offsets=[]
    with logs.open() as f:
        for r in csv.DictReader(f):
            t=int(r['mono_ns'])/1e9
            offsets.append(int(r['real_ns'])/1e9-t)
            hist[r['name']].append((t,int(r['rq_wait_ns'])/1e6,int(r['runtime_ns'])/1e6))
    if not offsets or max(offsets)-min(offsets)>0.1:
        raise ValueError('clock discontinuity or missing samples')
    offset=statistics.median(offsets)
    files=[(f.stat().st_mtime-offset,f.name) for f in (root/'cc/triton').glob('**/*.json')
           if not f.name.startswith('__grp__')]
    data=[]
    for file in sorted(path.glob('c*_r*.json'),key=lambda f:tuple(map(int,re.findall(r'\d+',f.stem)))):
        r=json.loads(file.read_bytes())
        tt=r['ttfts']
        assert len(tt)==len(r['start_times'])==r['completed'] and r['failed']==0
        first=sorted(s+t for s,t in zip(r['start_times'],tt))
        duration,a,b=max((b-a,a,b) for a,b in zip(first,first[1:]))
        assert abs(first[-1]-min(r['start_times'])-r['duration'])<2
        waits={}
        for worker,x in hist.items():
            # Bracket the whole gap with the closest samples. This is an upper
            # bound on run queue waiting within the gap, not its cause.
            lo=max((q for q in x if q[0]<=a),default=None)
            hi=min((q for q in x if q[0]>=b),default=None)
            if lo and hi and a-lo[0]<1.1 and hi[0]-b<1.1:
                assert hi[1]>=lo[1]
                waits[worker]=hi[1]-lo[1]
        data.append(dict(tier=file.stem,completed=len(tt),over_7s=sum(t>=7 for t in tt),
            median_ms=round(1000*statistics.median(tt),2),p99_ms=round(r['p99_ttft_ms'],2),
            max_interval_ms=round(duration*1000,2),preceding_responses=first.index(a)+1,
            sampled_threads=len(waits),max_runqueue_bound_ms=round(max(waits.values()),2) if waits else None,
            cache_records=' '.join(sorted({n for t,n in files if a<=t<=b}))))
    w=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)


if __name__=='__main__':
    main(pathlib.Path(sys.argv[1]))
