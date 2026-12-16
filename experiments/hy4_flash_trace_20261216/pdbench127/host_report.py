"""Report main-thread run-queue waits separately from time blocked or off-CPU."""
import csv
import sys
import collections
from pathlib import Path

def report(path):
    last={}; totals=collections.defaultdict(collections.Counter)
    with path.open() as f:
        for row in csv.DictReader(f):
            pid=row['pid']
            old=last.get(pid)
            last[pid]=row
            if old is None: continue
            d={k:int(row[k])-int(old[k]) for k in ['mono_ns','runtime_ns','rq_wait_ns','slices']}
            if min(d.values())<0 or d['mono_ns']==0: raise ValueError('counter discontinuity')
            t=totals[pid]
            t.update(d)
            t['changed_sample_cpu']+=row['cpu']!=old['cpu']
            t['samples']+=1
    for pid,t in sorted(totals.items(),key=lambda e:-e[1]['rq_wait_ns']):
        yield dict(name=last[pid]['name'],pid=pid,samples=t['samples'],seconds=round(t['mono_ns']/1e9,2),
            run_ms=round(t['runtime_ns']/1e6,2),queue_wait_ms=round(t['rq_wait_ns']/1e6,2),
            queue_wait_pct=round(100*t['rq_wait_ns']/t['mono_ns'],3),
            changed_sample_cpu=t['changed_sample_cpu'],slices=t['slices'])

if __name__=='__main__':
    data=list(report(Path(sys.argv[1])))
    if not data: raise SystemExit('No sufficient samples')
    w=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
