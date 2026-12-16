"""DP16 trace timeline. Host call times are not device execution times."""
import argparse
import csv
import gzip
import json
import re
from pathlib import Path
from statistics import mean

def worker(p):
    with gzip.open(p) as f:
        data = json.load(f)
    events = sorted((e for e in data['traceEvents'] if e.get('dur',0)>0),
                    key=lambda e:e['ts'])
    markers=[e for e in events if e.get('cat')=='user_annotation'
             and e['name'].startswith('execute_context_')]
    if len(markers)<2:
        raise ValueError('Missing user annotations for consecutive steps: '+p.name)
    end=lambda e:e['ts']+e['dur']
    rows=[]
    for i,m in enumerate(markers):
        stop=markers[i+1]['ts'] if i+1<len(markers) else float('inf')
        active=[e for e in events if m['ts']<=e['ts']<stop]
        gloo=[e for e in active if e.get('cat')=='user_annotation' and
              e['name'] in ('gloo:send','gloo:recv') and e['ts']<end(m)]
        if not gloo:
            raise ValueError('Missing Gloo step, check synchronization mode: '+p.name)
        graphs=[e for e in active if e['name']=='hipGraphLaunch' and e['ts']<end(m)]
        ep=[e for e in active if e.get('cat')=='kernel' and 'deep_ep' in e['name']]
        attn=[e for e in active if e['name']=='vllm::hcu_hyv4_flash_indexer_and_attn'
              and e['ts']>=end(m)]
        rows.append(dict(arrive=gloo[0]['ts'],sync_end=max(map(end,gloo)),
                         submit=graphs[0]['ts'] if len(graphs)==1 else None,
                         returned=end(graphs[0]) if len(graphs)==1 else None,
                         ep_last=max(map(end,ep),default=None),num_ep=len(ep),
                         draft=attn[0]['ts'] if len(attn)==5 else None,
                         draft_last=end(attn[-1]) if len(attn)==5 else None,
                         label=m['name']))
    return data['baseTimeNanoseconds'],rows

def timeline(folder):
    paths=list(folder.glob('*.pt.trace.json.gz'))
    workers={int(re.search(r'_ep(\d+)_',p.name)[1]):worker(p) for p in paths}
    if (len(paths)!=16 or set(workers)!=set(range(16)) or
            len({(t,len(a)) for t,a in workers.values()})!=1):
        raise ValueError('Need 16 aligned single-host workers')
    for i in range(len(workers[0][1])-1):
        cur=[workers[r][1][i] for r in range(16)]
        nex=[workers[r][1][i+1] for r in range(16)]
        arrive=[r['arrive'] for r in nex]
        done=[r['sync_end'] for r in nex]
        if min(done)<max(arrive) or max(r['sync_end'] for r in cur)>=min(arrive):
            raise ValueError('Unaligned collective or incomplete trace')
        lo,hi=arrive.index(min(arrive)),arrive.index(max(arrive))
        out=dict(case=folder.parent.name,step=i+2,early=lo,late=hi,
                 wait_before_last_ms=(max(arrive)-mean(arrive))/1000,
                 arrive_spread_ms=(max(arrive)-min(arrive))/1000,
                 tail_ms=(max(done)-max(arrive))/1000)
        for k in ('sync_end','submit','returned','ep_last','draft','draft_last'):
            v=[r[k] for r in cur]
            good=not any(x is None for x in v)
            if k=='ep_last':
                good=good and len({r['num_ep'] for r in cur})==1
            out[k+'_spread_ms']=(max(v)-min(v))/1000 if good else None
            out[k+'_late_minus_early_ms']=(v[hi]-v[lo])/1000 if good else None
        yield {k:round(v,3) if isinstance(v,float) else v for k,v in out.items()}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths',type=Path,nargs='+')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    records=[r for p in args.paths for r in timeline(p)]
    with args.out.open('x',newline='') as fh:
        w=csv.DictWriter(fh,fieldnames=records[0],lineterminator='\n')
        w.writeheader()
        w.writerows(records)
