"""Separate pre-arrival and post-arrival sections of DP16 CPU sync in one host."""
from pathlib import Path
import argparse,csv,gzip,json,statistics,re


def worker(p):
    with gzip.open(p) as f:
        raw=json.load(f)
    base=raw['baseTimeNanoseconds']
    pairs=sorted((e['ts'],e['ts']+e['dur'],e['name']) for e in raw['traceEvents']
        if e.get('cat')=='user_annotation' and e.get('dur',0)>0)
    out=[]
    for begin,end,name in pairs:
        if not name.startswith('execute_context_'): continue
        rx=[(t,u) for t,u,k in pairs if k=='gloo:recv' and begin<=t<end]
        tx=[(t,u) for t,u,k in pairs if k=='gloo:send' and begin<=t<end]
        if len(rx)!=4 or len(tx)!=4:
            raise ValueError(f'{p.name} unexpected messages {len(rx)}/{len(tx)}')
        out.append((min(t for t,u in rx+tx),max(u for t,u in rx+tx)))
    return base,out


def compare(folder):
    paths=list(folder.glob('*.pt.trace.json.gz'))
    ranks={int(re.search('_ep(\\d+)_',p.name)[1]):worker(p) for p in paths}
    if len(paths)!=16 or set(ranks)!=set(range(16)) or len({(b,len(t)) for b,t in ranks.values()})!=1:
        raise ValueError('Need sixteen aligned workers')
    rows=[]
    for i in range(len(ranks[0][1])):
        start=[ranks[r][1][i][0] for r in range(16)]
        finish=[ranks[r][1][i][1] for r in range(16)]
        if min(finish)<max(start): raise ValueError('Skew or unaligned steps')
        if i and min(start)<prev: raise ValueError('Overlapping cross-rank iterations')
        prev=max(finish)
        rows.append(dict(case=folder.parent.name,step=i+1,late_rank=start.index(max(start)),
              arrival_spread_ms=round((max(start)-min(start))/1000,3),
              tail_after_last_arrival_ms=round((max(finish)-max(start))/1000,3),
              avg_window_ms=round((statistics.mean(finish)-statistics.mean(start))/1000,3),
              avg_before_last_arrival_ms=round((max(start)-statistics.mean(start))/1000,3)))
    return rows


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('paths',nargs='+',type=Path)
    parser.add_argument('--out',default='sync_skew.csv')
    a=parser.parse_args()
    data=[]
    for p in a.paths:
        chunk=compare(p)
        data+=chunk
        print(p.parent.name,chunk[-1],flush=True)
    with open(a.out,'w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
