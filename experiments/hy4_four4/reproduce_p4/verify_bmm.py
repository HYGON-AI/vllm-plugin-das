"""Compare packed BMM kernels on busy, four-rank HY4 P traces (CPU only).

When record_shapes is off, use External id and the verified Cijk_Ailk /
Cijk_Alik split, plus the two resident families for N.  Report unrecognized
kernels explicitly.  Descriptor coverage alone is NOT proof of selection.
"""
import argparse
import collections
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import statistics

def extract(path, budget):
    with gzip.open(path) as f:
        events=json.load(f)['traceEvents']
    cpu={x['args']['External id']:x['args'] for x in events
         if x.get('name')=='aten::bmm' and 'External id' in x.get('args',{})}
    rank=int(re.search(r'rank(\d+)',path.name)[1])
    windows=sorted([e for e in events if e.get('cat')=='gpu_user_annotation' and
        re.fullmatch(r'execute_context_(?:[2-9]|[1-9]\d+)\('+str(budget)+r'\)_generation_0\(0\)',e.get('name',''))],key=lambda e:e['ts'])
    kernels=[e for e in events if e.get('cat')=='kernel']
    for e in windows:
        group=[k for k in kernels if k['tid']==e['tid'] and e['ts']<=k['ts']<e['ts']+e['dur']]
        rows=collections.defaultdict(list)
        heads=collections.defaultdict(collections.Counter)
        shape_ns=set()
        names=collections.Counter()
        for k in group:
            a=k.get('args',{})
            name=k['name']
            grid=a.get('grid',(0,0,0))
            match=re.search(r'hy4_mls_resident_heads<576, *true, *(32|64)>',name)
            if match:
                heads[int(match[1])][grid[0]]+=1
            ref=cpu.get(a.get('External id'))
            if not ref:continue
            dims=ref.get('Input Dims')
            if dims:
                h,n,d=dims[0]
                shape_ns.add(n)
                proj={(192,512):'query',(512,256):'value'}.get((d,dims[1][-1]))
            else:
                h=grid[2]
                proj=('query' if 'Cijk_Ailk_Bljk_BBH' in name else
                      'value' if 'Cijk_Alik_Bljk_BBH' in name else None)
            if not proj or h not in (32,64):proj='unknown'
            key=proj+str(h)
            names[key, name.split('_SE_')[0],hashlib.sha256(name.encode()).hexdigest()[:12]]+=1
            rows[key].append(k['dur']/1000)
        if not rows:continue
        inferred=set()
        for h,count in ((64,30),(32,12)):
            if heads[h] and all(x%count==0 for x in heads[h].values()):
                inferred.add(sum(n*(f//count) for n,f in heads[h].items()))
            else:
                inferred.clear()
                break
        if len(shape_ns)==1 and len(inferred)==1 and shape_ns!=inferred:
            raise ValueError(f'{path}: shape/grid mismatch {shape_ns} {inferred}')
        n=next(iter(shape_ns)) if len(shape_ns)==1 else (next(iter(inferred)) if len(inferred)==1 and not shape_ns else None)
        yield dict(rank=rank,frame=e['name'],N=n,shape_measured=len(shape_ns)==1,
                   calls={key:len(ms) for key,ms in rows.items()},ms={key:sum(ms) for key,ms in rows.items()},
                   kernels=[list(k)+[count] for k,count in names.items()])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces',nargs='+',type=Path)
    p.add_argument('--budget',type=int,default=40832)
    p.add_argument('--table',type=Path)
    args=p.parse_args()
    rows=[x for t in args.traces for x in extract(t,args.budget)]
    hist=collections.Counter((x['rank'],x['N']) for x in rows)
    kernels=collections.Counter()
    failures=0
    for row in rows:
        if row['calls']!={'query64':30,'query32':12,'value64':30,'value32':12}:failures+=1
        for *key,count in row['kernels']:kernels[tuple(key)]+=count
    print('rank_windows',len(rows),'unclassified_windows',failures,'measured_N',sum(r['shape_measured'] for r in rows))
    print('N histogram per rank',hist)
    for k,c in sorted(kernels.items()):
        print('actual_kernel',*k,c)
    if args.table:
        with args.table.open() as f:
            entries={(r['transA'],int(r['N']),int(r['batch_count'])) for r in csv.DictReader(f)}
        for op,t in [('query','N'),('value','T')]:
            print('potential CSV matches',op,sum(all((t,row['N'],h) in entries for h in (32,64)) for row in rows),'/',len(rows))
    if not rows or failures:raise SystemExit(1)
    for key in ('query64','query32','value64','value32','query','value'):
        totals=[sum(ms for k,ms in row['ms'].items() if k.startswith(key)) for row in rows]
        print(key,'rank_window_median_ms',round(statistics.median(totals),3),'mean_ms',round(statistics.mean(totals),3))

if __name__=='__main__':main()
