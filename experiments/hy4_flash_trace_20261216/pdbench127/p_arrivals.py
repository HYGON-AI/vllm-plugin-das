"""Check entry and exit skew of real GPU collectives across 16 local P ranks."""
import collections
import csv
import gzip
import json
import re
import statistics
import sys
from pathlib import Path


def one(path):
    a=json.load(gzip.open(path))
    rank=int(re.search(r'_rank(\d+)\.',path.name)[1])
    kernels=[]
    api={}
    for e in a['traceEvents']:
        args=e.get('args',{})
        if e.get('cat')=='cuda_runtime' and 'correlation' in args:
            api[args['correlation']]=e
        if e.get('cat')=='kernel' and e.get('dur',0)>0:
            name=e['name']
            if name.startswith('ncclDevKernel'):
                if args['Group size']!=16:
                    raise ValueError('non-16 collective')
                key=(args['Collective name'],args['Seq'],args['In msg nelems'],args['dtype'])
            elif 'mega_moe_w4a8_kernel' in name:
                key=('MegaMoE',0,0,'')
            else:
                continue
            kernels.append((e['ts'],e['ts']+e['dur'],key,args['correlation']))
    data=[]
    for start,end,key,corr in sorted(kernels):
        event=api.get(corr)
        api_start=event['ts'] if event else None
        if event and event['name'] not in ('hipExtLaunchKernel','hipLaunchKernel','hipGraphLaunch'):
            raise ValueError('unknown launcher')
        data.append((key,start,end,api_start))
    return rank,a['baseTimeNanoseconds'],data


def measure(folder):
    workers={}; bases=set()
    for path in folder.glob('*.pt.trace.json.gz'):
        rank,base,ks=one(path)
        if rank in workers:
            raise ValueError('duplicate rank')
        workers[rank]=ks
        bases.add(base)
    if len(bases)!=1 or set(workers)!=set(range(16)) or len(set(map(len,workers.values())))!=1:
        raise ValueError('missing ranks or different lengths/time bases')
    # Ordering between the compute and communication stream can differ. Match
    # RCCL by group-specific sequence and match MegaMoE separately by layer index.
    aligned=collections.defaultdict(dict)
    for rank,ks in workers.items():
        idx=0
        for key,t,u,v in ks:
            if key[0]=='MegaMoE':
                key=(key[0],idx,*key[2:])
                idx+=1
            if rank in aligned[key]:
                raise ValueError('Ambiguous match')
            aligned[key][rank]=(t,u,v)
    rows=[]
    for key,group in aligned.items():
        if len(group)!=16:
            raise ValueError(f'incomplete {key}')
        starts=[x[0] for x in group.values()]
        ends=[x[1] for x in group.values()]
        last=max(starts)
        cpu=[x[2] for x in group.values() if x[2] is not None]
        last_rank=max(group,key=lambda x:group[x][0])
        rows.append(dict(op=key[0],seq=key[1],elements=key[2],dtype=key[3],
                         mean_us=statistics.mean(ends)-statistics.mean(starts),
                         start_spread_us=last-min(starts),end_spread_us=max(ends)-min(ends),
                         latest_rank=last_rank,
                         before_last_start_us=statistics.mean(min(last,u)-t for t,u,v in group.values()),
                         before_last_cpu_us=(statistics.mean(max(0,min(max(cpu),u)-t) for t,u,v in group.values())
                                             if len(cpu)==16 else None),
                         overlap_us=max(0,min(ends)-last)))
    return rows


def report(folder, output):
    events=measure(folder)
    with output.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(events[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(events)
    print(folder.name)
    for op in sorted({x['op'] for x in events}):
        rows=[x for x in events if x['op']==op]
        late=collections.Counter()
        for r in rows:
            late[r['latest_rank']]+=r['before_last_start_us']/1000
        print(op,len(rows),{k:round(sum(r[k] for r in rows)/1000,2)
              for k in ('mean_us','before_last_start_us','before_last_cpu_us','overlap_us','end_spread_us')
              if all(r[k] is not None for r in rows)},[(r,round(v,2)) for r,v in late.most_common(3)])


if __name__=='__main__':
    report(Path(sys.argv[1]),Path(sys.argv[2]))
