"""Intervals in microseconds. Merged device timelines and host overlap in torch profiles."""
import argparse, collections, csv, gzip, json, re, statistics, sys
from pathlib import Path
from inspect_trace import family


def union(spans):
    out=[]
    for a,b in sorted(spans):
        if a>=b: continue
        if out and a<=out[-1][1]:
            out[-1]=(out[-1][0],max(b,out[-1][1]))
        else:
            out.append((a,b))
    return out


def intersect(x,y):
    i=j=0
    while i<len(x) and j<len(y):
        a,b=x[i]; c,d=y[j]
        if a<d and b>c:
            yield max(a,c),min(b,d)
        if b<=d: i+=1
        else: j+=1


def duration(spans):
    return sum((b-a) for a,b in spans)/1000


def short(n):
    if n.startswith('Memcpy'): return n.split(' (')[0]
    k=family(n)
    return k if k!='other' else n.split('<')[0][:50]


def extract(f):
    with gzip.open(f) as fh:
        raw=json.load(fh)
    spans=collections.defaultdict(list)
    dev=[]
    shapes=[]
    counts=collections.Counter()
    for e in raw['traceEvents']:
        if e.get('dur',0)<=0: continue
        a=e['ts']; b=a+e['dur']; n=e.get('name',''); c=e.get('cat')
        if c in ('kernel','gpu_memcpy','gpu_memset'):
            dev.append((a,b,n))
        if c in ('user_annotation','gpu_user_annotation') and n.startswith('execute_context_'):
            if c=='gpu_user_annotation': spans['gpu'].append((a,b))
            else:
                spans['cpu'].append((a,b))
                shapes.append(n.split('execute_context_')[1])
        if n.startswith('gloo:'): spans['gloo'].append((a,b))
        if c=='cuda_runtime' and 'Synchronize' in n: spans['sync'].append((a,b))
        if c in ('cuda_runtime','cpu_op'): spans['recorded_cpu'].append((a,b))
    dev.sort()
    if not dev: raise RuntimeError(str(f))
    info={k:union(v) for k,v in spans.items()}
    gaps=[]; largest=[]; start=end=dev[0][0]; prev=''
    for a,b,n in dev:
        if a-end>=1000:
            gaps.append((end,a))
            key=short(prev)+' -> '+short(n)
            counts[key]+=a-end
            largest.append((a-end,key,end))
        if b>end:
            end=b
            prev=n
    inside=list(intersect(gaps,info.get('gpu',[])))
    data={'long_ms':duration(gaps),'gpu_step_ms':duration(inside),
          'outside_gpu_step_ms':duration(gaps)-duration(inside),
          'max_ms':max((b-a for a,b in gaps),default=0)/1000,
          'apply_pair_ms':counts['_apply_write_kernel -> _apply_write_kernel']/1000,
          'copy_pair_ms':counts['Memcpy DtoH -> Memcpy HtoD']/1000}
    for k in ('cpu','gloo','sync','recorded_cpu'):
        data[k+'_overlap_ms']=duration(intersect(gaps,info.get(k,[])))
    return data,gaps,raw.get('baseTimeNanoseconds'),shapes,counts


def analyze(name,folder):
    files=sorted(Path(folder).glob('*.pt.trace.json.gz'))
    rows=[]; overlap=None; bases=set(); shapes=collections.Counter()
    pairs=collections.Counter()
    for f in files:
        data,gaps,base,names,counts=extract(f)
        bases.add(base)
        rows.append(data)
        overlap=gaps if overlap is None else list(intersect(overlap,gaps))
        shapes.update(names); pairs.update(counts)
    if not rows: raise ValueError(f'No profiles {folder}')
    avg={k:round(statistics.mean(r[k] for r in rows),3) for k in rows[0]}
    synced=len(bases)==1 and None not in bases
    summary=dict(case=name,ranks=len(rows),**avg,
        all_ranks_gap_ms=round(duration(overlap),3) if synced else None,
        steps=dict(shapes),largest_pairs_us=dict(pairs.most_common(6)))
    print(name,avg,summary['all_ranks_gap_ms'],shapes.most_common(4),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('folders',nargs='+',type=Path)
    parser.add_argument('--out',type=Path,default=Path('trace_gaps.json'))
    args=parser.parse_args()
    rows=[]
    for folder in args.folders:
        rows.append(analyze(folder.parent.name if folder.name=='trace' else folder.name,folder))
        args.out.write_text(json.dumps(rows,indent=2)+'\n')
