"""Use device events only. Sum by operator family, use a union across streams for gaps."""
import csv, json, gzip, sys, collections, statistics, re
from pathlib import Path

def family(n):
    for key, label in [('flash_fwd_fixed_splitkv_mla','MLA'),('FillFunctor<c10::BFloat16','BF16-fill'),('FillFunctor<','other-fill'),('compare_scalar_kernel','compare'),('deep_ep::internode_ll::combine','combine'),('deep_ep::internode_ll::dispatch','dispatch'),('_ihc_pre_stage1','ihc1'),('_ihc_pre_stage2','ihc2'),('mega_moe_w4a8','MegaMoE'),('paged_mqa','MQA'),('ncclDevKernel','RCCL'),('Memcpy','copy'),('vectorized_elementwise','other_vector')]:
        if key in n: return label
    return 'other'
def run(path):
    with gzip.open(path) as f: events=json.load(f)['traceEvents']
    spans=[]; grouped=collections.defaultdict(list)
    for e in events:
        if e.get('cat') not in {'kernel','gpu_memcpy','gpu_memset'} or e.get('dur',0)<=0: continue
        spans.append((e['ts'],e['ts']+e['dur']))
        grouped[family(e['name'])].append(e['dur'])
    spans.sort()
    gaps=[]; end=spans[0][0]
    for start,finish in spans:
        if start>end: gaps.append(start-end)
        end=max(end,finish)
    span=end-spans[0][0]
    return {'span':span/1000,'idle':sum(gaps)/1000,'gaps1ms':sum(d for d in gaps if d>=1000)/1000,'maxgap':max(gaps, default=0)/1000, **{k:sum(v)/1000 for k,v in grouped.items()},**{k+'_calls':len(v) for k,v in grouped.items()}}
if __name__=='__main__':
    root=Path(sys.argv[1])
    samples={}
    old=next((root.parents[2]/'review_20261215').glob('accept70_p40960m85*/trace/d/joint_d_477f610f2552_dp0_*.pt.trace.json.gz'))
    samples['old_dp0']=run(old)
    for name in ['d256','d256_opt03c176','d1m_opt03c176','p256_v2','p1m_v2']:
        results=[run(p) for p in sorted((root/name/'trace').glob('*.pt.trace.json.gz'))]
        assert len(results)==16,(name,len(results))
        samples[name]={k:statistics.mean(x.get(k,0) for x in results) for k in set.union(*(set(x) for x in results))}
    with open('trace_recheck.csv','w') as f:
        fields=['case']+sorted(set.union(*(set(x) for x in samples.values())))
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n')
        w.writeheader()
        for name,vals in samples.items():
            row={key:round(value,4) for key,value in vals.items()}
            w.writerow({'case':name,**row})
            print(name,{k:row.get(k) for k in ('span','idle','gaps1ms','MLA','BF16-fill','ihc1','combine','dispatch','MegaMoE','MQA','RCCL')})
