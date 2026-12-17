"""Account for P device overlap once across all streams, within complete steps.

Only 'solo' time is additive across symbols. A collective can include waiting
for peers. Neither exclusive time nor the sum of launches is a speedup estimate.
"""
import argparse
import collections
import csv
import gzip
import json
from pathlib import Path
import re
import statistics as stats

from prefill_steps import TAG, DEVICE
from inspect_trace import family

def group(name, args):
    if 'w4a8_mls_decode_4w_kernel' in name:
        return 'MegaMoE/MLS-4w'
    if 'w4a8_mls_decode_1w_kernel' in name:
        return 'MegaMoE/MLS-1w'
    if 'w4a8_mls_fused_kernel' in name:
        return 'MegaMoE/MLS-prefill'
    if 'w4a8_mls_' in name:
        return 'MegaMoE/MLS-setup'
    if name.startswith('ncclDevKernel'):
        return 'RCCL/' + str(args.get('Collective name','unclassified'))
    if 'flash_fwd_fixed_splitkv_mla' in name:
        return 'MLA'
    if 'Cijk_' in name:
        if '_I8BS_' in name:
            return 'GEMM I8'
        return 'GEMM other'
    for match, group_name in (
        ('adaptive_topk_kernel', 'IndexPool adaptive TopK'),
        ('sbtopk::gatherTopK', 'gatherTopK'),
        ('_owned_logits_mask', 'IndexPool mask'),
        ('_topk_live_scores', 'IndexPool scores'),
        ('_indexpool_top511_output', 'IndexPool pack'),
        ('dynamic_scaled_int8_quant_kernel', 'INT8 quantize'),
        ('ConcatMLAQKernel', 'MLA concat Q'),
        ('concat_and_cache_ds_mla_kernel', 'MLA cache'),
        ('sparse_mla_index_remap_kernel', 'MLA remap'),
        ('_ihc_post_kernel', 'ihc post'),
        ('_zero_kv_blocks_kernel', 'KV clear'),
        ('_fwht_quantize', 'FWHT quantize'),
        ('triton_poi_fused', 'Inductor pointwise'),
    ):
        if match in name:
            return group_name
    return family(name)


def charges(a,b,events):
    # Keep a distinct id for every binary so that simultaneous kernels in
    # the same family cannot both get exclusive time.
    marks=[]
    for i,(t,u,_,_) in enumerate(events):
        if u<=a or t>=b:
            continue
        marks.extend([(max(a,t),1,i),(min(u,b),0,i)])
    active=set()
    prev=a
    solo=collections.Counter()
    between=overlap=0.
    for x,start,i in sorted(marks):
        if not active:
            between+=x-prev
        elif len(active)==1:
            if x>prev:
                solo[next(iter(active))]+=x-prev
        else:
            overlap+=x-prev
        if start:
            active.add(i)
        else:
            active.remove(i)
        prev=x
    between+=b-prev
    if active or abs(sum(solo.values())+between+overlap-(b-a))>0.001:
        raise ValueError('invalid time partition')
    return solo,between,overlap


def profile(path):
    rank=int(re.search(r'_rank(\d+)\.',path.name)[1])
    with gzip.open(path) as h:
        trace=json.load(h)['traceEvents']
    spans=collections.defaultdict(list)
    graph=set()
    devices=[]
    for e in trace:
        cat=e.get('cat')
        name=e.get('name','')
        args=e.get('args',{})
        if cat=='cuda_runtime' and name=='hipGraphLaunch' and 'correlation' in args:
            graph.add(args['correlation'])
        if e.get('dur',0)<=0:
            continue
        a=e['ts']
        b=a+e['dur']
        if cat=='gpu_user_annotation':
            match=TAG.fullmatch(name)
            if match and (int(match[1]),int(match[2]))!=(0,0):
                spans[e['tid']].append((a,b,int(match[1]),int(match[2])))
        elif cat in DEVICE:
            devices.append((a,b,(group(name,args),name),args.get('correlation')))
    steps=sorted(max(spans.values(),key=lambda s:sum(b-a for a,b,*_ in s)))
    del trace
    shapes=[]
    counts=collections.Counter()
    total=collections.Counter()
    alone=collections.Counter()
    launches=set()
    graph_ops=collections.Counter()
    last=None
    timings=collections.Counter()
    for a,b,n,t in steps:
        if last is not None:
            if a<last:
                raise ValueError('overlapping steps')
            timings['between_us']+=a-last
        last=b
        shapes.append((n,t))
        in_step=[v for v in devices if v[1]>a and v[0]<b]
        kinds=collections.Counter(k[0] for _,_,k,_ in in_step)
        # Single-tile EP16 controls only. Two preamble kernels precede each
        # 4-wave launch. Exclude tiled runs rather than normalizing them as layers.
        classic = kinds['MegaMoE']==41 and not any(k.startswith('MegaMoE/') for k in kinds)
        mls = (kinds['MegaMoE/MLS-4w']==41 and kinds['MegaMoE/MLS-setup']==82
               and not any(kinds[k] for k in ('MegaMoE','MegaMoE/MLS-1w','MegaMoE/MLS-prefill')))
        if not (classic or mls) or kinds['MLA']!=42:
            raise ValueError(f'check partial step {path} {n} {t}')
        exclusive,idle,shared=charges(a,b,in_step)
        timings.update(span_us=b-a,idle_us=idle,multi_us=shared,solo_us=sum(exclusive.values()))
        for i,(start,end,key,corr) in enumerate(in_step):
            total[key]+=min(b,end)-max(a,start)
            counts[key]+=1
            alone[key]+=exclusive[i]
            if corr in graph:
                graph_ops[key]+=1
                launches.add(corr)
    timings.update(confirmed_graph_calls=len(launches),hipGraphLaunch_in_trace=len(graph))
    return rank,shapes,timings,(counts,total,alone,graph_ops)


def summarize(folder):
    samples={}
    expected=None
    for f in sorted(folder.glob('*.pt.trace.json.gz')):
        r,shapes,timings,measures=profile(f)
        if r in samples or not shapes or (expected and expected!=shapes):
            raise ValueError('bad rank or inconsistent steps')
        samples[r]=(timings,measures)
        expected=shapes
    if set(samples)!=set(range(16)):
        raise ValueError('need one trace from each P rank')
    n=len(expected)
    def aggregate(raw):
        data=[]
        for _,measures in samples.values():
            counters=[]
            for m in measures:
                counter=collections.Counter()
                for k,x in m.items():
                    counter[k if raw else (k[0],'')]+=x
                counters.append(counter)
            data.append(counters)
        rows=[]
        keys=set().union(*(d[0] for d in data))
        for k in sorted(keys):
            count,duration,alone,graph=([d[i][k] for d in data] for i in range(4))
            rows.append(dict(group=k[0],n_steps=n,mean_calls=stats.mean(count)/n,
                             avg_us=sum(duration)/sum(count),ms_step=stats.mean(duration)/n/1000,
                             solo_ms_step=stats.mean(alone)/n/1000,
                             min_rank_ms=min(duration)/n/1000,max_rank_ms=max(duration)/n/1000,
                             graph_correlated_calls=stats.mean(graph)/n,symbol=k[1]))
        expected_ms=stats.mean(v[0]['solo_us'] for v in samples.values())/n/1000
        if abs(expected_ms-sum(x['solo_ms_step'] for x in rows))>1e-5:
            raise ValueError('solo accounting mismatch')
        return sorted(rows,key=lambda x:-x['ms_step'])
    timing=[dict(rank=r,steps=n,shapes=' '.join(f'{x}/{y}' for x,y in expected),
                 **dict(samples[r][0])) for r in range(16)]
    return {'p_groups':aggregate(False),'p_symbols':aggregate(True),'p_coverage':timing}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    report=summarize(args.src)
    args.out.mkdir(parents=True,exist_ok=True)
    for name,rows in report.items():
        tmp=args.out/(name+'.csv.new')
        with tmp.open('w') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader()
            w.writerows(rows)
        tmp.replace(args.out/(name+'.csv'))
    print(args.src.name,[(x['group'],round(x['ms_step'],1),round(x['solo_ms_step'],1))
                          for x in report['p_groups'][:12]],flush=True)


if __name__=='__main__':
    main()
