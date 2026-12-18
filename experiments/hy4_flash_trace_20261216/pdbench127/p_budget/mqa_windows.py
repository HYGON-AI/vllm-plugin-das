"""Attribute IndexPool scoring and selection to actual CPU leaves on all 16 ranks."""
from bisect import bisect_right
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import sys

INDEX = {'vllm::hcu_hyv4_flash_indexer_and_attn','vllm::hcu_hyv4_flash_indexer_and_attn_return'}
CONTEXT = re.compile(r'execute_context_([1-9]\d*)\(([1-9]\d*)\)_generation_0\(0\)')
SYMBOLS = [('paged_mqa_mls_single','aiter'),('paged_mqa_logits_prefill_fp8_kernel','deepgemm'),
           ('_owned_logits_mask','mask'),('_topk_live_scores','scores'),
           ('adaptive_topk_kernel','top512'),('_indexpool_top511_output','top511')]
METRICS = [key for _,key in SYMBOLS]+['other','overlap','gap','span','first_lead']


def check(value, reason):
    if not value:
        raise ValueError(reason)


def category(event):
    return next((family for symbol,family in SYMBOLS if symbol in event['name']),'other')


def preparation(launches, first):
    """Measure the observed same-stream prefix including all work before scoring.

    The CPU wait for a copy may overlap previously submitted device work.
    Never treat this span as an additive estimate of the cost of packing.
    """
    stream = first['tid']
    events = [(e,a) for e,a in launches if e['tid']==stream and e['ts']<first['ts']]
    check(events,'missing attention prefix')
    copies = [(e,a) for e,a in events if e.get('cat')=='gpu_memcpy' and
              (e.get('args',{}).get('kind')=='DtoH' or 'DtoH' in e['name'])]
    spans = [(e['ts'], min(first['ts'],e['ts']+e['dur'])) for e,_ in events]
    end = start = spans[0][0]
    gap = largest = 0
    for a,b in spans:
        gap += max(0,a-end)
        largest = max(largest,a-end)
        end = max(end,b)
    gap += max(0,first['ts']-end)
    largest = max(largest,first['ts']-end)
    return dict(prefix_ms=(first['ts']-start)/1000, prefix_gap_ms=gap/1000,
                prefix_max_gap_ms=largest/1000,
                dtoh_count=len(copies),dtoh_bytes=sum(e['args']['bytes'] for e,_ in copies),
                dtoh_device_ms=sum(e['dur'] for e,_ in copies)/1000,
                dtoh_api_ms=sum(a['dur'] for _,a in copies)/1000)


def rank_data(path):
    rank = int(re.search(r'_rank(\d+)\.',path.name)[1])
    with gzip.open(path) as stream:
        trace=json.load(stream)
    events=trace['traceEvents']
    timeline=sorted((e for e in events if e.get('cat')=='user_annotation'
                     and e['name'].startswith('execute_context_')), key=lambda e:e['ts'])
    steps=[e for e in timeline if CONTEXT.fullmatch(e['name'])]
    check(steps and all(CONTEXT.fullmatch(e['name']) or e['name']=='execute_context_0(0)_generation_0(0)'
                        for e in timeline),'non-P trace or no active P steps')
    leaves=sorted((e for e in events if e.get('cat')=='cpu_op' and e['name'] in INDEX),key=lambda e:e['ts'])
    check(len(leaves)==42*len(steps),'partial attention capture')
    starts=[x['ts'] for x in leaves]
    host={e['args']['correlation']:e for e in events
          if e.get('cat')=='cuda_runtime' and 'correlation' in e.get('args',{})}
    grouped=defaultdict(list)
    for e in events:
        if e.get('cat') not in ('kernel','gpu_memcpy','gpu_memset'):
            continue
        api=host.get(e.get('args',{}).get('correlation'))
        i=bisect_right(starts,api['ts'])-1 if api else -1
        if (i>=0 and api['tid']==leaves[i]['tid'] and api['ts'] < starts[i]+leaves[i]['dur']):
            grouped[i].append((e,api))
        elif category(e)!='other':
            raise ValueError(f"unmatched {e['name'][:70]}")
    observations=[]
    for idx,leaf in enumerate(leaves):
        step,layer=divmod(idx,42)
        ctx=steps[step]
        check(ctx['tid']==leaf['tid'] and ctx['ts']<=leaf['ts']<ctx['ts']+ctx['dur'],'layer order')
        req,tokens=map(int,CONTEXT.fullmatch(ctx['name']).groups())
        launches=sorted(grouped[idx],key=lambda x:x[0]['ts'])
        scoring=[(e,a) for e,a in launches if category(e) in ('deepgemm','aiter')]
        if not scoring:
            continue
        first,api=scoring[0]
        all_scores=[e for e,a in launches if category(e)!='other']
        check(all(e['tid']==first['tid'] for e in all_scores),'score stream changed')
        check(category(all_scores[-1])=='top511','missing Top511')
        events_here=[e for e,a in launches if e['tid']==first['tid']
                     and first['ts']<=e['ts']<=all_scores[-1]['ts']]
        counts=Counter(category(e) for e in events_here)
        n=len(scoring)
        check(all(counts[k]==n for k in ('scores','top512','top511')) and
              counts['mask']==counts['aiter'] and not (counts['aiter'] and counts['deepgemm']),
              f'unmatched scoring/selection {rank,step,layer,counts}')
        totals=Counter()
        end=first['ts']
        # Raw events occasionally overlap at sub-microsecond boundaries.
        # Compute gaps by union. Report the amount double-counted separately.
        for e in events_here:
            totals['gap']+=max(0.0,e['ts']-end)
            totals[category(e)]+=e['dur']
            end=max(end,e['ts']+e['dur'])
        totals['span']=end-first['ts']
        raw=sum(e['dur'] for e in events_here)
        totals['overlap']=max(0.0,raw+totals['gap']-totals['span'])
        totals['first_lead']=first['ts']-api['ts']
        observations.append(dict(rank=rank,step=step,req=req,tokens=tokens,layer=layer,calls=n,
                            first_us=first['ts'],end_us=end, **preparation(launches,first),
                            **{k:totals[k]/1000 for k in METRICS}))
    sparse = [0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41]
    check([(r['step'],r['layer']) for r in observations]==
          [(j,i) for j in range(len(steps)) for i in sparse],
          'sparse scoring sites differ from the 42-layer W4A8 model')
    return trace['baseTimeNanoseconds'],[e['name'] for e in timeline],observations


def prefix_report(all_ranks):
    """Keep per-step, per-rank data so a late worker is visible in the output."""
    for rank, rows in sorted(all_ranks.items()):
        for step in sorted({r['step'] for r in rows}):
            batch=[r for r in rows if r['step']==step]
            totals={k:sum(r[k] for r in batch) for k in
                    ('prefix_ms','prefix_gap_ms','dtoh_count','dtoh_bytes','dtoh_device_ms',
                     'dtoh_api_ms','span','gap','calls','deepgemm','aiter')}
            yield dict(rank=rank,step=step,req=batch[0]['req'],tokens=batch[0]['tokens'],
                       **totals,max_gap_ms=max(r['prefix_max_gap_ms'] for r in batch),
                       dtoh_layers=' '.join(str(r['layer']) for r in batch if r['dtoh_count']))


def review(src,out):
    all_ranks={}
    signatures=set()
    files=[]
    for f in sorted(src.glob('*_rank*.pt.trace.json.gz')):
        origin,names,items=rank_data(f)
        rank=items[0]['rank']
        check(rank not in all_ranks,'duplicate rank')
        all_ranks[rank]=items
        signatures.add((origin,tuple(names),tuple((r['step'],r['layer']) for r in items)))
        files.append(dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()))
    check(set(all_ranks)==set(range(16)) and len(signatures)==1,'incompatible rank samples')
    origin,names,_=signatures.pop()
    aligned=[]
    for rows in zip(*(all_ranks[r] for r in range(16))):
        top=rows[0]
        def skew(field):
            values=[r[field] for r in rows]
            return (max(values)-min(values))/1000
        aligned.append(dict(step=top['step'],req=top['req'],tokens=top['tokens'],layer=top['layer'],
                      start_spread=skew('first_us'),end_spread=skew('end_us'),
                      **{k:mean(r[k] for r in rows) for k in ['calls']+METRICS}))
    # first_lead is the distance from a host submission to kernel start, which
    # includes earlier stream work. Never add this to the device components.
    samples=[]
    for step in sorted({r['step'] for r in aligned}):
        rows=[r for r in aligned if r['step']==step]
        first=rows[0]
        samples.append(dict(step=step,req=first['req'],tokens=first['tokens'],
                       **{k:sum(r[k] for r in rows) for k in ['calls']+METRICS[:-1]},
                       **{k+'_mean':mean(r[k] for r in rows) for k in ('start_spread','end_spread','first_lead')}))
    out.mkdir(parents=True, exist_ok=True)
    for key,rows in [('samples',samples),('prefix',list(prefix_report(all_ranks))),('layers',aligned),('ranks',[x for rows in all_ranks.values() for x in rows]),('files',files)]:
        with (out/(key+'.csv')).open('w') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out/'contexts.json').write_text(json.dumps(dict(origin=origin,timeline=names,slots=len(names),
        active=len(samples),five_or_more=len(samples)>=5),indent=2)+'\n')
    print(out.name,'live',len(samples),'slots',len(names),'calls/score/top512/window/first_lead_ms',flush=True)
    for row in samples:
        print(row['tokens'],*[round(row[k],3) for k in ('calls','aiter','deepgemm','top512','span','first_lead_mean')],flush=True)


if __name__=='__main__':
    review(*map(Path,sys.argv[1:]))
