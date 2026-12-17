"""Paired customer client tiers and separate write-path evidence for P16."""
import csv
import json
from pathlib import Path
import statistics as st
import sys
import trace_writes

def check(value,msg):
    if not value:
        raise ValueError(msg)

def load(p):
    return json.loads(p.read_bytes())

def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))

def save(p,items):
    with p.open('w') as f:
        out=csv.DictWriter(f,fieldnames=list(items[0]))
        out.writeheader()
        out.writerows(items)

def writes(path,*,reuse=False):
    bucket=path.name.rsplit('_',1)[1]
    if reuse:
        calls=rows(path/'id_calls.csv')
        check(len(calls) in (64,80),'incomplete rank samples')
        for row in calls:
            for k in ['step','new_rows','rank']:
                row[k]=int(row[k])
            for k in ['pre_hash_us','ids_gpu_us','ids_host_window_us']:
                row[k]=float(row[k])
    else:
        calls=trace_writes.all_ranks(path/'profiles/p16',bucket)
        save(path/'id_calls.csv',calls)
    match={int(a['step']):a for a in rows(path/'arrival.csv') if a['kind']=='Int'}
    recs=[]
    check(len(match)==len(calls)//16,'mismatched Engram steps')
    for i in range(len(match)):
        g={int(c['rank']):c for c in calls if c['step']==i}
        r=match[i]
        for k in ('first','last'):
            check(abs(g[int(r[k])]['pre_hash_us']/1000-float(r[k+'_prehash_ms']))<.001,'clock mismatch')
        recs.append(dict(step=i,new_rows=g[0]['new_rows'],context=g[0]['context'],
             copy_ms=st.median(c['ids_host_window_us'] for c in g.values())/1000,
             copy_gpu_ms=st.median(c['ids_gpu_us'] for c in g.values())/1000,
             prehash_ms=st.median(c['pre_hash_us'] for c in g.values())/1000,
             end_prehash_ms=max(c['pre_hash_us'] for c in g.values())/1000,
             api_range_ms=float(r['call_range_ms']),gpu_ms=float(r['mean_device_ms']),
             before_last_api_ms=float(r['before_last_cpu_ms'])))
    save(path/'id_steps.csv',recs)
    print(path.name,[r['new_rows'] for r in recs],
        {k:round(st.mean(r[k] for r in recs),4) for k in recs[0] if k.endswith('_ms')},flush=True)

def compare(root,bucket):
    left,right=[root/f'fix_p4{x}map_{bucket}' for x in ('w','c')]
    chunks=load(right/'chunks_active.json')
    check(chunks['verified'] and len({p[0] for p in chunks['first_use']})==16,'missing active ranks')
    def fixed(p):
        role=load(p/'state.json')
        args=[x.replace(p.name,'@trial@') for x in role['argv']]
        c=load(p/'p16_control.json')
        bench=load(p/'result.json')
        check(bench['role']=='p' and bench['baseline_metrics']['card_count']==16,'wrong role')
        check(load(p/'numa_check.json')['verified'] and load(p/'prompt_activation.json')['verified'],'inactive')
        check(sum(int(x['completed']) for x in rows(p/'latency.csv'))==1280,'failed client')
        return (args,role['gpus'],role['engram_mode'],[c[k] for k in ('control','release','placement','stage')],
                bench['dataset'],bench['env']['kit_sha256'],bench['slo'],bench['repeat'],
                load(p/'preheat/inputs.json'))
    check(fixed(left)==fixed(right),'unmatched model, command, profile or warmup data')
    pairs=[]
    for a,b in zip(rows(left/'summary_16.csv'),rows(right/'summary_16.csv'),strict=True):
        check(a['C']==b['C'] and a['profile']==b['profile'],'wrong tier')
        d={'profile':a['profile'],'C':a['C']}
        for k in ('RPS','TTFT_ms','P99_ms','hit','input_TPM','uncached_TPM','ttft_spread','qpm_spread'):
            d[k+'_base']=float(a[k])
            d[k+'_chunk']=float(b[k])
        for k in ('RPS','TTFT_ms','P99_ms'):
            d[k+'_pct']=round(100*(float(b[k])/float(a[k])-1),4)
        d['grade_base']=a['grade']
        d['grade_chunk']=b['grade']
        pairs.append(d)
    check([int(p['C']) for p in pairs]==list(range(1,9)),'missing tier')
    save(right/'matched.csv',pairs)
    for p in pairs:
        print(bucket,p['C'],p['RPS_base'],p['RPS_chunk'],p['RPS_pct'],p['TTFT_ms_pct'],p['P99_ms_pct'])

if __name__=='__main__':
    mode,*files=sys.argv[1:]
    if mode in ('trace','reuse'):
        for x in files:
            writes(Path(x),reuse=mode=='reuse')
    elif mode=='pair':
        compare(Path(files[0]),files[1])
    else:
        raise ValueError(mode)
