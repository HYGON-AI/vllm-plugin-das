"""Full-length, single-pair viability checks using the original pdbench.bench and disjoint preheat data."""
from pathlib import Path
import sys,time,re
sys.path.insert(0,'/root/chenhw5-hy4-20261216/benchidx')
from extend_p import ROOT, config,load,check,sha,read,write
tag,bucket=sys.argv[1:]
check(re.fullmatch(r'tp(2|4|8|16)_q[0-9]+_v[0-9]+',tag) and bucket in ('256k','1m'),'test identity')
path=ROOT/tag/'gpu0'
kit,_=load(bucket)
args=config(bucket)
args.base_url='http://127.0.0.1:31000'
src=ROOT/'p_shapes_1218'/bucket
meta=read(src/'inputs.json')
check(meta['profile']=='hy4-flash-'+bucket,'profile')
check(read(path.parent/'status.json')['bucket']==bucket and not (path.parent/'STOP').exists(),'wrong service')
dest=path/('pilot_'+bucket)
dest.mkdir(mode=0o700)
results=[]
def snap(fname):
    return kit.scrape_snapshot(args.base_url+'/metrics',kit.HIT+kit.PRE,str(dest/fname))[0]
def compiled():return len(list((path/'cc/triton').rglob('*.ttir')))
for c,slot,n in [(1,1,12),(2,4,24)]:
    for r in (1,2,3):
        check(not (ROOT/'STOP').exists() and not (path.parent/'STOP').exists(),'stopping')
        name=f'w{r}_c{c}'
        ds=src/f'w{r}_c{slot}.jsonl'
        check(sha(ds)==meta['preheat'][ds.name],'preheat file changed')
        a=snap(name+'_before.txt')
        jit=compiled()
        start=time.time()
        d=kit.bench(args,str(ds),c,1,n,0,str(dest),name,'ttft,e2el')
        b=snap(name+'_after.txt')
        item=dict(name=name,source=ds.name,trial='preheat_only',c=c,n=n,r=r,start=start,elapsed=time.time()-start,
                  ttir_delta=compiled()-jit,preemptions=kit.delta(a,b,kit.PRE[0]),
                  hit=kit.ratio(kit.delta(a,b,kit.HIT[0]),kit.delta(a,b,kit.HIT[1])),
                  rps=d['request_throughput'],ttft_ms=d['mean_ttft_ms'],failed=d['failed'],
                  completed=d['completed'],mean_tokens=d['total_input_tokens']/n)
        results.append(item)
        write(dest/'pilot.json',results)
        print(item,flush=True)
        check(d['completed']==n and d['failed']==0 and d['total_output_tokens']==n
              and abs(item['mean_tokens']/kit.PROTO['input_mean']-1)<=kit.PROTO['input_tol'],'request failed')
        if r>1 and item['ttir_delta']==item['preemptions']==0 and item['hit'] is not None and kit.PROTO['p_hit_min']<=item['hit']<=kit.PROTO['p_hit_max'] and kit.spread([item['ttft_ms'],results[-2]['ttft_ms']])<.08:
            break
