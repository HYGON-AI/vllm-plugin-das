"""Prime newly started followers only while the leader is running the independent pilot."""
import sys,subprocess,os,time,json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0,'/root/chenhw5-hy4-20261216/benchidx')
from extend_p import load,read,write,check,ROOT,sha,config
sys.path.insert(0,str(Path(__file__).resolve().parent))
from local_pool import build
root=ROOT/'tp2_q8192_v7'
out=root/'priming'
def safe():
    return (read(root/'status.json')['phase']=='pilot' and read(root/'measure.json')['phase']=='await_ready'
            and not any(x.exists() for x in (ROOT/'STOP',root/'STOP',root/'NEXT',root/'STOP_POOL',root/'failure.json',root/'expansion/failure.json')))
def prime(pair):
    i,url=pair
    args=config(bucket)
    args.base_url=url
    suffix=f'{bucket}_{2*i}'
    check(safe(),'wrong phase')
    dest=out/suffix
    dest.mkdir()
    before=kit.scrape_snapshot(url+'/metrics',kit.HIT+kit.PRE,str(dest/'before.txt'))[0]
    start=time.time()
    d=kit.bench(args,str(ds),1,1,5,0,str(dest),'compile','ttft,e2el')
    after=kit.scrape_snapshot(url+'/metrics',kit.HIT+kit.PRE,str(dest/'after.txt'))[0]
    record=dict(t0=start,t1=time.time(),success=d['completed'],failed=d['failed'],ttfts=d['ttfts'],
            preemptions=kit.delta(before,after,kit.PRE[0]),instance=i,url=url,workload=bucket,measured=False)
    write(dest/'warm.json',record)
    print(record,flush=True)
    check(d['completed']==5 and d['failed']==0 and d['total_output_tokens']==5,'priming failed')
if __name__=='__main__':
    assert safe() and not out.exists()
    services=list(enumerate(build(root)))[1:]
    assert len(services)==7
    for i,_ in services:
        log=(root/f'gpu{2*i}/server.log').read_text(errors='replace')
        assert 'Application startup complete' in log and log.count('backend=aiter_moe/moe_c')>=82
    out.mkdir(mode=0o700)
    for bucket in ('256k','1m'):
        kit,_=load(bucket)
        ds=ROOT/'p_shapes_1218'/bucket/'w1_c1.jsonl'
        assert sha(ds)==read(ds.parent/'inputs.json')['preheat'][ds.name]
        with ThreadPoolExecutor(7) as ex:list(ex.map(prime,services))
    write(out/'complete.json',dict(t=time.time(),instances=7))
