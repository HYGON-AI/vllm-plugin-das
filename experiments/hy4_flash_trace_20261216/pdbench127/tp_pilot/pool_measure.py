"""16-card throughput checks on independent TP2 replicas. Run via the unchanged pdbench entry."""
from pathlib import Path
import sys, json, time, hashlib, shutil, subprocess, os, shlex, re
import yaml
sys.path.insert(0,'/root/chenhw5-hy4-20261216/benchidx')
from extend_p import ROOT,config,load,sha,read,write,check
sys.path.insert(0,str(Path(__file__).resolve().parent))
from local_pool import build

def setup(tag,bucket,root,kit,work):
    src=ROOT/'prep'/bucket
    cfg=yaml.safe_load((src/'run.yaml').read_text())
    man=yaml.safe_load((src/'vendor_manifest.yaml').read_text())
    check(cfg['profile']=='hy4-flash-'+bucket and cfg['repeat']>=2,'workload')
    check(read(root/'expansion/status.json')['phase']=='ready','pool not ready')
    cfg['endpoints']['p']='http://127.0.0.1:31300'
    cfg['tiers']['p']='8 4 1'  # representative isolated points, not a capacity sweep
    hardware=read(ROOT/'hardware.json')
    models=build(root)
    check(len(models)==8 and hardware['host']['gpu_count']==16,'physical card count')
    commands=[]
    work.mkdir(mode=0o700)
    (work/'datasets').symlink_to(src/'datasets',target_is_directory=True)
    (work/'logs').mkdir()
    (work/'out').mkdir()
    with (work/'logs/serve_p.log').open('xb') as combined:
        for i in range(0,16,2):
            d=root/f'gpu{i}'
            st=read(d/'start.json')
            argv=st['argv']
            text=(d/'server.log').read_bytes()
            check(b'GPU KV cache size:' in text and b'TP2 AITER W4A8 table' in text
                  and b'HY4 W4A8 MoE: backend=aiter_moe/moe_c' in text,'worker not configured')
            check('--speculative-config' not in argv and '--enable-expert-parallel' not in argv
                  and '--enable-prefix-caching' in argv and '--enforce-eager' in argv,'feature mismatch')
            combined.write(text+b'\n')
            commands.append(shlex.join(['env','HIP_VISIBLE_DEVICES='+st['env']['HIP_VISIBLE_DEVICES']]+argv))
    man.update(hardware=hardware['host'],image=dict(ref=hardware['image']),run_id=tag+'-'+bucket,
        precision=dict(weights='int4_w4a8',kv_cache='fp8_ds_mla',
            rationale='Internal comparison uses the team W4A8 checkpoint, with the public tokenizer on both sides.'),
        engine=dict(vllm_version=hardware['server'],fork='HYGON-AI/vllm-plugin-das attn_f610f2e2 + TP2 local AITER table',
            deviations=['P only. No DFly or KV connector. Results for internal evaluation only. No full-model accuracy claim.',
                '8 independent TP2 instances use 16 physical cards. serve.tp records the total denominator.',
                'CLI flags per service in gpu*/start.json. Loopback HTTP forwarding. Unchanged 0.24.0 client with CPU platform plugin.']),
        attest=dict(cold_compile_cache_cleared=False,exclusive_machine=True))
    man['endpoints']=dict(cfg['endpoints'],hit_rate_source='metrics')
    man['serve'].update(tp=16,p_cmd='\n'.join(commands),d_cmd='D not run in P-only trial',max_model_len=327680,
        gpu_mem_util=.85,prefix_caching=True,mtp_tokens=0,chunked_prefill=True,cudagraph='disabled (eager)',
        other_optimizations=['W4A8 MOE_C candidate table', 'TP2 x 8 independent workers'])
    check(not kit.validate_manifest(man),str(kit.validate_manifest(man)))
    for name,value in [('run',cfg),('vendor_manifest',man)]:
        (work/(name+'.yaml')).write_text(yaml.safe_dump(value,sort_keys=False))
    return cfg['endpoints']['p'],models

def warm(args,kit,root,models,bucket):
    src=ROOT/'p_shapes_1218'/bucket
    meta=read(src/'inputs.json')
    warm=root/('preheat_'+bucket)
    warm.mkdir(mode=0o700)
    records=[]
    def snapshot(p):
        return [kit.scrape_snapshot(url+'/metrics',kit.HIT+kit.PRE,str(warm/f'{p}_i{i}.txt'))[0] for i,url in enumerate(models)]
    def jit():return len(list(root.glob('gpu*/cc/triton/**/*.ttir')))
    for rep in (1,2,3):
        name=f'w{rep}_c8'
        ds=src/(name+'.jsonl')
        check(sha(ds)==meta['preheat'][ds.name],'wrong preheat data')
        a=snapshot(name+'_before')
        count=jit()
        d=kit.bench(args,str(ds),8,1,32,0,str(warm),name,'ttft,e2el')
        b=snapshot(name+'_after')
        by_instance=[]
        for x,y in zip(a,b):
            pre=kit.delta(x,y,kit.PRE[0])
            q=kit.delta(x,y,kit.HIT[1])
            hit=kit.ratio(kit.delta(x,y,kit.HIT[0]),q)
            by_instance.append(dict(hit=hit,queries=q,preemptions=pre))
        item=dict(name=name,ttft_ms=d['mean_ttft_ms'],failed=d['failed'],completed=d['completed'],jit_delta=jit()-count,instances=by_instance)
        print(item,flush=True)
        records.append(item)
        write(warm/'history.json',records)
        check(d['completed']==d['total_output_tokens']==32 and d['failed']==0,'request failures')
        if (rep>=2 and item['jit_delta']==0 and kit.spread([r['ttft_ms'] for r in records[-2:]])<.08
            and all(i['queries'] and i['preemptions']==0 and i['hit'] is not None
                    and kit.PROTO['p_hit_min']<=i['hit']<=kit.PROTO['p_hit_max'] for i in by_instance)):
            return
    raise RuntimeError('Not warm or unexpected cache state. Retain data for review.')

def main(tag,bucket):
    check(re.fullmatch('tp2_q8192_v[0-9]+',tag) and bucket in ('256k','1m'),'trial identity')
    root=ROOT/tag
    # Exclude follower cold starts from all preflights, preheat and measurement.
    if (root/'priming').exists():
        for _ in range(240):
            if (root/'priming/complete.json').exists():break
            time.sleep(5)
        else:raise TimeoutError('follower priming did not complete')
    work=root/('kit_'+bucket)
    kit,_=load(bucket)
    url,models=setup(tag,bucket,root,kit,work)
    args=config(bucket)
    args.base_url=url
    def cli(cmd):
        check(not (root/'STOP').exists() and not (root/'STOP_POOL').exists(),'stopping')
        with (work/(cmd+'.log')).open('xb') as f:
            subprocess.run([sys.executable,'-I',os.environ['KIT'],cmd,'--workdir',str(work),'--role','p',
                '--server-log',str(work/'logs/serve_p.log')],check=True,stdout=f,stderr=subprocess.STDOUT)
    cli('doctor')
    warm(args,kit,root,models,bucket)
    cli('run')
    data=read(work/'out/p_only/result.json')
    print(data['baseline_metrics'],data['submission_grade'],flush=True)
if __name__=='__main__':main(*sys.argv[1:])
