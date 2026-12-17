"""Optional serving preheat for new standalone P experiments. Never edits kit data/results."""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
from extend_p import ROOT, check, load, config, write, sha, read, plan, dataset

HERE=ROOT/'p_shapes_1218'
STAGES=((1,12),(4,24),(8,32))


def sample(source):
    with source.open('rb') as f:
        for raw in f:
            prompt=json.loads(raw)['prompt']
            yield hashlib.sha256(prompt.encode()).digest(),raw


def prepare(bucket,kit,gen):
    dest=HERE/bucket
    official=ROOT/'prep'/bucket/'datasets'
    seen=set()
    refs=[official/(kit.P_FILE if r==1 else kit.P_FILE_REP).format(c=c,rep=r)
          for c in range(1,9) for r in (1,2)]
    refs.append(official/kit.P_FILE_REP.format(c=8,rep=3))
    refs.extend(dataset(bucket,c,r) for c,r,_,_ in plan(bucket))
    input_hashes={}
    for f in refs:
        input_hashes[str(f.relative_to(ROOT))]=sha(f)
        seen.update(h for h,_ in sample(f))
    n_initial=len(seen)
    pool=[]
    # Three holes in the 5900 ID cycle, disjoint from the kit, traces and extension.
    tmp=HERE/('source_'+bucket)
    tmp.mkdir(parents=True,mode=0o700,exist_ok=True)
    for offset in (700,1400,1700):
        f=tmp/f'{offset}.jsonl'
        n=sum(n for c,n in STAGES)
        cmd=[sys.executable,'-s',str(gen),'--tokenizer',str(ROOT/'ref_tokenizer'),
             '--scenario',kit.PROTO['scenario'],'--prefix-hit-ratio',str(kit.PROTO['prefix_hit_ratio']),
             '--num-prompts',str(n),'--offset-base',str(offset),'--out',str(f)]
        log=f.with_suffix('.log')
        if not log.is_file():
            with log.open('xb') as out:
                subprocess.run(cmd,stdout=out,stderr=subprocess.STDOUT,cwd=gen.parent,check=True)
        info=json.JSONDecoder().raw_decode(log.read_text().split('=== generation complete ===')[1].lstrip())[0]
        check(info['n']==n and info['prefix_tokens']==kit.PROTO['prefix_tokens']
              and info['suffix_min']==info['suffix_max']==kit.PROTO['suffix_tokens'],'wrong shape')
        for h,row in sample(f):
            check(h not in seen,'preheat overlaps another input')
            pool.append(row)
            seen.add(h)
    needed=3*sum(n for c,n in STAGES)
    print(bucket,'excluded distinct prompts',n_initial,'separate pool',len(pool),'need',needed,flush=True)
    check(len(pool)>=needed,'not enough fresh suffixes')
    dest.mkdir(parents=True,mode=0o700)
    hashes={}
    i=0
    for r in (1,2,3):
        for c,n in STAGES:
            path=dest/f'w{r}_c{c}.jsonl'
            with path.open('xb') as out:
                out.writelines(pool[i:i+n])
            i+=n
            hashes[path.name]=sha(path)
    write(dest/'inputs.json',dict(excluded=n_initial,refs=input_hashes,preheat=hashes,
                                  profile='hy4-flash-'+bucket,count=i))


def run(bucket,kit,tag):
    path=ROOT/tag/'p'
    check(path.resolve()==path and tag.startswith('fix_p4') and tag.endswith('_'+bucket)
          and path.parent.parent==ROOT and read(path/'status.json')['phase']=='preheat',
          'wrong experiment')
    meta=read(HERE/bucket/'inputs.json')
    check(meta['profile']=='hy4-flash-'+bucket,'profile mismatch')
    for source,pin in meta['refs'].items():
        check(sha(ROOT/source)==pin,'reference changed')
    dest=path/'preheat'
    dest.mkdir(mode=0o700)
    write(dest/'inputs.json',meta)
    args=config(bucket)
    rows=[]
    def compile_count():
        return len(list((path/'cc/triton').rglob('*.ttir')))
    def one(c,n,r):
        check(not (ROOT/'STOP').exists() and not (path/'NEXT').exists(),'handover')
        name=f'w{r}_c{c}'
        src=HERE/bucket/(name+'.jsonl')
        check(sha(src)==meta['preheat'][src.name],'preheat dataset changed')
        def get(label):
            return kit.scrape_snapshot(args.base_url+'/metrics',kit.HIT+kit.PRE,
                                       str(dest/f'{name}_{label}.txt'))[0]
        before=get('before')
        start=compile_count()
        t0=time.time()
        res=kit.bench(args,str(src),c,1,n,0,str(dest),name,'ttft,e2el')
        t1=time.time()
        after=get('after')
        end=compile_count()
        hit=kit.ratio(kit.delta(before,after,kit.HIT[0]),kit.delta(before,after,kit.HIT[1]))
        row=dict(name=name,c=c,n=n,round=r,t0=t0,t1=t1,hit=hit,ttir_delta=end-start,
                 completed=res['completed'],failed=res['failed'],ttft_ms=res['mean_ttft_ms'],
                 preemptions=kit.delta(before,after,kit.PRE[0]))
        rows.append(row)
        write(dest/'pending.json',rows)
        print(row,flush=True)
        check(res['completed']==n and res['failed']==0 and res['total_output_tokens']==n
              and abs(res['total_input_tokens']/n/kit.PROTO['input_mean']-1)<=kit.PROTO['input_tol'],
              'preheat completion mismatch')
        return row
    checks=[]
    for c,n in STAGES:
        latest=one(c,n,1)
        for r in (2,3):
            previous=latest
            latest=one(c,n,r)
            spread=kit.spread([latest['ttft_ms'],previous['ttft_ms']])
            warm=(spread<0.08 and latest['ttir_delta']==0 and latest['preemptions']==0 and
                  latest['hit'] is not None and kit.PROTO['p_hit_min']<=latest['hit']<=kit.PROTO['p_hit_max'])
            if warm:
                break
        checks.append(dict(c=c,rounds=r,spread=spread,warm=warm))
    write(dest/'review.json',dict(checks=checks,rows=rows,all_warm=all(x['warm'] for x in checks)))
    print(checks,flush=True)


if __name__=='__main__':
    mode,bucket,*extra=sys.argv[1:]
    check(mode in ('prepare','run') and bucket in ('256k','1m'),'unknown mode')
    kit,gen=load(bucket)
    if mode=='prepare':
        prepare(bucket,kit,gen)
    else:
        run(bucket,kit,*extra)
