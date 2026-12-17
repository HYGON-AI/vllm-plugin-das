"""Exploratory P tiers > 8. No changes to pdbench, golden sets or submitted results."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

ROOT=Path('/model_copy/chenhw5_hy4_night_20261216')
DATA=ROOT/'p_extra_20261217'
# Source generator cycles every 5900 token IDs. Offsets avoid the standard
# P r1/r2 files, the diagnostic c8_r3, and each other on the same live service.
OFFSETS={'1m':{10:(4010000,4110000),12:(4012000,4112000),14:(4014000,2300),16:(4300,5300)},
         '256k':{12:(2600,4600),16:(3600,5320),18:(5120,5600),20:(1000,4900),
                 24:(3240,4240),32:(2900,3900),40:(0,2000)}}
PLANS={key:tuple(rows) for key,rows in OFFSETS.items()}

PINS={'gen_prefix_dataset.py':'8c09f462f6b19cabdf1bbd606d61df6925ea0f21dd4b824584ddad43a89b52d4',
      'gen_dataset.py':'e0bd6450960637e4f850d9555533db00f5c5214b2858e9b4c91b45dd9c6c6723'}


def check(value,reason):
    if not value:
        raise ValueError(reason)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):
            h.update(block)
    return h.hexdigest()


def load(bucket):
    check(Path(os.environ['N'])==ROOT and os.environ['HY4_BENCH_CPU_ONLY']=='1','client environment')
    path=Path(os.environ['KIT'])
    check(sha(path)=='e0d4c7108a9abc2e845373bc30f6d61757b09f08f6d44059ffa292990a14a672','unknown client')
    spec=importlib.util.spec_from_file_location('pdbench',path)
    kit=importlib.util.module_from_spec(spec)
    sys.modules['pdbench']=kit
    spec.loader.exec_module(kit)
    kit.select_profile('hy4-flash-'+bucket)
    for file,pin in PINS.items():
        check(sha(path.parent/'dataset'/file)==pin,'generator version')
    return kit,path.parent/'dataset'/'gen_prefix_dataset.py'


def plan(bucket):
    for c in PLANS[bucket]:
        for rep in (1,2):
            n=max(80,10*c)
            yield c,rep,n,OFFSETS[bucket][c][rep-1]


def write(path,obj):
    tmp=path.with_suffix('.writing')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=1)+'\n')
    tmp.replace(path)


def read(path):
    return json.loads(path.read_bytes())


def dataset(bucket,c,rep):
    stem=f'c{c}_r{rep}'
    if (bucket,c,rep)==('1m',14,2):
        stem+='_unique'
    return DATA/bucket/(stem+'.jsonl')


def prepare(bucket):
    kit,gen=load(bucket)
    directory=DATA/bucket
    directory.mkdir(mode=0o700,parents=True,exist_ok=True)
    check(directory.resolve()==directory,'unexpected data location')
    seen=set()
    # No prompt already used in the two primary sweeps or earlier diagnostics.
    for f in sorted((ROOT/'prep'/bucket/'datasets').glob('*.jsonl')):
        if bucket=='256k' and ('replay' in f.name or ('_r3.' in f.name and '_c8_' not in f.name)):
            continue
        with f.open('rb') as stream:
            for line in stream:
                seen.add(hashlib.sha256(json.loads(line)['prompt'].encode()).digest())
    for c,rep,n,offset in plan(bucket):
        check(not (ROOT/'STOP').exists(),'stop')
        out=dataset(bucket,c,rep)
        log=out.with_suffix('.log')
        size=n+20
        descriptor=out.with_suffix('.meta.json')
        if not descriptor.exists():
            tmp=out.with_suffix('.partial')
            cmd=[sys.executable,'-s',str(gen),'--tokenizer',str(ROOT/'ref_tokenizer'),
                 '--scenario',kit.PROTO['scenario'],'--prefix-hit-ratio',str(kit.PROTO['prefix_hit_ratio']),
                 '--num-prompts',str(size),'--offset-base',str(offset),'--out',str(tmp)]
            with log.open('w') as stream:
                subprocess.run(cmd,stdout=stream,stderr=subprocess.STDOUT,cwd=gen.parent,check=True)
            info=json.JSONDecoder().raw_decode(log.read_text().split('=== generation complete ===')[1].lstrip())[0]
            check(info['n']==size and info['prefix_tokens']==kit.PROTO['prefix_tokens']
                  and info['suffix_min']==info['suffix_max']==kit.PROTO['suffix_tokens'],'wrong lengths')
            tmp.replace(out)
            write(descriptor,dict(sha256=sha(out),offset=offset,bucket=bucket,stats=info))
        meta=read(descriptor)
        check(meta['sha256']==sha(out) and meta['offset']==offset and meta['bucket']==bucket,'changed data')
        with out.open('rb') as stream:
            total=0
            for line in stream:
                digest=hashlib.sha256(json.loads(line)['prompt'].encode()).digest()
                check(digest not in seen,'repeated prompt')
                seen.add(digest)
                total+=1
            check(total==size,'incomplete generation')
        print('verified',bucket,c,rep,total,flush=True)
    write(directory/'verified.json',{'bucket':bucket,'tiers':list(PLANS[bucket]),'unique':True})


def config(bucket):
    return SimpleNamespace(base_url='http://127.0.0.1:29420',model_path=str(ROOT/'ref_tokenizer'),
                           served_model_name='hy4-flash-int4-w4a8',keep_texts=False)


def validate(kit,bucket):
    check(read(DATA/bucket/'verified.json')==dict(bucket=bucket,tiers=list(PLANS[bucket]),unique=True),
          'missing duplicate check')
    for c,r,n,offset in plan(bucket):
        name=f'c{c}_r{r}'
        path=dataset(bucket,c,r)
        meta=read(path.with_suffix('.meta.json'))
        check(meta['bucket']==bucket and meta['offset']==offset and meta['sha256']==sha(path)
              and meta['stats']['n']>=n and meta['stats']['prefix_tokens']==kit.PROTO['prefix_tokens'],
              'unexpected data')


def execute(bucket,tag):
    kit,_=load(bucket)
    validate(kit,bucket)
    allowed={'fix_pmlsencode_256k':'256k', 'trial_pmapencode_1m':'1m','segment_pn1encode_256k':'256k',
             'segment_pwideencode_256k_r2':'256k','segment_pcompactencode_1m':'1m'}
    allowed.update(fix_p4map_256k='256k',fix_p4map_1m='1m',fix_p4off_1m='1m')
    check(allowed.get(tag)==bucket,'invalid scenario')
    path=ROOT/tag/'p'
    args=config(bucket)
    work=path.parent/('kit_'+bucket)
    original=work/'out/p_only/result.json'
    ref=read(original)
    check(ref['profile']=='hy4-flash-'+bucket and ref['role']=='p' and ref['base_url']==args.base_url
          and [x['concurrency'] for x in ref['tiers']]==list(range(1,9))
          and ref['baseline_metrics']['card_count']==16 and ref['repeat']==2, 'missing original scan')
    check(read(path/'prompt_activation.json')['verified'] and read(path/'trace_check/trace_report.json')['n']==16,
          'need completed trace and tokenizer validation')
    check(not (ROOT/'STOP').exists() and not (path/'NEXT').exists(),'handoff in progress')
    dest=path/'extra_p'
    dest.mkdir(mode=0o700)
    names=kit.HIT+kit.PRE
    metrics=args.base_url+'/metrics'
    rows=[]
    by_tier=[]
    failures=0
    original_digest=sha(original)
    for c,rep,n,offset in plan(bucket):
        if rep==1:
            group=[]
        check(not (ROOT/'STOP').exists() and not (path/'NEXT').exists(),'stop')
        name=f'c{c}_r{rep}'
        source=dataset(bucket,c,rep)
        note=read(source.with_suffix('.meta.json'))
        before,_=kit.scrape_snapshot(metrics,names,str(dest/(name+'_before.txt')))
        res=kit.bench(args,str(source),c,1,n,kit.PROTO['p_warmups'],str(dest),name,'ttft,e2el')
        after,_=kit.scrape_snapshot(metrics,names,str(dest/(name+'_after.txt')))
        check(res['completed']==n and res['failed']==0 and res['total_output_tokens']==n,'unexpected completion')
        check(abs(res['total_input_tokens']/n/kit.PROTO['input_mean']-1)<=kit.PROTO['input_tol'],'wrong profile')
        hit=kit.ratio(kit.delta(before,after,kit.HIT[0]),kit.delta(before,after,kit.HIT[1]))
        check(hit is not None and 0<=hit<=1,'invalid cache counters')
        warm=re.search(r'num_warmups=(\d+)',(dest/(name+'.log')).read_text(errors='ignore'))
        check(warm and int(warm[1])==kit.PROTO['p_warmups'],'missing warmup')
        res['num_prompts']=n
        row=kit.tier_row('p',c,res,hit,None,rep,int(warm[1]),tp=16)
        row.update(preemptions=kit.delta(before,after,kit.PRE[0]),dataset_sha256=note['sha256'])
        rows.append(row)
        group.append(row)
        print(name,n,round(row['qpm']/60,4),round(row['mean_ttft_ms'],1),round(hit,6),
              round(row['single_card_input_tpm']),round(row['single_card_uncached_input_tpm']),flush=True)
        if rep==2:
            agg=kit.aggregate('p',group)
            spread=max(kit.spread([x[k] for x in group]) for k in ['mean_ttft_ms','qpm'])
            agg.update(spread=spread,mean_below_7s=agg['mean_ttft_ms']<7000,
                       both_below_7s=all(x['mean_ttft_ms']<7000 for x in group),
                       hit_in_profile=all(kit.PROTO['p_hit_min']<=x['prefix_hit']<=kit.PROTO['p_hit_max'] for x in group))
            failures=0 if agg['mean_below_7s'] else failures+1
            by_tier.append(agg)
        write(dest/'extended.json',dict(original_sha256=original_digest,client_sha256=sha(Path(os.environ['KIT'])),
              bucket=bucket,role='p',case=tag,source='exploratory_extension',submission_grade=False,
              physical_cards=16,tiers=by_tier,measurements=rows))
        if failures>=2:
            break
    check(original_digest==sha(original),'original measurement changed')


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('action',choices=('prepare','check','run'))
    cli.add_argument('bucket',choices=PLANS)
    cli.add_argument('tag',nargs='?')
    opts=cli.parse_args()
    if opts.action=='prepare':
        prepare(opts.bucket)
    elif opts.action=='check':
        validate(load(opts.bucket)[0],opts.bucket)
    else:
        execute(opts.bucket,opts.tag)
