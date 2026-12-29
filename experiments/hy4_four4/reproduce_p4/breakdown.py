"""Account for both HIP streams, true device intervals and operator family costs per full prefill step."""
from pathlib import Path
from collections import defaultdict,Counter
from statistics import median
import sys,json,gzip,re,hashlib

def merge_len(times):
    used=cursor=0.
    for a,b in sorted(times):
        used+=max(0,b-max(a,cursor))
        cursor=max(cursor,b)
    return used
def group(n):
    if 'Memcpy' in n:return n.split(' (')[0]
    if 'hy4_mls_resident_heads' in n:return 'DSA32' if ', 32>' in n else 'SWA64'
    if 'w4a8_mls_fused_kernel' in n:return 'MegaMoE'
    if 'w4a8_mls' in n:return 'moe_meta'
    if 'Cijk_' in n:
        if '_I8BS_' in n:return 'INT8'
        if 'Ailk_Bljk_BBH' in n:return 'BBH-Q'
        if 'Alik_Bljk_BBH' in n:return 'BBH-V+other'
        return 'other GEMM'
    for match,name in [('gather_and_upconvert','gather'),('mqa_logits','MQA'),('topk','topk'),('top511','topk'),
                       ('topK','topk'),('remap','remap'),('fwht','fwht'),('nccl','RCCL'),
                       ('gate_quant','gate_quant'),('int8_quant','quant'),('pre_stage1','iHC'),('ihc','iHC'),
                       ('pre_norm_stage2','iHC')]:
        if match in n:return name
    return 'other'
def windows(p):
    rank=int(re.search(r'rank(\d+)',p.name)[1])
    with gzip.open(p) as f:events=json.load(f)['traceEvents']
    gpu=[e for e in events if e.get('cat') in ('kernel','gpu_memcpy','gpu_memset') and e.get('dur',0)>0]
    frames=[e for e in events if e.get('cat')=='gpu_user_annotation' and
      re.match(r'execute_context_(?:[2-9]|[1-9]\d+)\(40832\)_generation_0\(0\)',e['name'])]
    frames.sort(key=lambda e:e['ts'])
    moe=Counter(e['tid'] for e in gpu if 'w4a8_mls' in e['name'])
    main=moe.most_common(1)[0][0]
    last=None
    for i,e in enumerate(f for f in frames if f['tid']==main):
        a,b=e['ts'],e['ts']+e['dur']
        ms=Counter();num=Counter();all_work=[];main_work=[];copies=Counter()
        for u in gpu:
            x,y=max(a,u['ts']),min(b,u['ts']+u['dur'])
            if y<=x:continue
            all_work.append((x,y))
            if u['tid']==main:main_work.append((x,y))
            key=('' if u['tid']==main else 'aux-')+group(u['name'])
            ms[key]+=(y-x)/1000;num[key]+=1
            if 'DtoD' in key:copies[str(u.get('args',{}).get('bytes','?'))]+=1
        busy=merge_len(all_work)
        ms.update({'wall':(b-a)/1000,'main-busy':merge_len(main_work)/1000,'idle':(b-a-busy)/1000})
        if last is not None:ms['inter-step']=(a-last)/1000
        last=b
        yield dict(rank=rank,frame=i,label=e['name'],ms=ms,num=num,copies=copies)
def summarize(files):
    records=[row for f in files for row in windows(f)]
    assert set(r['rank'] for r in records)=={0,1,2,3}
    assert all(r['num']['MegaMoE']==41 for r in records)
    summary={}
    for rank in range(4):
        rows=[r for r in records if r['rank']==rank]
        keys=sorted(set(k for r in rows for k in r['ms']))
        summary[rank]={k:round(median(r['ms'].get(k,0) for r in rows if k!='inter-step' or k in r['ms']),3) for k in keys}
    return {'rank_medians_ms':summary,'steps':records,'sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}}
if __name__=='__main__':
    import concurrent.futures
    def process(name):
        files=sorted(Path(name).glob('*.pt.trace.json.gz'))
        assert len(files)==4,name
        d=summarize(files)
        Path(name,'breakdown.json').write_text(json.dumps(d,indent=2)+'\n')
        print(name,len(d['steps']),[r['wall'] for r in d['rank_medians_ms'].values()],
          {k:v for k,v in d['rank_medians_ms'][0].items() if v>4},flush=True)
    with concurrent.futures.ProcessPoolExecutor(4) as pool:
        list(pool.map(process,sys.argv[1:]))
