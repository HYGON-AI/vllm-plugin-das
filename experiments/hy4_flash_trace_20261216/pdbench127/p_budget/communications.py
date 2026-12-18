"""Check the HIP launch and nested annotations for each P dispatch, then align 16 devices."""
import argparse, collections, csv, gzip, hashlib, json, re, statistics
from pathlib import Path

TYPES = {'Int':4,'Long':8,'BFloat16':2,'Byte':1}
OPS = {'all_to_allv':'nccl:all_to_all','_allgather_base':'nccl:_all_gather_base'}
SITES={'Int':'Engram ID','BFloat16':'Engram rows',128:'Index keys',3:'Index positions',512:'KV latent',64:'K RoPE',3072:'Hidden',656:'Packed KV'}

def read(f, *, index_step=False):
    rank=int(re.search(r'_rank(\d+)\.',f.name)[1])
    with gzip.open(f) as stream: root=json.load(stream)
    t=root['traceEvents']
    kernels=sorted([e for e in t if e.get('cat')=='kernel' and 'ncclDevKernel' in e['name']],key=lambda e:e['ts'])
    ranges=sorted([e for e in t if e.get('cat')=='gpu_user_annotation' and e['name'].startswith('nccl:')],key=lambda e:e['ts'])
    corr={e['args']['correlation']:e for e in t if e.get('cat')=='cuda_runtime' and 'correlation' in e['args']}
    steps=sorted([e for e in t if e.get('cat')=='user_annotation' and e['name'].startswith('execute_context_') and not e['name'].startswith('execute_context_0')],key=lambda e:e['ts'])
    count = 100 if index_step else 111
    if not 5<=len(steps)<=8 or len(kernels)!=len(ranges) or len(kernels)!=count*len(steps):
        raise ValueError(f'{f.name}: expected 5 to 8 live steps with {count} collectives each')
    wrappers=('vllm::hcu_hyv4_flash_indexer_and_attn','vllm::unified_mla_kv_cache_update','vllm::hcu_hyv4_flash_engram_ep16','vllm::all_gather','c10d::alltoall_base_','c10d::_allgather_base_')
    ops=[e for e in t if e.get('cat')=='cpu_op' and e['name'] in wrappers]
    events=[]
    for i,(k,label) in enumerate(zip(kernels,ranges)):
        step,j=divmod(i,count)
        ctx=steps[step]['name']
        args=k['args']
        kind=args['Collective name']
        group=args['Process Group Name']
        api=corr[args['correlation']]
        # PCPManager.restore_for_sampling issues the final hidden AllGather
        # after execute_context returns, before the next model invocation.
        limit=steps[step]['ts']+steps[step]['dur']
        if j==count-1:
            limit=steps[step+1]['ts'] if step+1<len(steps) else float('inf')
        if not steps[step]['ts'] <= api['ts'] < limit:
            raise ValueError(f'collective outside P step {step} at index {j}')
        assert api['name'] in ('hipExtLaunchKernel','hipLaunchKernel')
        assert args['Group size']==16 and label['name']==OPS[kind] and k['tid']==label['tid']
        end=k['ts']+k['dur']
        assert abs(k['ts']-label['ts'])<.02 and abs(end-label['ts']-label['dur'])<.02
        n=kernels[(step+1)*count-1]['args']['In msg nelems']//3072
        size=args['In msg nelems']
        dtype=args['dtype']
        if j<2:
            assert kind=='all_to_allv' and size==args['Out msg nelems']
            site=SITES[dtype]
            required={wrappers[2],wrappers[4]}
        else:
            assert kind=='_allgather_base' and size%n==0 and args['Out msg nelems']==16*size
            site=SITES[size//n]
            required={wrappers[3],wrappers[5]}
            if site!='Hidden':required.add(wrappers[0])
            if site in ('KV latent','K RoPE'):required.add(wrappers[1])
        if (site=='Hidden')!=(j==count-1):
            raise ValueError('expected a single final hidden AllGather')
        owners=sorted([o['name'] for o in ops if o['tid']==api['tid'] and o['ts']<=api['ts']<o['ts']+o['dur']])
        assert required.issubset(owners),(rank,j,required,owners)
        events.append(dict(step=step,idx=j,rows=n,context=ctx,site=site,group=group,seq=args['Seq'],collective=kind,
                dtype=dtype,input_bytes=size*TYPES[dtype],label=label['name'],gpu_kernel=k['name'],cpu_ops=' > '.join(owners),
                rank=rank,api=api['ts'],start=k['ts'],end=end,rank_ms=k['dur']/1000,label_ms=label['dur']/1000,
                hip_corr=args['correlation'],hip_api=api['name'],step_cpu=steps[step]['ts']))
    if index_step:
        validate_index_step(events)
    return rank,root['baseTimeNanoseconds'],events


def validate_index_step(events):
    expected = {('Engram ID', 'Int'): 1, ('Engram rows', 'BFloat16'): 1,
                ('Index keys', 'BFloat16'): 12, ('Index positions', 'Long'): 1,
                ('KV latent', 'BFloat16'): 42, ('K RoPE', 'BFloat16'): 42,
                ('Hidden', 'BFloat16'): 1}
    steps = sorted({x['step'] for x in events})
    if not 5 <= len(steps) <= 8 or steps != list(range(len(steps))):
        raise ValueError('expected 5 to 8 consecutive active P steps')
    for step in steps:
        row = [x for x in events if x['step'] == step]
        names = [x['site'] for x in row]
        if (collections.Counter((x['site'], x['dtype']) for x in row) != expected
                or names[:2] != ['Engram ID', 'Engram rows'] or names[-1] != 'Hidden'
                or names.index('Index positions') != names.index('Index keys') + 1):
            raise ValueError(f'Unexpected P16 communication pattern in step {step}')

def run(src,out, *, index_step=False):
    clocks=set()
    rs={}
    for f in sorted(src.glob('*.pt.trace.json.gz')):
        r,base,events=read(f,index_step=index_step)
        assert r not in rs
        clocks.add(base);rs[r]=events
    assert len(clocks)==1 and set(rs)==set(range(16))
    if len({len(rows) for rows in rs.values()})!=1:
        raise ValueError('P rank step counts differ')
    steps = len({x['step'] for x in rs[0]})
    out.mkdir(exist_ok=True,parents=True)
    def dump(name,rows):
        with (out/name).open('w') as h:
            w=csv.DictWriter(h,fieldnames=list(rows[0]),lineterminator='\n')
            w.writeheader();w.writerows(rows)
    items=[]
    for records in zip(*(rs[r] for r in range(16))):
        d=records[0]
        fields='step idx rows context site group seq collective dtype input_bytes'.split()
        assert all(all(x[k]==d[k] for k in fields) for x in records)
        late=max(records,key=lambda x:x['api'])
        last=max(records,key=lambda x:x['start'])
        def before(x,t):
            return max(0,min(t,x['end'])-x['start'])/1000
        items.append(dict(**{k:d[k] for k in fields},rank0_ms=d['rank_ms'],rank0_label_ms=d['label_ms'],
                    rank0_pre_api_ms=before(d,late['api']),rank0_pre_gpu_ms=before(d,last['start']),
                    mean_ms=statistics.mean(x['rank_ms'] for x in records),
                    pre_api_ms=statistics.mean(before(x,late['api']) for x in records),
                    pre_gpu_ms=statistics.mean(before(x,last['start']) for x in records),
                    common_ms=max(0,min(x['end'] for x in records)-last['start'])/1000,
                    api_spread_ms=(late['api']-min(x['api'] for x in records))/1000,
                    gpu_spread_ms=(last['start']-min(x['start'] for x in records))/1000,
                    last_host=late['rank'],last_gpu=last['rank'],rank0_hip_corr=d['hip_corr'],cpu_set=d['cpu_ops']))
    dump('aligned.csv',items)
    dump('per_rank.csv',[e for r in range(16) for e in rs[r]])
    dump('files.csv',[dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in sorted(src.glob('*.pt.trace.json.gz'))])
    for j in range(steps):
        these=[x for x in items if x['step']==j]
        print(out.name,j,these[0]['context'],*[round(sum(x[k] for x in these),2) for k in ('rank0_ms','mean_ms','pre_api_ms','pre_gpu_ms','common_ms')],flush=True)
    return steps

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('src',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--index-step',action='store_true')
    args=p.parse_args();run(args.src,args.out,index_step=args.index_step)
