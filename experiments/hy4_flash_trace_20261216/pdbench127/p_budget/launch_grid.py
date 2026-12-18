"""Extract exact launch grids; grid axes are not a substitute for kernel arguments."""
from pathlib import Path
import collections,csv,gzip,json,re,sys,statistics

def collect(folder):
    counts=collections.defaultdict(list)
    seen=set()
    patterns=set()
    for f in sorted(folder.glob('*rank*.pt.trace.json.gz')):
        rank=int(re.search(r'_rank(\d+)\.',f.name)[1])
        if rank in seen: raise ValueError('repeated rank')
        seen.add(rank)
        with gzip.open(f) as stream: ev=json.load(stream)['traceEvents']
        seen_kernel=collections.Counter()
        for e in ev:
            if e.get('cat')!='kernel': continue
            name=e['name']
            if 'flash_fwd_fixed_splitkv_mla' in name:
                kernel='FlashMLA H'+re.search(r'ModelType\)0, (\d+),',name)[1]
            elif 'paged_mqa_logits_prefill_fp8_kernel' in name: kernel='DeepGEMM MQA'
            elif 'paged_mqa_mls_single' in name: kernel='AITER MQA'
            elif 'w4a8_mls_decode_4w_kernel' in name: kernel='MegaMoE 4w'
            else:continue
            args=e['args']
            counts[kernel,tuple(args['grid']),tuple(args['block'])].append((rank,e['dur']))
            seen_kernel[kernel]+=1
        active=tuple(x['name'] for x in sorted((e for e in ev if e.get('cat')=='user_annotation'
            and re.fullmatch(r'execute_context_[1-9]\d*\([1-9]\d*\)_generation_0\(0\)',e['name'])), key=lambda x:x['ts']))
        patterns.add(active)
        if not 5<=len(active)<=8 or any(seen_kernel[k]!=n*len(active) for k,n in [
                ('FlashMLA H64',30),('FlashMLA H32',12),('MegaMoE 4w',41)]):
            raise ValueError((f,seen_kernel))
        del ev
    if len(patterns)!=1 or seen!=set(range(16)):raise ValueError('incomplete rank coverage')
    for (kernel,grid,block),values in sorted(counts.items()):
        yield dict(kernel=kernel,grid='×'.join(map(str,grid)),block='×'.join(map(str,block)),
                   ranks=len(set(r for r,_ in values)),calls=len(values),
                   mean_us=statistics.mean(v for _,v in values),max_us=max(v for _,v in values))

if __name__=='__main__':
    for folder in map(Path,sys.argv[1:]):
        rows=list(collect(folder/'profiles/p16'))
        with (folder/'gpu_grids.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
        print(folder.name,len(rows),flush=True)
