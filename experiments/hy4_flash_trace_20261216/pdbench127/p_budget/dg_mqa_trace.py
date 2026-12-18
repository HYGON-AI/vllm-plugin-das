"""Require a real DeepGEMM FP8 prefix launch on each worker's diagnostic profile."""
import gzip
import json
from pathlib import Path
import re
import sys


def review(folder):
    records={}
    for f in sorted(folder.glob('*_rank*.pt.trace.json.gz')):
        rank=int(re.search(r'_rank(\d+)\.',f.name)[1])
        if rank in records:
            raise ValueError('duplicate rank')
        with gzip.open(f) as stream:
            events=json.load(stream)['traceEvents']
        kernels=[e for e in events if e.get('cat')=='kernel']
        # Restrict DtoH diagnostics to copies submitted by the indexed attention
        # leaf. An observed copy is not necessarily a segments() synchronization.
        leaves=[x for x in events if x.get('cat')=='cpu_op' and x.get('name') in
                ('vllm::hcu_hyv4_flash_indexer_and_attn','vllm::hcu_hyv4_flash_indexer_and_attn_return')]
        runtimes={x['args']['correlation']:x for x in events
                  if x.get('cat')=='cuda_runtime' and 'correlation' in x.get('args',{})}
        copies=[]
        for e in events:
            if e.get('cat')!='gpu_memcpy' or e.get('args',{}).get('kind')!='DtoH':
                continue
            src=runtimes.get(e['args'].get('correlation'))
            if src and any(x['tid']==src['tid'] and x['ts']<=src['ts']<x['ts']+x['dur'] for x in leaves):
                copies.append(e['args'].get('bytes'))
        def stats(symbol):
            times=[e['dur'] for e in kernels if symbol in e['name']]
            return dict(count=len(times),total_us=sum(times))
        records[rank]={'deepgemm':stats('paged_mqa_logits_prefill_fp8_kernel'),
                       'aiter':stats('paged_mqa_mls_single'),
                       'query_metadata':stats('_query_metadata'),
                       'indexed_attention_dtoh_bytes':copies}
    verified=set(records)==set(range(16)) and all(
        v['deepgemm']['total_us']>0 and not v['aiter']['count'] for v in records.values())
    return dict(verified=verified,ranks=records)


if __name__=='__main__':
    result=review(Path(sys.argv[1]))
    print(json.dumps(result,indent=2))
    sys.exit(0 if result['verified'] else 1)
