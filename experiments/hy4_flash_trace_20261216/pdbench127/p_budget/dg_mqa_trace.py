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
            kernels=[e for e in json.load(stream)['traceEvents'] if e.get('cat')=='kernel']
        def stats(symbol):
            times=[e['dur'] for e in kernels if symbol in e['name']]
            return dict(count=len(times),total_us=sum(times))
        records[rank]={'deepgemm':stats('paged_mqa_logits_prefill_fp8_kernel'),
                       'aiter':stats('paged_mqa_mls_single')}
    verified=set(records)==set(range(16)) and all(
        v['deepgemm']['total_us']>0 and not v['aiter']['count'] for v in records.values())
    return dict(verified=verified,ranks=records)


if __name__=='__main__':
    result=review(Path(sys.argv[1]))
    print(json.dumps(result,indent=2))
    sys.exit(0 if result['verified'] else 1)
