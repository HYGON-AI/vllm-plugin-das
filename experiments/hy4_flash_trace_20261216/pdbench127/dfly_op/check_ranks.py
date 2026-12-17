"""Aggregate per observed projection. Some ranks have fewer active draft steps."""
import csv
from pathlib import Path
import re
from statistics import mean
import sys
from measure_chain import chain


def scan(folder):
    samples={}
    for f in folder.glob('*.pt.trace.json.gz'):
        rank=int(re.search(r'_dp([0-9]+)_pp0_tp0_dcp0_ep\1_rank0\.',f.name)[1])
        if rank in samples:
            raise ValueError(f'{folder}: duplicate rank {rank}')
        j=chain(f)
        counts=j['counts']
        norm=counts.get('pair_norm_cat',0)+counts.get('pair_fused',0)
        if norm!=counts.get('draft',0):
            raise ValueError(f'{folder}: inconsistent paired operations on DP {rank}: {counts}')
        ms=j['cumulative_ms']
        n=counts.get('target',0)
        avg=lambda t,k:round(1000*t/k,5) if k else None
        samples[rank]=dict(profile=folder.name,dp=rank,targets=n,draft=norm,
            regular_sampling=counts.get('regular_sampling',0),
            full_target_and_five=bool(n and j['repeated_target_and_five']),
            fused=counts.get('pair_fused',0),pair_launches=counts.get('pair_launches',0),
            correction_us=avg(ms.get('pair_norm_cat',0)+ms.get('pair_fused',0),norm),
            draft_projection_us=avg(ms.get('draft',0),norm),
            argmax_us=avg(ms.get('argmax',0),norm),target_projection_us=avg(ms.get('target',0),n))
    if set(samples)!=set(range(16)):
        raise ValueError(f'{folder}: incomplete coverage')
    for rank in range(16):
        yield samples[rank]


if __name__=='__main__':
    data=[]
    for path in sys.argv[1:]:
        rows=list(scan(Path(path)))
        data.extend(rows)
        print(rows[0]['profile'],sum(x['targets'] for x in rows),'targets',
              sum(x['draft'] for x in rows),'drafts',
              sum(x['pair_launches'] for x in rows),'launches',
              {k:round(mean(x[k] for x in rows if x[k] is not None),4) for k in rows[0] if k.endswith('_us') and any(x[k] is not None for x in rows)},
              file=sys.stderr)
    w=csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator='\n')
    w.writeheader()
    w.writerows(data)
