"""Compare single-layer dispatch variants using a rank maximum for each synchronized sample."""
import csv
import json
import math
from pathlib import Path
import statistics as st
import sys

def check(value, message):
    if not value:
        raise ValueError(message)


def compare(dirs):
    merged={}
    for folder in dirs:
        meta=json.loads((folder/'passed.json').read_text())
        name=meta.get('case')
        if name not in ('tile64','int8_4w','bf16_256'):
            continue
        check(name not in merged and meta['transport']=='ipc' and meta['ranks']==16 and
              meta['performance_measured'] and (folder/'exit.txt').read_text().strip()=='0','case')
        size=meta['capacity']
        ranks={}
        for r in range(16):
            path=folder/f'tile_{r:02d}.jsonl'
            records=[json.loads(s) for s in path.read_text().splitlines()]
            check([z['rows'] for z in records]==[64,296,1218,2074,2562], 'incomplete shape coverage')
            for z in records:
                check(z['rank']==r and z['tiles']==math.ceil(z['rows']/size),'capacity')
                check(len(z['samples_ms'])==5 and all(math.isfinite(x) and x>0 for x in z['samples_ms']),'timing')
                check(all(z[which]['probes']==3 and 0<=z[which]['worst_relative_l2']<.04
                          for which in ('first','last')), 'sampled correctness')
                ranks.setdefault(z['rows'],[]).append(z)
        merged[name]=ranks
    check(len(merged)==3,'missing cases')
    for n in sorted(merged['tile64']):
        for name in ('tile64','bf16_256','int8_4w'):
            rows=merged[name][n]
            slow=[max(z['samples_ms'][i] for z in rows) for i in range(5)]
            yield dict(tokens_per_rank=n,case=name,tiles=rows[0]['tiles'],median_ms=st.median(slow),
                       worst_probe_rel_l2=max(z[side]['worst_relative_l2'] for z in rows for side in ('first','last')),
                       **{f'slowest_rank_sample{i+1}_ms':x for i,x in enumerate(slow)})

if __name__=='__main__':
    data=list(compare([Path(d) for d in sys.argv[1:]]))
    writer=csv.DictWriter(sys.stdout,fieldnames=list(data[0]))
    writer.writeheader()
    writer.writerows(data)
