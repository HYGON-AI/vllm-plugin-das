"""Review one-card results. Never modifies inference defaults."""
import json
from pathlib import Path
import sys


def read_lines(path):
    return [json.loads(l) for l in path.read_text().splitlines() if l.startswith('{')]


def assess(folder):
    pair=read_lines(folder/'gpu.jsonl')
    if [r['batch'] for r in pair]!=[1,2,5,11]:
        raise ValueError('incomplete RMS study')
    if any(r['replay']!='ok' or r['device']!='cuda' or r['cpu_rne'] for r in pair):
        raise ValueError('check replay or devices')
    heads=read_lines(folder/'head.jsonl')
    if [r['rows'] for r in heads]!=[1,2,5,6,11]:
        raise ValueError('incomplete head study')
    ranked=[]
    for r in heads:
        diff=r['diff']
        timing=r['greedy_us']
        assert all(v['rows']==24*r['rows'] for v in diff.values())
        assert set(diff)==set(timing)==set(r['projection_us'])
        def pick(keys):
            fastest=min(keys,key=timing.get)
            return dict(name=fastest,us=timing[fastest],speedup=timing['current']/timing[fastest],
                        max_abs=diff[fastest]['max_abs'],argmax_errors=diff[fastest]['different_argmax'])
        ranked.append(dict(batch=r['rows'],reference_us=timing['current'],
                           matching_logits=pick([k for k,v in diff.items() if v['different_logits']==0]),
                           quickest=pick(timing)))
    return dict(
        rms_exact=not any(r['differing'] for r in pair),
        rms_max_abs=max(r['max_abs'] for r in pair),
        rms_elements=sum(r['count'] for r in pair),
        rms_speedups={r['batch']:r['native_us']/r['trial_us'] for r in pair},
        projections=ranked)


if __name__=='__main__':
    print(json.dumps(assess(Path(sys.argv[1])),indent=2,allow_nan=False))
