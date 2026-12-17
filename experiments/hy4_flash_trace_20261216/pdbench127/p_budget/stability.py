"""Explain, never change, P self-check C9 using the original raw precision."""
import csv
import json
from pathlib import Path
import statistics
import sys

FIELDS=('mean_ttft_ms', 'qpm')


def spread(values):
    if len(values)!=2 or min(values)<=0:
        raise ValueError('expected two positive measurements')
    return (max(values)-min(values))/statistics.mean(values)


def review(path):
    obj=json.loads((path/'result.json').read_bytes())
    if (obj['role']!='p' or obj['protocol_version']!='pdbench-1.0'
            or [tier['concurrency'] for tier in obj['tiers']]!=list(range(1,9))):
        raise ValueError('different client, role or tier list')
    with (path/'latency.csv').open() as f:
        capture=list(csv.DictReader(f))
    if len(capture)!=16:
        raise ValueError('missing service windows')
    rows=[]
    for tier in obj['tiers']:
        c=tier['concurrency']
        runs=tier['repeat']
        if tier['runs']!=2 or len(runs)!=2 or tier['num_prompts']!=80:
            raise ValueError('review protocol and repeats')
        out={'run':path.name, 'bucket':obj['profile'],'c':c, 'submission_grade':obj['submission_grade']}
        for i,r in enumerate(runs):
            window=capture[2*(c-1)+i]
            if (window['tier']!=f'c{c}_r{i+1}' or int(window['n_server'])!=90
                    or int(window['completed'])!=80 or int(window['failed']) or int(window['preemptions'])
                    or abs(float(window['client_ttft_ms'])-r['mean_ttft_ms'])>.0051
                    or abs(float(window['rps'])-r['qpm']/60)>.000051):
                raise ValueError(f'unmatched client/server metadata {path.name} {c} {i+1}')
            out.update({f'{k}_r{i+1}':float(window[k])
                        for k in ('client_ttft_ms','rps','prefix_hit','queue_ms','prefill_ms')})
        for key in FIELDS:
            out[key+'_spread']=spread([r[key] for r in runs])
        high=max(out[k+'_spread'] for k in FIELDS)
        out['status']='FAIL' if high>.03 else 'WARN' if high>.01 else 'PASS'
        out['uncached_fraction_ratio_r1_over_r2']=(1-out['prefix_hit_r1'])/(1-out['prefix_hit_r2'])
        rows.append(out)
    peak=max((r[k+'_spread'],r['c'],k) for r in rows for k in FIELDS)
    detail=f'largest relative spread across repeats {peak[0]:.2%} (c={peak[1]} {peak[2]})'
    check,=[v for v in obj['checks'] if v['id']=='C9']
    if not check['detail'].startswith(detail) or rows[peak[1]-1]['status']!=check['status']:
        raise ValueError('C9 disagrees with kit report')
    return rows


def main(src,dest):
    groups=[review(f.parent) for f in sorted(src.glob('*_p/result.json'))]
    if not groups:
        raise FileNotFoundError('missing pdbench runs')
    with dest.open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=groups[0][0])
        writer.writeheader()
        for group in groups:
            writer.writerows(group)
            print(group[0]['run'],'FAIL', [r['c'] for r in group if r['status']=='FAIL'],
                  'C1 uncached share ratio',round(group[0]['uncached_fraction_ratio_r1_over_r2'],4))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
