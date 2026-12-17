"""Review measured P16 runs. Keep raw pdbench, exploratory tiers and profiles separate."""
import csv
import json
from pathlib import Path
from statistics import mean, median
import sys

from p_budget import overlap, stability
from trace_gaps import analyze
from request_breakdown import rows

FOUR = 'w4a8_mls_decode_4w_kernel<false, true>'


def caches(path, host):
    offset = []
    with host.open() as h:
        for row in csv.DictReader(h):
            offset.append((int(row['real_ns'])-int(row['mono_ns']))*1e-9)
    if not offset or max(offset)-min(offset) > .2:
        raise ValueError('review model host clock')
    artifacts = []
    for line in (path/'timestamps.txt').read_text().splitlines():
        if line.endswith('.ttir'):
            t,item = line.split()
            artifacts.append((float(t),Path(item).stem))
    spans = []
    for f in sorted((path/'p_only').glob('c*_r?.json')):
        raw = json.loads(f.read_bytes())
        t = median(offset)+min(raw['start_times'])
        stop = t + raw['duration']
        names = [name for when,name in sorted(artifacts) if t<=when<=stop]
        spans.append(dict(case=path.name,tier=f.stem,ttir_in_timer=len(names),
                          names=' '.join(names),first10_ms=mean(raw['ttfts'][:10])*1000,
                          last70_ms=mean(raw['ttfts'][10:])*1000))
    return spans


def report(path):
    path = Path(path)
    raw = json.loads((path/'result.json').read_bytes())
    if raw != json.loads((path/'p_only/result.json').read_bytes()):
        raise ValueError('client snapshot changed')
    steps = list(rows(path/'p_only'))
    overlap.write(path/'latency.csv', steps)
    spread = stability.review(path)
    out = []
    for r, s in zip(raw['tiers'],spread,strict=True):
        c = s['c']
        out.append(dict(case=path.name,profile=raw['profile'],C=c, RPS=r['qpm']/60,
            TTFT_ms=r['mean_ttft_ms'],P99_ms=r['p99_ttft_ms'],hit=r['prefix_hit'],
            input_TPM=r['single_card_input_tpm'],uncached_TPM=r['single_card_uncached_input_tpm'],
            ttft_spread=s['mean_ttft_ms_spread'],qpm_spread=s['qpm_spread'],grade=raw['submission_grade']))
    overlap.write(path/'summary_16.csv',out)
    bucket = raw['profile'].removeprefix('hy4-flash-')
    if bucket not in ('256k','1m'):
        raise ValueError('unexpected client profile')
    host = path/(bucket+'.host.csv')
    if host.exists() and (path/'timestamps.txt').exists():
        overlap.write(path/'jit_windows.csv',caches(path,host))
    if path.name.startswith('fix_p4'):
        tr=path/'profiles/p16'
        calls=list(overlap.analyze(tr.parent,tr.name,{},tag=FOUR,grid_x=256))
        overlap.write(path/'mls_calls.csv',calls)
        per=[]
        for i in range(len(calls)//41):
            group = [x for x in calls if x['step']==i]
            per.append(dict(step=i,requests=group[0]['requests'],rows=group[0]['rows'],
                            **{k:mean(r[k] for r in group) for k in
                              ('mean_ms','common_ms','before_last_api_ms','concurrent_ms','max_ms')}))
        overlap.write(path/'mls_steps.csv',per)
        print(path.name, 'calls',len(calls),'mean',mean(x['mean_ms'] for x in calls),
              'common',mean(x['common_ms'] for x in calls),flush=True)
        info = analyze(path.name,tr)
        (path/'gaps.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    for arg in sys.argv[1:]:
        report(arg)
