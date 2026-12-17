"""Account only for device kernels actually seen directly before each MegaMoE."""
import csv
import gzip
import json
import re
import statistics as st
import sys
from pathlib import Path

from overlap import TAG, SAMPLES, require


def sample(trace, expected):
    with gzip.open(trace) as f:
        events = json.load(f)['traceEvents']
    seq = []
    rows = []
    # Match by host submission on the executing thread. Anomalous device
    # timestamps (even within one stream) are counted separately below.
    launches = {e['args']['correlation']: e for e in events
                if e.get('cat') == 'cuda_runtime' and 'correlation' in e.get('args',{})}
    kernels = [e for e in events if e.get('cat') == 'kernel']
    thread = {launches[e['args']['correlation']]['tid'] for e in kernels if TAG in e['name']}
    require(len(thread) == 1, 'ambiguous worker')
    own = [e for e in kernels if launches.get(e['args'].get('correlation'),{}).get('tid') in thread]
    for e in sorted(own, key=lambda e:launches[e['args']['correlation']]['ts']):
        if TAG in e['name']:
            names = [k['name'] for k in seq[-14:]]
            location = [i for i,n in enumerate(names) if '::sbtopk::gatherTopK<' in n]
            require(len(location)==1, (trace, names))
            top = location[0]
            require(top == (3 if expected else 7), (trace,names))
            require('fused__to_copy_div_gather_sigmoid_sum' in names[top+1], 'missing renormalization')
            require('direct_copy_' in names[top+2], 'unexpected cast')
            gap = top+3
            before = gap + (4 if expected else 0)
            require('w4a8_hang_fix_prepare_kernel' in names[before], 'missing staging')
            if expected:
                block = names[gap:before]
                for label,item in zip(('launch_clamp_scalar','_scatter_gather_elementwise_kernel',
                                       'compare_scalar_kernel','where_kernel_impl'),block):
                    require(label in item,(trace,item))
            group = seq[-14:]
            require(all(k["args"]["stream"]==group[top]["args"]["stream"] for k in group[top:before]), "unexpected routing stream")
            require(all(k["args"]["stream"]==e["args"]["stream"] for k in group[before:]), "unexpected staging stream")
            require('_stage_native_w4a8_kernel' in names[before+1], 'wrong staging order')
            last = group[-1]
            skew = max(0., last['ts'] + last['dur'] - e['ts'])
            rows.append((group[top]['dur'],sum(k['dur'] for k in group[gap:before]),e['dur'],
                         skew,group[top]['args']['grid'][0]))
        seq.append(e)
    require(len(rows)==205, 'incomplete sample')
    return rows


def report(src,review):
    info = {}
    with (review/'steps.csv').open() as f:
        for record in csv.DictReader(f):
            info[record['run'],int(record['step'])]=record
    out=[]
    for name in SAMPLES:
        measurements = {}
        for f in sorted((src/name).glob('*_rank*.pt.trace.json.gz')):
            rank=int(re.search(r'_rank(\d+)\.',f.name)[1])
            require(rank not in measurements,'duplicate')
            measurements[rank]=sample(f,name.startswith('trial_pmap'))
        require(set(measurements)==set(range(16)), 'missing ranks')
        for step in range(5):
            record = info[name,step]
            entry = dict(run=name,step=step,rows=record['rows'])
            for j,key in enumerate(('topk','map','mega')):
                times = [sum(t[j] for t in meas[step*41:(step+1)*41])/1000
                         for meas in measurements.values()]
                entry[key+'_mean_ms']=round(st.mean(times),6)
                entry[key+'_max_ms']=round(max(times),6)
            subset = [t for m in measurements.values() for t in m[step*41:(step+1)*41]]
            require({int(record['rows'])} == {t[4] for t in subset}, 'unexpected TopK geometry')
            require(abs(entry['mega_mean_ms']/41 - float(record['mean_ms'])) < .00001, 'step drift')
            entry['overlap_gt_1us'] = sum(t[3]>1 for t in subset)
            entry['max_overlap_us'] = round(max(t[3] for t in subset),3)
            out.append(entry)
        print(name,st.mean(r['topk_mean_ms'] for r in out[-5:]),st.mean(r['map_mean_ms'] for r in out[-5:]),flush=True)
    with (review/'routing.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=out[0])
        writer.writeheader()
        writer.writerows(out)


if __name__=='__main__':
    report(*map(Path,sys.argv[1:]))
