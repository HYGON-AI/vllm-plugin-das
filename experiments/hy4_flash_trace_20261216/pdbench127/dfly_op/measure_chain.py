"""Account for projection and correction launches on a single rank. Units are ms."""
import argparse
from collections import Counter
import gzip
import json
from pathlib import Path


def chain(file):
    with gzip.open(file) as f:
        events = json.load(f)['traceEvents']
    ops = sorted((x for x in events if x.get('cat') == 'kernel' and x.get('dur',0)>0),
                 key=lambda x:x['ts'])
    projection = [i for i,x in enumerate(ops)
                  if x['name'].startswith('Cijk_Alik_Bljk_BSS_BH_MT128x128x32_')]
    if not projection:
        raise ValueError('Projection symbol absent, check the GEMM backend')
    counts, times = Counter(), Counter()
    observed = []
    for i in projection:
        stream = ops[i]['args']['stream']
        nxt = [op for op in ops[i+1:i+100] if op['args']['stream']==stream]
        if not nxt:
            continue
        if '_gather_draft_sampled_kernel' in nxt[0]['name']:
            role = 'target'
        elif 'ArgMax' in nxt[0]['name']:
            role = 'draft'
        else:
            raise ValueError('Ambiguous projection consumer: '+nxt[0]['name'][:100])
        counts[role] += 1
        times[role] += ops[i]['dur']
        observed.append(role)
        if role != 'draft':
            continue
        times['argmax'] += nxt[0]['dur']
        pre = [op for op in reversed(ops[max(i-100,0):i]) if op['args']['stream']==stream]
        idx = next((j for j,t in enumerate(pre) if 'CatArrayBatchedCopy' in t['name']), None)
        if idx is None:
            continue
        j = next((j for j,t in enumerate(pre[idx+1:],idx+1)
                  if 'indexSelect' in t['name'] or 'index_select' in t['name']),None)
        if j is None:
            continue
        slices = pre[idx:j]
        if sum('rsqrt' in t['name'] for t in slices) != 2:
            continue
        counts['pair_norm_cat'] += 1
        counts['pair_launches'] += len(slices)
        times['pair_norm_cat'] += sum(t['dur'] for t in slices)
    return dict(trace=file.name, counts=dict(counts),
                cumulative_ms={k:round(v/1000,4) for k,v in times.items()},
                repeated_target_and_five=(observed==(['target']+['draft']*5)*counts['target']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace',type=Path)
    print(json.dumps(chain(parser.parse_args().trace),indent=2))
