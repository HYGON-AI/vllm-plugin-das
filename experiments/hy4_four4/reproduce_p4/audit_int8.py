# SPDX-License-Identifier: Apache-2.0
"""Attribute actual INT8 launches to LightOp shapes in full PCP4 prefill steps."""
import argparse
from collections import Counter, defaultdict
import gzip
import json
from pathlib import Path
import re
import statistics


def extract(events, rank, budget):
    ops = defaultdict(list)
    kernels = []
    for e in events:
        ext = e.get('args', {}).get('External id')
        if e.get('cat') == 'cpu_op' and ext is not None:
            ops[ext].append(e)
        if e.get('cat') == 'kernel':
            kernels.append(e)
    main = Counter(e['tid'] for e in kernels).most_common(1)[0][0]
    steps = sorted((e for e in events if e.get('cat') == 'gpu_user_annotation'
                    and e['tid'] == main and re.fullmatch(
                        rf'execute_context_\d+\({budget}\)_generation_0\(0\)', e['name'])),
                   key=lambda e: e['ts'])
    for i, step in enumerate(steps):
        start = step['ts']
        end = start + step['dur']
        records = defaultdict(list)
        missing = 0
        for k in kernels:
            if 'I8BS' not in k['name'] or not start <= k['ts'] < end:
                continue
            owners = ops.get(k.get('args', {}).get('External id'), [])
            owner = owners[0] if len(owners) == 1 else {}
            dims = owner.get('args', {}).get('Input Dims', [])
            if (owner.get('name') not in ('lmslim::hipblaslt_gemm_channelwise',
                                          'lmslim::blaslt_w8a8_bf16_gemm')
                    or len(dims) < 2 or len(dims[0]) != 2 or len(dims[1]) != 2
                    or dims[0][1] != dims[1][1]):
                missing += 1
                continue
            n, d = dims[1]
            m = dims[0][0]
            key = (k['tid'] == main, owner['name'], n, m, d, k['name'])
            records[key].append(k['dur']/1000)
        yield dict(rank=rank, step=i, label=step['name'], unmatched=missing,
                   launches=[dict(main=a, op=b, rows=n, out=m, k=d, kernel=s,
                                  count=len(v), ms=sum(v))
                             for (a, b, n, m, d, s), v in records.items()])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('traces', nargs=4, type=Path)
    p.add_argument('--budget', type=int, default=40800)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    frames = []
    for path in args.traces:
        rank = int(re.search(r'rank(\d+)\.', path.name)[1])
        with gzip.open(path) as f:
            frames.extend(extract(json.load(f)['traceEvents'], rank, args.budget))
    args.output.write_text(json.dumps(frames, indent=2))
    labels = [Counter(f['label'] for f in frames if f['rank'] == i) for i in range(4)]
    if not labels[0] or any(x != labels[0] for x in labels):
        raise ValueError(f'Unmatched full steps {labels}')
    if any(f['unmatched'] or not f['launches'] for f in frames):
        raise ValueError('Incomplete LightOp attribution. Inspect output before comparing.')
    groups = defaultdict(list)
    for f in frames:
        for row in f['launches']:
            key = (row['main'], row['out'], row['k'])
            groups[key].append(row)
    print('rank steps', len(frames), labels[0])
    for key, rows in sorted(groups.items()):
        print('main' if key[0] else 'aux', *key[1:], 'ms/rank-step',
              round(sum(r['ms'] for r in rows)/len(frames), 3))
        if key == (True, 16384, 1024):
            for n in sorted(set(r['rows'] for r in rows)):
                same = [r for r in rows if r['rows'] == n]
                print(' ', n, sum(r['count'] for r in same),
                      round(statistics.median(r['ms']/r['count'] for r in same), 4),
                      sorted(set(r['kernel'].split('MFWGS768_')[-1] for r in same)))


if __name__ == '__main__':
    main()
