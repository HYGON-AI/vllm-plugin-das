"""Match the same step and two ranks used to measure Engram collective arrival skew."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, quantiles


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def check(writes, arrivals):
    samples = {"trial_pmapencode_1m_p": "1m", "segment_pn1encode_256k_p": "256k"}
    rows = defaultdict(dict)
    for item in writes:
        group = (item['bucket'], int(item['step']))
        rank = int(item["rank"])
        if rank in rows[group]:
            raise ValueError(f"duplicate rank {group} {rank}")
        rows[group][rank] = item
    out = []
    for s in arrivals:
        key = samples[s['sample']], int(s['step'])
        ranks = rows.pop(key)
        if set(ranks) != set(range(16)):
            raise ValueError(f"missing ranks at {key}")
        first, last = (ranks[int(s[r])] for r in ('first', 'last'))
        for name, t in (('first',first),('last',last)):
            if abs(float(t['pre_hash_us'])/1000-float(s[name+'_prehash_ms'])) > .001:
                raise ValueError(f"mismatched time anchors at {key}")
        def window(row):
            return float(row['ids_host_window_us'])/1000
        delta = window(last) - window(first)
        before = float(s['before_hash_delta_ms'])
        out.append(dict(bucket=key[0], step=key[1], first=s['first'], last=s['last'],
                        new_rows=first['new_rows'], prehash_delta_ms=before,
                        ids_first_ms=window(first), ids_last_ms=window(last),
                        ids_delta_ms=delta, residual_before_hash_ms=before-delta,
                        call_range_ms=float(s['call_range_ms'])))
    if rows or len(out) != 10:
        raise ValueError("expected 2 x 5 steps")
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('writes', 'arrivals', 'out'):
        p.add_argument(name, type=Path)
    a=p.parse_args()
    writes=read(a.writes)
    joined=check(writes, read(a.arrivals))
    with a.out.open("w", newline="") as f:
        w=csv.DictWriter(f, fieldnames=list(joined[0]), lineterminator="\n")
        w.writeheader()
        for row in joined:
            w.writerow({k:round(v,6) if isinstance(v,float) else v for k,v in row.items()})
    for name in ('256k','1m'):
        data=[row for row in writes if row['bucket']==name]
        contrasts=[row for row in joined if row['bucket']==name]
        print(name, len(data),'rank-steps')
        for field in ('ids_host_window_us','ids_gpu_us','pre_hash_us'):
            values=[float(row[field]) / 1000 for row in data]
            print(field, 'median / p95 (ms)',round(median(values),4),
                  round(quantiles(values,n=100,method='inclusive')[94],4))
        for field in ('ids_delta_ms','prehash_delta_ms','call_range_ms'):
            values=[row[field] for row in contrasts]
            print(field, 'mean', round(mean(values),4),[round(v,3) for v in values])


if __name__ == '__main__':
    main()
