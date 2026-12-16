"""Summarize only completed 16-device diagnostic captures and keep per-rank numbers."""
import argparse
import collections
import csv
import json
import pathlib
import statistics

from inspect_trace import run
from trace_gaps import analyze


def summary(source):
    source=source.resolve()
    raw=json.loads((source/'trace_check'/'trace_report.json').read_text())
    files=[pathlib.Path(r['path']) for r in raw['ranks']]
    folder=files[0].parent
    if not (source in folder.parents and len(set(files))==raw['n']==16
            and set(folder.glob('*.pt.trace.json.gz'))==set(files)):
        raise ValueError('Trace files inconsistent or incomplete')
    case=source.parent.name+'_'+source.name
    rows={f.name:run(f) for f in files}
    fields=sorted({k for r in rows.values() for k in r})
    avg={k:round(statistics.mean(r.get(k,0) for r in rows.values()),4) for k in fields}
    gaps=analyze(case,folder)
    if abs(avg['gaps1ms']-gaps['long_ms'])>0.1:
        raise RuntimeError('Profile aggregation mismatch')
    top=collections.Counter()
    for r in raw['ranks']:
        for name,us in r['top_us']:
            top[name]+=us
    dest=source/'trace_check'
    with (dest/'operators.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['name',*fields],lineterminator='\n')
        w.writeheader()
        for k,r in [*rows.items(),('mean',avg)]:
            w.writerow({'name':k,**{field:round(r.get(field,0),4) for field in fields}})
    result=dict(case=case,gaps=gaps,mean_per_device_ms_or_calls=avg,
                ranked_top25_ms_lower_bounds={k:round(v/16000,3) for k,v in top.most_common(20)})
    (dest/'breakdown.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Operator time (ms per device), streams can overlap',
          sorted([(v,k) for k,v in avg.items() if not k.endswith('_calls')],reverse=True)[:14])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=pathlib.Path)
    summary(parser.parse_args().run)
