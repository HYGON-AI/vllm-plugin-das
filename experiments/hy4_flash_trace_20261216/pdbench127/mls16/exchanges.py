"""Summarize Engram collective shapes and arrival times using CPU and HIP correlation."""
import csv
from pathlib import Path
import sys
from statistics import mean
import arrival


def report(source,dest):
    all_rows=[]
    for name in ('Int','BFloat16'):
        data=list(arrival.analyze(source,name))
        if all_rows and any(b['slots']!=a['slots'] or b['seq']!=a['seq']+1 for a,b in zip(all_rows,data,strict=True)):
            raise ValueError("wrong Engram pair")
        all_rows.extend(data)
        print(name,[r['slots'] for r in data], {k:round(mean(r[k] for r in data),4)
            for k in ('call_range_ms','mean_device_ms','before_last_cpu_ms','common_ms')},flush=True)
    with dest.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


if __name__=='__main__':
    for arg in sys.argv[1:]:
        root=Path(arg)
        report(root/'profiles/p16',root/'arrival.csv')
