"""Decompose vLLM server counters; these include kit warmups, unlike the client JSON."""
import argparse
import collections
import csv
import json
import re
import sys
from pathlib import Path


def extract(path):
    data = collections.Counter()
    for line in path.read_text().splitlines():
        if line.startswith('vllm:') and '{' in line:
            metric = line.split('{',1)[0][5:]
            if metric.endswith(('_count','_sum','_total')):
                data[metric] += float(line.split('}',1)[-1].split()[0])
    return data


def rows(root):
    metrics = root/'server_metrics'
    if not metrics.is_dir() and root.name=='extra_p':
        metrics=root
    for name in sorted(metrics.glob('c*_r*_after.txt'),key=lambda f:list(map(int,re.findall(r'\d+',f.name)))):
        tier = name.stem[:-6]
        client = json.loads((root/(tier+'.json')).read_text())
        data = extract(name)
        data.subtract(extract(metrics/(tier+'_before.txt')))
        if any(v<0 for k,v in data.items() if k.endswith('_count')):
            raise ValueError('server counters reset')
        def ms(key):
            key+='_seconds'
            if not data[key+'_count']:
                raise ValueError(f'Missing {key} counter for {name}')
            return data[key+'_sum']*1000/data[key+'_count']
        first=ms('time_to_first_token')
        queue=ms('request_queue_time')
        prefill=ms('request_prefill_time')
        samples=[int(data[k+'_seconds_count']) for k in ('time_to_first_token','request_queue_time','request_prefill_time')]
        hit=data['prefix_cache_hits_total']/data['prefix_cache_queries_total']
        yield dict(tier=tier, completed=client['completed'], failed=client['failed'],
                   rps=round(client['request_throughput'],4), client_ttft_ms=round(client['mean_ttft_ms'],2),
                   n_server=samples[0], server_ttft_ms=round(first,2),queue_ms=round(queue,3),
                   prefill_ms=round(prefill,2), residual_ms=round(first-queue-prefill,2) if len(set(samples))==1 else '',
                   prefix_hit=round(hit,6), preemptions=int(data['num_preemptions_total']))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    out=list(rows(parser.parse_args().run))
    if not out:
        sys.exit('No complete measurements')
    wr=csv.DictWriter(sys.stdout,fieldnames=list(out[0]),lineterminator='\n')
    wr.writeheader()
    wr.writerows(out)
