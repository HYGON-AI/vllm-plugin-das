# SPDX-License-Identifier: Apache-2.0
"""Match HIP allocation warnings to timed client requests on the same host/boot."""
import argparse
from collections import Counter
from datetime import datetime
import json
from pathlib import Path
import re
import time


def read_events(log, year):
    pattern = re.compile(r'W(\d{4} \d\d:\d\d:\d\d\.\d+) (\d+) HIPCachingAllocator.cpp:\d+\] '
                         r'memory allocation failed with OOM on device (\d+) while trying to allocate (\d+) bytes')
    with log.open(errors='replace') as stream:
        for line in stream:
            for m in pattern.finditer(line):
                t, pid, device, size = m.groups()
                yield datetime.strptime(str(year)+t, '%Y%m%d %H:%M:%S.%f').timestamp(), int(pid), int(device), int(size)


def report(path, events, offset):
    x = json.loads(path.read_text())
    start = min(x['start_times']) + offset
    end = start + x['duration']
    stamp = datetime.strptime(x['date'], '%Y%m%d-%H%M%S').timestamp()
    if abs(stamp-end) > 2:
        raise ValueError(f'{path}: clock disagreement, check boot and timezone')
    times = sorted(t+dt+offset for t,dt in zip(x['start_times'],x['ttfts'],strict=True))
    gaps = [(a,b) for a,b in zip([start]+times,times) if b-a > .15]
    matched = [(t,p,d,n) for t,p,d,n in events if start <= t < end]
    return dict(run=str(path), completed=x['completed'], failed=x['failed'],
                rps=x['request_throughput'], start_epoch=start, end_epoch=end,
                warnings=len(matched), device_counts=dict(Counter(d for _,_,d,_ in matched)),
                sizes_mib=dict(Counter(n/2**20 for _,_,_,n in matched)),
                first_response_ms=1000*(times[0]-start),
                response_gaps=[dict(start_ms=round(1000*(a-start),2),
                                    duration_ms=round(1000*(b-a),2),
                                    warnings=sum(a<=t<b for t,*_ in matched)) for a,b in gaps])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('log', type=Path)
    parser.add_argument('results', type=Path, nargs='+')
    parser.add_argument('--offset', type=float, help='host epoch minus monotonic at run time')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    offset = args.offset if args.offset is not None else time.time()-time.monotonic()
    year = int(json.loads(args.results[0].read_text())['date'][:4])
    events = list(read_events(args.log, year))
    rows = [report(p,events,offset) for p in args.results]
    args.output.write_text(json.dumps(dict(offset=offset, rows=rows), indent=2))
    for r in rows:
        print(r['run'],round(r['rps'],3),r['warnings'],r['sizes_mib'],r['device_counts'])
