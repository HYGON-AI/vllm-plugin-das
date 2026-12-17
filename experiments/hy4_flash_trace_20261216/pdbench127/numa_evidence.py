"""Cross-check HIP BDF to host NUMA mapping and sampled worker affinity."""
from collections import Counter
import csv
import json
from pathlib import Path
import re

WORKER=re.compile(r'VLLM::Worker_(?:PCP|DP)(\d+)_EP(\d+)')
LOCAL=re.compile(r'HY4_N1 rank=(\d+) device=(\d+) pci=([0-9a-f:.]+) node=([01]) cpus=(\d+)\b')


def launched(path,selector):
    records={}
    with path.open(errors='replace') as h:
        for line in h:
            m=LOCAL.search(line)
            if not m:
                continue
            rank,device,node,size=map(int,(m[1],m[2],m[4],m[5]))
            local,cpus=selector(m[3])
            if rank in records or local!=node or size!=len(cpus):
                raise ValueError('duplicate or inconsistent N1 binding')
            records[rank]=dict(device=device,pci=m[3],node=local,cpus=sorted(cpus))
    if (set(records)!=set(range(16)) or {v['device'] for v in records.values()}!=set(range(16))
            or len({v['pci'] for v in records.values()})!=16
            or Counter(v['node'] for v in records.values())!={0:8,1:8}):
        raise ValueError('need 16 unique PCP workers and verified device locality')
    return records


def cpu_nodes():
    from numa.p_local import cpus
    out={}
    for node in range(2):
        cpu=cpus(Path(f'/sys/devices/system/node/node{node}/cpulist').read_text())
        if set(out)&cpu:
            raise ValueError('overlapping NUMA domains')
        out.update({i:node for i in cpu})
    return out


def residence(path,nodes,expected=None):
    aff=json.loads(path.with_suffix('.affinity.json').read_text())
    prev={}
    seen={}
    stats={}
    with path.open() as src:
        for row in csv.DictReader(src):
            m=WORKER.fullmatch(row['name'])
            if not m:
                continue
            rank=int(m[1])
            cpu=int(row['cpu'])
            pid=row['pid']
            if (m[1]!=m[2] or seen.setdefault(rank,pid)!=pid or aff[pid]['title']!=row['name']
                    or cpu not in aff[pid]['cpus']):
                raise ValueError('inconsistent sampled CPU or worker identity')
            node=nodes[cpu]
            if expected is not None:
                if expected[rank]['node']!=node or set(expected[rank]['cpus'])!=set(aff[pid]['cpus']):
                    raise ValueError('binding drift')
            r=stats.setdefault(rank,Counter())
            r['samples']+=1
            r['domain'+str(node)]+=1
            r['changes']+=int(rank in prev and prev[rank]!=node)
            prev[rank]=node
    if set(stats)!=set(range(16)) or len(set(seen.values()))!=16:
        raise ValueError('incomplete affinity evidence')
    return {r:dict(c,allowed_cpu_count=len(aff[seen[r]]['cpus'])) for r,c in sorted(stats.items())}
