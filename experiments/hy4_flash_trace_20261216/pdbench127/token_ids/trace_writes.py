"""Locate the host interval for the second Core033 staged write on single-P Flash."""
import csv
import gzip
import json
from pathlib import Path
import re
import sys


def require(ok, message):
    if not ok:
        raise ValueError(message)


def analyze(path, bucket):
    with gzip.open(path) as f:
        data = json.load(f)
    rank = int(re.search(r'_rank(\d+)\.', path.name)[1])
    trace = data['traceEvents']
    steps = sorted((r for r in trace if r.get('cat') == 'user_annotation' and
                    r['name'].startswith('execute_context_')), key=lambda r:r['ts'])
    kernels = [r for r in trace if r.get('cat') == 'kernel' and r['name'] == '_apply_write_kernel']
    correlations = {k['args']['correlation'] for k in kernels}
    calls = {e['args']['correlation']:e for e in trace if e.get('cat') == 'cuda_runtime'
             and e.get('args', {}).get('correlation') in correlations}
    ops = sorted((r for r in trace if r.get('cat') == 'cpu_op' and r.get('dur', 0) > 0),
                 key=lambda r:r['ts'])
    hashes = [r for r in ops if r['name'] == 'vllm::hcu_hyv4_flash_engram_hashes']
    require(len(steps)==5,'check original step window')
    steps=[s for s in steps if s['name']!='execute_context_0(0)_generation_0(0)']
    require(4<=len(steps)==len(hashes) and len(kernels)==len(calls)==5*len(steps), "unexpected P window")
    results = []
    for i, (step, anchor) in enumerate(zip(steps, hashes)):
        start, end, tid = step["ts"], anchor["ts"], step["tid"]
        require(tid == anchor['tid'] and start < end < start+step['dur'], "hash outside step")
        work = sorted([(calls[k['args']['correlation']], k) for k in kernels
                       if start <= calls[k['args']['correlation']]['ts'] < end], key=lambda x:x[0]['ts'])
        require(len(work)==5 and all(c['tid']==tid and c['name']=='hipModuleLaunchKernel'
                                      for c,k in work), "unexpected writer count or stream")
        # RequestState.apply_staged_writes issues total_len, all_token_ids, num_computed_tokens.
        # Three-axis RoPE follows, then the block table update. Verify the actual grids.
        grids = [k['args']['grid'] for c,k in work]
        n = grids[0][0]
        blocks = {"1m":300, "256k":102}[bucket]
        require(n > 0 and grids[:4] == [[n,1,1],[n,blocks,1],[n,1,1],[3*n,blocks,1]],
                f"unknown buffer order {grids}")
        (first,_), (ids,k), (computed,_) = work[:3]
        between = [o for o in ops if o['tid']==tid and first['ts']<o['ts']<ids['ts']]
        slices = [o for o in between if o['name']=='aten::slice']
        # First three are index, starts and cumulative lengths. The fourth
        # follows copying the host payload. No GPU time is implied by this span.
        require(len(slices)==4 and all(o['name'] in ('aten::slice','aten::as_strided') for o in between),
                "unexpected host ops in UVA write")
        gap = slices[3]['ts']-slices[2]['ts']-slices[2]['dur']
        require(0 <= gap < ids['ts']-first['ts'], "invalid copy interval")
        results.append(dict(bucket=bucket, step=i, rank=rank, context=step['name'], new_rows=n,
                            token_chunks=blocks, pre_hash_us=end-start,
                            total_to_ids_us=ids['ts']-first['ts'], ids_host_window_us=gap,
                            ids_to_computed_us=computed['ts']-ids['ts'], ids_gpu_us=k['dur']))
    return data['baseTimeNanoseconds'], results


def all_ranks(path, bucket):
    rows = []
    clocks = set()
    for trace in sorted(Path(path).glob('*.pt.trace.json.gz')):
        clock, results = analyze(trace, bucket)
        rows.extend(results)
        clocks.add(clock)
    require(len(clocks) == 1 and len(rows) in (64,80), "expected aligned P steps")
    for i in range(len(rows)//16):
        step = [r for r in rows if r['step']==i]
        require({r["rank"] for r in step}==set(range(16)) and
                len({(r['context'],r['new_rows']) for r in step})==1, "unmatched rank data")
    return rows


if __name__ == "__main__":
    data = all_ranks(sys.argv[1], '1m') + all_ranks(sys.argv[2], '256k')
    writer = csv.DictWriter(sys.stdout,fieldnames=list(data[0]),lineterminator="\n")
    writer.writeheader()
    for row in data:
        writer.writerow({k:round(v,3) if isinstance(v,float) else v for k,v in row.items()})
