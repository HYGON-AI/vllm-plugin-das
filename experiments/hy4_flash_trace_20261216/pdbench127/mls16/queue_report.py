"""Build an address-free, fail-closed summary of the saved ef0832 incident."""
import argparse
import csv
import json
from pathlib import Path
import re

from audit import PARAMS, audit, require

SYMBOL = '_ZN9deep_gemm4mega8w4a8_mls21w4a8_mls_fused_kernelILi0ELi0ELi0ELi1ELb0ELb1EEEvNS1_14MlsFusedParamsE'
ERROR = ('HSA_STATUS_ERROR_MEMORY_APERTURE_VIOLATION: The agent attempted to access memory '
         'beyond the largest legal address. code: 0x29')


def one(pattern, text):
    matches = re.findall(pattern, text)
    require(len(matches) == 1, 'unexpected diagnostic format')
    return matches[0]


def extract(text, rank):
    groups = {}
    for block in text.split('VMFault HSA QUEUE ANALYSIS')[1:]:
        if 'w4a8_mls_fused_kernel' not in block:
            continue
        require(one(r'kernel name: (\S+)', block) == SYMBOL, 'unknown specialization')
        require(int(one(r'device id: (\d+)', block)) == rank, 'unexpected device')
        q, stream = one(r'hsa queue id (\d+), stream id (\d+)', block)
        idx = one(r'PACKET WITH INDEX (\d+)', block)
        require(idx == one(r'read index: (\d+)', block), 'packet not at queue read index')
        wg = one(r'workgroup: x:(\d+), y:1, z:1', block)
        grid = one(r'grid: x:(\d+), y:1, z:1', block)
        seg = one(r'group_segment_size: (\d+)', block)
        n, payload = one(PARAMS, block)
        # Compare locally. Never export or hash raw kernel parameters.
        key = q, idx, wg, grid, seg, n, bytes.fromhex(payload)
        groups.setdefault(key, []).append(int(stream))
    require(len(groups) == 1, 'not a single packet signature on rank')
    (q, idx, wg, grid, seg, n, _), streams = next(iter(groups.items()))
    return dict(rank=rank, queue_id=int(q), read_packet_index=int(idx),
                stream_labels='|'.join(map(str, sorted(streams))), records=len(streams),
                matched_signatures=len(groups), grid_x=int(grid), workgroup_x=int(wg),
                group_segment_bytes=int(seg), parameter_bytes=int(n))


def summarize(folder, shapes, previous, dest):
    verified = audit(folder, shapes)
    log = (folder/'server.log').read_bytes().decode(errors='replace')
    first = log.index(ERROR)
    require('Application startup complete.' not in log, 'unexpected ready status')
    before = log[:first]
    ranks = {int(t['pid']):int(t['rank']) for t in json.loads((folder/'ranks.json').read_bytes())}
    first_rank = ranks[int(re.search(r'1stVMFaultAnalysis_(\d+)_', log[first:])[1])]
    rows = sorted((extract(p.read_text(), ranks[int(p.name.split('_')[1])])
                   for p in (folder/'dumps').glob('*.txt') if p.stat().st_size),
                  key=lambda r:r['rank'])
    require(sum(r['records'] for r in rows) == verified['checked_parameter_records']
            and len(rows) == len({r['rank'] for r in rows}), 'incomplete queue audit')
    state = json.loads((folder/'state.json').read_bytes())
    check = []
    for name in ('len01','opt01','opt02','opt03tail'):
        base = previous/name/'p/services/p16'
        old = (base/'server.log').read_text(errors='replace')
        config = json.loads((base/'state.json').read_bytes())
        check.append(dict(label=name, version_warnings=old.count('rocmgr.c:444, WARNING]: Version mismatch'),
                          legacy_ipc='SymmBuffer ipc:' in old, ready='Application startup complete.' in old,
                          same_host_setting=state['environment']['VLLM_HOST_IP']==config['environment']['VLLM_HOST_IP'],
                          aperture_error=ERROR in old))
    result = dict(error=ERROR, first_dump_rank=first_rank, first_error_line=before.count('\n')+1,
                  compilation_logs_before_error=before.count('Compiling a graph for compile range (1, 40960) takes'),
                  symbol=SYMBOL, records=verified['checked_parameter_records'],
                  unique_rank_signatures=len(rows), empty_dumps=verified['empty_dumps'],
                  warnings=before.count('rocmgr.c:444, WARNING]: Version mismatch'),
                  historical_controls=check, faulting_instruction=None, root_cause=None)
    dest.mkdir(exist_ok=True, parents=True)
    with (dest/'queues.csv').open('w', newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (dest/'incident.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('folder','shapes','previous','dest'):
        p.add_argument(name,type=Path)
    summarize(**vars(p.parse_args()))
