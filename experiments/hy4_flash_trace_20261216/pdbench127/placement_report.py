"""Offline evaluation of a single role's held-out EP16 calibration."""
import hashlib
import json
from pathlib import Path


def require(ok, name):
    if not ok:
        raise ValueError(name)


def audit(directory, role, bucket):
    folder = Path(directory)
    def read(name):
        return json.loads((folder/name).read_bytes())

    ev = read('evidence.json')
    raw = (folder/'placement.json').read_bytes()
    plan = json.loads(raw)
    summary = read('placement.summary.json')
    digest = hashlib.sha256(raw).hexdigest()
    require(ev['calibration_only'] and ev['bucket'] == bucket, 'calibration scope')
    require(plan['role'] == ev['role'] == summary['role'] == role, 'role')
    require(plan['num_redundant_experts'] == 0 and plan['ep_size'] == 16
            and plan['num_logical_experts'] == 512 and plan['model_type'] == 'hy_v4_flash'
            and plan['layer_indices'] == list(range(1,42)), 'Flash topology')
    require(digest == summary['plan_sha256'] == ev['plan']['sha256'], 'map digest')
    require(len(summary['sources']) == 16, 'rank count')
    counts = [[0]*512 for _ in range(41)]
    for rank in range(16):
        path = folder/f'rank_{rank:02d}.json'
        src = summary['sources'][rank]
        require(src['sha256'] == hashlib.sha256(path.read_bytes()).hexdigest(), 'source digest')
        worker = read(path.name)
        require(worker['rank'] == rank and worker['role'] == role, 'source rank')
        require(len(worker['counts']) == 41, 'layer count')
        for merged, layer in zip(counts,worker['counts']):
            require(len(layer) == 512, 'logical count')
            for expert,n in enumerate(layer):
                require(type(n) is int and n >= 0, 'route count')
                merged[expert] += n
    slots = plan['physical_to_logical_map']
    require(len(slots) == len(summary['layers']) == 41, 'map length')
    before = after = changed = 0
    totals = [sum(x) for x in counts]
    require(len(set(totals)) == 1 and totals[0] > 0 and totals[0] % 16 == 0, 'unbalanced counters')
    for index, (row, hist, info) in enumerate(zip(slots, counts, summary['layers']), 1):
        require(sorted(row) == list(range(512)) and info['layer'] == index, 'expert permutation')
        old = [sum(hist[k:k+32]) for k in range(0,512,32)]
        new = [sum(hist[e] for e in row[k:k+32]) for k in range(0,512,32)]
        require(old == info['identity_rank_load'] and new == info['proposed_rank_load_estimate'],
                'rank loads')
        require(max(new) <= max(old), 'projected peak')
        changed += any(i//32 != e//32 for i,e in enumerate(row))
        before += max(old)
        after += max(new)
    require(changed == ev['plan']['changed_layers'] and sum(totals) == ev['plan']['routes'],
            'route evidence')
    return dict(role=role,bucket=bucket,sha256=digest,layers_changed=changed,
                routed_tokens_per_layer=totals[0]//16,counts=sum(totals),
                observed_peak_ratio=before*16/sum(totals),projected_peak_ratio=after*16/sum(totals),
                projected_peak_delta=1-after/before)
