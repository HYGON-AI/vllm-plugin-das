# SPDX-License-Identifier: Apache-2.0
"""Offline GLM Top-8 placement. Physical slots are rank-major, fixed per layer."""
import hashlib
import json
from pathlib import Path


def validate(rows):
    if len(rows) != 75:
        raise ValueError("expected exactly 75 physical MoE layers")
    per_rank = len(rows[0]) // 8
    if per_rank not in (32,33):
        raise ValueError("expected 32 or 33 experts per rank")
    for row in rows:
        if (len(row) != 8 * per_rank or any(type(i) is not int for i in row)
                or set(row) != set(range(256))):
            raise ValueError("incomplete GLM54 expert layout")
        if any(len(set(row[i:i+per_rank])) != per_rank for i in range(0,len(row),per_rank)):
            raise ValueError("two copies of a logical expert on one rank")
        if max(row.count(e) for e in range(256)) > 2:
            raise ValueError("selector supports at most one replica per expert")
    return per_rank


def assign(counts, replicate=True):
    """Longest-first balancing with explicit per-rank and replica constraints."""
    if len(counts)!=256 or any(type(n) is not int or n<0 for n in counts) or not sum(counts):
        raise ValueError("invalid logical expert counts")
    hot = set(sorted(range(256),key=lambda e:(-counts[e],e))[:8]) if replicate else set()
    cap = 33 if replicate else 32
    tasks = [(counts[e]/(2 if e in hot else 1), e) for e in [*range(256), *sorted(hot)]]
    ranks = [[] for _ in range(8)]
    load = [0.]*8
    for cost, expert in sorted(tasks,key=lambda pair:(-pair[0],pair[1])):
        legal = [r for r in range(8) if len(ranks[r]) < cap and expert not in ranks[r]]
        r = min(legal,key=lambda r:(load[r],len(ranks[r]),r))
        load[r] += cost
        ranks[r].append(expert)
    return [e for group in ranks for e in group],load


def digest(data):
    return hashlib.sha256(json.dumps(data,separators=(",",":"),sort_keys=True).encode()).hexdigest()


def plan(counts,replicate=True):
    if len(counts)!=78 or any(any(row) for row in counts[:3]):
        raise ValueError("expected three dense layers and 75 MoEs")
    rows,loads=zip(*(assign(c,replicate) for c in counts[3:]))
    return dict(schema="glm54-static-top8-v1",physical_to_logical=rows,
                slots_per_rank=validate(rows),map_hash=digest(rows),
                counts_hash=digest(counts),estimated_loads=loads)


def load(path):
    data=json.loads(Path(path).read_text())
    rows=data['physical_to_logical']
    if (data['schema']!='glm54-static-top8-v1' or digest(rows)!=data['map_hash']
            or data['slots_per_rank']!=validate(rows)):
        raise ValueError("invalid placement manifest")
    return rows


def tables(row,device):
    import torch
    first=[row.index(i) for i in range(256)]
    last=[len(row)-1-row[::-1].index(i) for i in range(256)]
    return torch.tensor([first,last],device=device,dtype=torch.long)


def physical(ids, positions, layer, table):
    # Deterministic per-token assignment. The two entries are identical for
    # experts without a replica. A logical route always gets exactly one slot.
    x = ((positions[:,None].long()+1)*1103515245 + ids*2654435761 + layer*12345)
    x = ((x ^ (x >> 16))*2246822519) & 0xffffffff
    return table[(x >> 31) & 1, ids]


if __name__ == '__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('counts')
    p.add_argument('output')
    p.add_argument('--no-replicas',action='store_true')
    a=p.parse_args()
    with open(a.output,'x') as f:
        json.dump(plan(json.loads(Path(a.counts).read_text()),not a.no_replicas),f)
