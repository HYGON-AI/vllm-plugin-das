#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Offline audit of both HY4 Flash P screening rounds. No requests or device imports."""
import argparse
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re

TARGETS = {'256k': (9_100_000, 410_000), '1m': (5_300_000, 300_000)}
KIT_SHA = 'e0d4c7108a9abc2e845373bc30f6d61757b09f08f6d44059ffa292990a14a672'
DEFAULT_TIERS = {'1m': (6,), '256k': (24, 30)}
TIERS = {**DEFAULT_TIERS, '256k': (24, 30, 34, 36, 38)}
CARDS = 4


# Exact full files. The kit may select 80 requests from a 100-record source.
DATA = {
    '1m': {
        'warm': (100, '662f2af6f508033cf3cd554005489acb80f891585f232f0c684598e4fb66cd70'),
        'c6_r1': (100, 'e418a674cba5bfab40de32697100083a619f064f86b1ccbb22d559dbff9a2efd'),
        'c6_r2': (100, '65a0c73057aa28ad18b08238914c8bbfb0dabe6b5560523653801451489a03a8'),
    },
    '256k': {
        'warm_edge': (80, '72f4c267ce6210b4f5969ba1089a669a853dc1fcc36253ee36737a5cecdfb987'),
        'c38_r1': (380, '0b0ddfc747fa32b5ad446b530bb47d5eefa9ab6cd50f1ee0143513f35f6c7a72'),
        'c38_r2': (380, '0cb62a10567cef2c7282b719095aa39c1485f090d231a9a9b9be0bf070f644ee'),
        'c34_r1': (340, '0f0d2de6b032c6b4f82eaa19c9681cd9c9c0566b033097d84744193e2fd1e6c1'),
        'c34_r2': (340, '0259de5de9097cbfcb75b7fe9d5c7be3f37f4aa22a8b0da4e33a89b519f38683'),
        'c36_r1': (360, '4beacad4bb4734cc1d9a1b657d1b72494a450618d5fe7d7933255ff225ded02e'),
        'c36_r2': (360, 'e027f068e579188509e4abafca6dbbdd419f3f7e2704044dc17f77ac16f07dc0'),
        'warm': (80, 'f296114c0b5388e4e2536873d24386313b9e00c3c9ca5d880aa0b398f825b2cb'),
        'c24_r1': (240, '7bf619b12edc383619210d68f5ebad4a616141d9201af66134a1165d61f48d5a'),
        'c24_r2': (240, '00c190f75ab412c064949b9d2bd033d315979bc7cac6f23bb55356e5b3a7584f'),
        'c30_r1': (300, 'ea949342b60496c6137c5b59f45be1e9876fe5bc37198c03beff0fe5a2357a03'),
        'c30_r2': (300, '710b57adb0c25eaa94cd5d941f625b8c3c410e6a9c6d182b47285b33f1434fb9'),
    },
}


def plan(tiers):
    edge = [c in (34, 36, 38) for c in tiers]
    require(not any(edge) or all(edge), 'Run C34/C36/C38 separately from C24/C30')
    yield ('warm_edge' if all(edge) else 'warm'), tiers[0], 0, 80
    for c in tiers:
        for i in (1, 2):
            yield f'c{c}_r{i}', c, i, max(80, 10*c)


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n')


def read(path):
    return json.loads(path.read_text())


def kit_for(path, bucket):
    require(path, 'Provide --kit or KIT pointing to pdbench.py')
    file = Path(path).resolve(strict=True)
    require(sha(file) == KIT_SHA, 'Unexpected pdbench.py revision')
    spec = importlib.util.spec_from_file_location('pdbench', file)
    kit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kit)
    kit.select_profile('hy4-flash-' + bucket)
    return kit


def make_row(kit, out, name, c, rep, n):
    raw = read(out / f'{name}.json')
    require(raw['num_prompts'] == raw['completed'] == n and raw['failed'] == 0,
            f'{name}: incomplete run, retain failures')
    require(len(raw['output_lens']) == n and all(x == 1 for x in raw['output_lens'])
            and raw['total_output_tokens'] == n, f'{name}: expected one output token per request')
    require(re.search(r'num_warmups=10\b', (out / f'{name}.log').read_text(errors='replace')),
            f'{name}: no evidence of ten client warmups')
    require(abs(raw['total_input_tokens'] / n / kit.PROTO['input_mean'] - 1)
            <= kit.PROTO['input_tol'], f'{name}: unexpected mean input length')
    before, after = [read(out / f'{name}.{side}.json') for side in ('before', 'after')]
    hit, queries, pre = (kit.delta(before, after, k) for k in kit.HIT + kit.PRE)
    require(all(x is not None and math.isfinite(x) for x in (hit, queries, pre))
            and 0 <= hit <= queries and queries > 0 and pre >= 0,
            f'{name}: invalid or reset metrics counters')
    ratio = kit.ratio(hit, queries)
    row = kit.tier_row('p', c, raw, ratio, None, rep, 10, tp=CARDS)
    require(not row['_errors'] and math.isclose(row['qpm'], 60 * raw['request_throughput'])
            and math.isclose(row['single_card_input_tpm'], row['input_tpm'] / CARDS)
            and math.isclose(row['single_card_uncached_input_tpm'],
                             row['input_tpm'] * (1 - ratio) / CARDS),
            f'{name}: client error or inconsistent accounting')
    changes = read(out / f'{name}.compile.json')
    row.update(preemptions=pre, compilation_files_changed=len(changes),
               requests_per_second=raw['request_throughput'], measured_query_tokens=queries,
               measured_hits=hit, submission_grade=False,
               steady_eligible=not changes and pre == 0
               and kit.PROTO['p_hit_min'] <= ratio <= kit.PROTO['p_hit_max'])
    return row


def repeat_check(kit, rows):
    # Match pdbench P C9. Keep token throughput as an extra screening guard.
    fields = ('mean_ttft_ms', 'qpm', 'input_tpm')
    spreads = {k: kit.spread([r[k] for r in rows]) for k in fields}
    worst = max(spreads['mean_ttft_ms'], spreads['qpm'])
    c9 = ('FAIL' if worst > kit.PROTO['disp_fail'] else
          'WARN' if worst > kit.PROTO['disp_warn'] else 'PASS')
    return spreads, c9


def combine(kit, bucket, rows):
    require([r['rep'] for r in rows] == [1, 2] and
            len({r['concurrency'] for r in rows}) == 1, 'Expected two repeats at one concurrency')
    a = kit.aggregate('p', rows)
    a['requests_per_second'] = a['qpm'] / 60
    a['total_completed'] = sum(r['completed'] for r in rows)
    a['total_requested'] = sum(r['num_prompts'] for r in rows)
    for key in ('measured_query_tokens', 'measured_hits', 'compilation_files_changed'):
        a[key] = sum(r[key] for r in rows)
    a['repeat'] = [{k: v for k, v in r.items() if not k.startswith('_')} for r in rows]
    a['steady_eligible'] = all(r['steady_eligible'] for r in rows)
    a['dispersion'], a['c9'] = repeat_check(kit, rows)
    a['eligible'] = (a['steady_eligible'] and a['verdict'] == 'PASS'
                     and max(a['dispersion'].values()) <= kit.PROTO['disp_fail'])
    a['input_ratio'] = a['single_card_input_tpm'] / TARGETS[bucket][0]
    a['uncached_ratio'] = a['single_card_uncached_input_tpm'] / TARGETS[bucket][1]
    a['joint'] = min(a['input_ratio'], a['uncached_ratio'])
    a['meets_targets'] = a['eligible'] and a['joint'] >= 1
    return a


def recompute(folder, kit_file):
    info = read(folder / 'inputs.json')
    bucket, tiers = info['bucket'], info['tiers']
    kit = kit_for(kit_file, bucket)
    require(info['kit_sha256'] == KIT_SHA and info['cards'] == CARDS
            and tiers and len(set(tiers)) == len(tiers)
            and set(tiers) <= set(TIERS[bucket]), 'Inconsistent run manifest')
    require(info['tokenizer_fp'] == kit.PROTO['expected_tokenizer_fp']
            and info['client_vllm'] == kit.PROTO['client_vllm_version'], 'Client or tokenizer mismatch')
    for name, c, rep, n in plan(tiers):
        rows, digest = DATA[bucket][name]
        require(info['datasets'][name] == dict(sha256=digest, rows=rows, requests=n),
                f'{name}: dataset identity mismatch')
        config = read(folder / f'{name}.config.json')
        require(config == dict(concurrency=c, requests=n, warmups=10, output_tokens=1,
                               dataset_sha256=digest, kit_sha256=KIT_SHA), f'{name}: config differs')
        hashes = read(folder / f'{name}.sha256.json')
        for suffix in ('config.json', 'json', 'log', 'before.json', 'after.json', 'compile.json'):
            require(sha(folder / f'{name}.{suffix}') == hashes[suffix], f'{name}: changed {suffix}')
    make_row(kit, folder, *next(plan(tiers)))
    calculated = []
    for c in tiers:
        rows = [make_row(kit, folder, f'c{c}_r{rep}', c, rep, max(80, 10*c))
                for rep in (1, 2)]
        calculated.append(combine(kit, bucket, rows))
    summary = read(folder / 'summary.json')
    require(summary['bucket'] == bucket and summary['tiers'] == calculated
            and summary['submission_grade'] is False, 'Saved and recomputed summaries differ')
    for a in calculated:
        print(bucket, 'C', a['concurrency'], 'RPS', round(a['requests_per_second'], 4),
              'TTFT_ms', round(a['mean_ttft_ms'], 2), 'joint_pct', round(100*a['joint'], 3),
              'C9', a['c9'], 'eligible', a['eligible'], 'meets_targets', a['meets_targets'])


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', default=os.environ.get('KIT'))
    p.add_argument('folders', type=Path, nargs='+')
    args = p.parse_args()
    for folder in args.folders:
        recompute(folder, args.kit)
