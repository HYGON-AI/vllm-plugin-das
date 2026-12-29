#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Replay one HY4 Flash PCP4 EP4 producer using the external customer kit."""
import argparse
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
from types import SimpleNamespace
from urllib.parse import urlsplit
from urllib.request import urlopen

from results import CARDS, DATA, DEFAULT_TIERS, KIT_SHA, TIERS, combine, kit_for, make_row, plan, require, save, sha

def inspect(kit, bucket, tiers, tokenizer, data):
    fp, missing = kit.tokenizer_fingerprint(str(tokenizer))
    require(not missing and fp == kit.PROTO['expected_tokenizer_fp'], 'Tokenizer fingerprint mismatch')
    info = dict(bucket=bucket, tiers=tiers, cards=CARDS, kit_sha256=KIT_SHA,
                tokenizer_fp=fp, tokenizer_sha256={k: sha(tokenizer/k) for k in kit.TOKENIZER_FILES},
                scripts={k: sha(Path(__file__).with_name(k)) for k in ('client.py', 'results.py')},
                protocol=kit.PROTO['protocol_version'], datasets={})
    for name, _, _, n in plan(tiers):
        file = data / bucket / (name + '.jsonl')
        rows, expected = DATA[bucket][name]
        actual = sha(file)
        require(actual == expected and kit.n_lines(file) == rows and rows >= n,
                f'{bucket}/{name}: full dataset or SHA256 mismatch')
        info['datasets'][name] = dict(sha256=actual, rows=rows, requests=n)
    return info


def stamp(root):
    require(root.is_dir(), 'Provide the active server compiler cache directory')
    result = {}
    for f in root.rglob('*'):
        if f.suffix in ('.json', '.so', '.hsaco', '.py') and f.is_file():
            s = f.stat()
            result[str(f.relative_to(root))] = [s.st_mtime_ns, s.st_size]
    require(result, 'No compiler artifacts visible. Check the shared cache mount.')
    return result


def run(args, kit, info):
    base = args.base_url.rstrip('/')
    parts = urlsplit(base)
    require(parts.scheme in {'https', 'http'} and parts.hostname and not parts.username
            and not parts.password and not parts.query and not parts.fragment,
            'Provide a plain service root URL, without credentials')
    version = metadata.version('vllm')
    require(version == kit.PROTO['client_vllm_version'] and shutil.which('vllm'),
            'Use the matching customer vLLM client environment')
    info.update(client_vllm=version, model=args.served_model_name)
    out = args.out.resolve()
    cache = args.cache_dir.resolve(strict=True)
    require(cache != out and cache not in out.parents, 'Keep run artifacts outside compiler caches')
    stamp(cache)
    out.mkdir(parents=True, exist_ok=False)
    save(out/'inputs.json', info)
    a = SimpleNamespace(base_url=base, model_path=str(args.tokenizer.resolve()),
                        served_model_name=args.served_model_name, keep_texts=False)
    summary = dict(role='p', bucket=args.bucket, tiers=[], submission_grade=False,
                   model_accuracy='unverified', extended_client=any(x > 8 for x in info['tiers']))
    for name, c, rep, n in plan(info['tiers']):
        ds = (args.data / args.bucket / (name + '.jsonl')).resolve()
        require(sha(ds) == info['datasets'][name]['sha256'], f'{name}: input changed')
        with urlopen(base + '/health', timeout=8) as res:
            require(res.status == 200, 'Server not healthy')
        save(out/(name+'.config.json'), dict(concurrency=c, requests=n, warmups=10,
              output_tokens=1, dataset_sha256=info['datasets'][name]['sha256'], kit_sha256=KIT_SHA))
        cache0 = stamp(cache)
        def snapshot(side):
            counters, _ = kit.scrape_snapshot(base + '/metrics', kit.HIT + kit.PRE)
            save(out/f'{name}.{side}.json', counters)
            require(all(v is not None for v in counters.values()), 'Missing hit/preemption counters')
        snapshot('before')
        try:
            kit.bench(a, str(ds), c, 1, n, 10, str(out), name, 'ttft,e2el')
        finally:
            cache1 = stamp(cache)
            changed = {k: [cache0.get(k), cache1.get(k)] for k in sorted(cache0.keys() | cache1.keys())
                       if cache0.get(k) != cache1.get(k)}
            save(out/f'{name}.compile.json', changed)
            snapshot('after')
        row = make_row(kit, out, name, c, rep, n)
        save(out/f'{name}.row.json', row)
        save(out/f'{name}.sha256.json', {
            suffix: sha(out / f'{name}.{suffix}')
            for suffix in ('config.json', 'json', 'log', 'before.json', 'after.json', 'compile.json')
        })
        print(name, 'completed', row['completed'], 'TTFT_ms', round(row['mean_ttft_ms'], 2),
              'APC', row['prefix_hit'], 'preemptions', row['preemptions'],
              'cache_changes', len(changed), flush=True)
        if rep == 1:
            first = row
        elif rep == 2:
            tier = combine(kit, args.bucket, [first, row])
            summary['tiers'].append(tier)
            save(out/'summary.json', summary)
            print('C', c, 'RPS', round(tier['requests_per_second'], 4),
                  'joint_pct', round(tier['joint']*100, 2), 'C9', tier['c9'], 'eligible', tier['eligible'], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--kit', default=os.environ.get('KIT'))
    p.add_argument('--tokenizer', type=Path, default=os.environ.get('TOKENIZER'))
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--bucket', required=True, choices=TIERS)
    p.add_argument('--tiers', help='1m: 6. 256k: 24,30 or 34,36,38 (or one tier).')
    p.add_argument('--base-url')
    p.add_argument('--served-model-name', default='hy4-flash-int4-w4a8')
    p.add_argument('--cache-dir', type=Path)
    p.add_argument('--out', type=Path)
    p.add_argument('--check-inputs', action='store_true')
    a = p.parse_args()
    if not a.tokenizer:
        p.error('Provide --tokenizer or TOKENIZER')
    tiers = list(map(int, a.tiers.split(','))) if a.tiers else list(DEFAULT_TIERS[a.bucket])
    require(tiers and len(set(tiers)) == len(tiers) and set(tiers) <= set(TIERS[a.bucket]),
            'Unsupported or duplicate concurrency')
    kit = kit_for(a.kit, a.bucket)
    info = inspect(kit, a.bucket, tiers, a.tokenizer, a.data)
    if a.check_inputs:
        print(json.dumps(info, indent=2))
        return
    if not (a.out and a.base_url and a.cache_dir):
        p.error('A live run needs --base-url, --cache-dir and a fresh --out')
    run(a, kit, info)


if __name__ == '__main__':
    main()
