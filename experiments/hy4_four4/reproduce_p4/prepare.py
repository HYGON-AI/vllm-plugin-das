#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated, source-checked HY4 Flash PCP4 producer. Does not start a server."""
import argparse
import gate30
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
BASE_ARRAY=('rpc', 'array')
COMBO=(*BASE_ARRAY, 'skip_meta', 'fwht29', 'ihc29')
OVERLAYS={
    'rpc': ('rpc',),
    'rpcvalue': ('rpc',),
    'fastids': BASE_ARRAY,
    'shkv': ('rpc', 'shared'),
    'dense29': (*BASE_ARRAY, 'dense29'),
    'skip29': (*BASE_ARRAY, 'skip_meta'),
    'fwht29': (*BASE_ARRAY, 'fwht29'),
    'ihc29': (*BASE_ARRAY, 'ihc29'),
    'combo29': COMBO,
    'joint29': (*COMBO, 'dense29'),
    'ep4host': (*COMBO, 'dense29', 'ep4_host'),
    'peak29': (*COMBO, 'dense29', 'gate29'),
    'swa30': (*COMBO, 'dense29', 'gate29', 'swa30'),
}
OVERLAYS['ep4share']=(*OVERLAYS['ep4host'], 'shared')
OVERLAYS['ep4async']=(*OVERLAYS['ep4host'], 'async50')
OVERLAYS['ep4asyncshare']=(*OVERLAYS['ep4async'], 'async_shared')
for candidate in ('mix81','mix89'):
    OVERLAYS[candidate]=OVERLAYS['ep4asyncshare']
GATE_MODES={'gate30serial':'serial','gate30equal':'equal'}
for name in GATE_MODES:
    OVERLAYS[name]=OVERLAYS['peak29']
GATE_MODES['gate30host']='equal'
OVERLAYS['gate30host']=(*OVERLAYS['gate30equal'],'ep4_host')
OVERLAYS['fit24']=(*OVERLAYS['mix89'], 'fit24')
OVERLAYS['int24']=OVERLAYS['fit24']
OVERLAYS['combo34']=(*OVERLAYS['int24'], 'combo34')
OVERLAYS['matched']=OVERLAYS['int24']
OVERLAYS['t34']=OVERLAYS['combo34']
OVERLAYS['combo_matched']=OVERLAYS['combo34']
VARIANTS=tuple(OVERLAYS)

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(path):
    return json.loads(path.read_text())

def build(out,variant,source_only):
    if out.exists() or out.is_symlink() or REPO in out.resolve().parents:
        raise FileExistsError("Choose a fresh output directory outside the checkout")
    out=out.resolve()
    out.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=out.parent,prefix='.stage-') as folder:
        temp=Path(folder)/'src'
        subprocess.run([sys.executable,'-B',str(HERE/'base/repro.py'),
                        'source-only' if source_only else 'build',
                        '--out',str(temp),'--repo',str(REPO)],check=True)
        m=read(HERE/'base/source.json')
        expected={**m['unchanged'],**m['overlay']}
        for name in OVERLAYS[variant]:
            root=HERE/'overlays'/name
            delta=read(root.with_suffix('.json'))
            for rel,digest in delta.items():
                p=root/rel
                if (not rel.startswith('hcu_vllm_das/') or p.suffix!='.py'
                        or p.resolve()!=p or root not in p.parents or sha(p)!=digest):
                    raise ValueError('Unreviewed overlay '+rel)
                (temp/rel).write_bytes(p.read_bytes())
                expected[rel]=digest
        if variant in GATE_MODES:
            rendered = gate30.render(temp)
            (temp/gate30.ATTN).write_text(rendered)
            expected[str(gate30.ATTN)] = gate30.TARGET
        for rel,digest in expected.items():
            p=temp/rel
            if sha(p)!=digest:
                raise ValueError('Unexpected result '+rel)
            if p.suffix=='.py':
                compile(p.read_bytes(),rel,'exec')
        if out.exists() or out.is_symlink():
            raise FileExistsError(out)
        temp.rename(out)
        print(variant,len(expected),'checked source files in',out)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    if sys.argv[1:] == ["--list-variants"]:
        print(*VARIANTS, sep="\n")
        sys.exit()
    p.add_argument('out',type=Path)
    p.add_argument('--variant',choices=VARIANTS,default='rpc')
    p.add_argument('--source-only',action='store_true')
    a=p.parse_args()
    build(a.out,a.variant,a.source_only)
