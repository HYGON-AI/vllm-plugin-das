#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build an isolated, source-checked HY4 Flash PCP4 producer. Does not start a server."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

HERE=Path(__file__).resolve().parent
REPO=HERE.parents[2]
VARIANTS=('rpc','rpcvalue','fastids','shkv')
OVERLAYS={'rpc':('rpc',),'rpcvalue':('rpc',),'fastids':('rpc','array'),'shkv':('rpc','shared')}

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
    p.add_argument('out',type=Path)
    p.add_argument('--variant',choices=VARIANTS,default='rpc')
    p.add_argument('--source-only',action='store_true')
    a=p.parse_args()
    build(a.out,a.variant,a.source_only)
