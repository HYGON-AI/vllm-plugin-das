"""Build a DP16 affinity-only trial without rewriting a baseline launcher."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    here=Path(__file__).resolve().parent
    if dest.name!='affinity_stage' or dest.is_symlink():
        raise ValueError('Expected a new affinity_stage')
    pins=json.loads((here/'kit_sources.json').read_text())
    for k,h in pins.items():
        if k.startswith('stage/') and hashlib.sha256((here/k).read_bytes()).hexdigest()!=h:
            raise ValueError(k)
    shutil.copytree(here/'stage',dest,ignore=shutil.ignore_patterns('__pycache__','p.py'))
    shutil.copyfile(here/'route_headroom.py',dest/'bin/route_headroom.py')
    file=dest/'bin/local_route.py'
    text=file.read_text()
    before='''            if (not waiting and pressure < 0.95
                    and max(running, c.engine_inflight[self.engines[rank]]) < self.max_active):'''
    after='''            if reusable(waiting, running, pressure, c.engine_inflight[self.engines[rank]],
                        self.max_active):'''
    assert text.count(before)==1
    text=text.replace('from array import array','from array import array\nfrom route_headroom import reusable')
    text=text.replace(before,after)
    ast.parse(text)
    file.write_text(text)
    file=dest/'bin/vllm'
    text=file.read_text()
    marker="    from vllm.entrypoints.cli.main import main"
    assert text.count(marker)==1
    text=text.replace(marker,'''    import os
    if os.environ.get('HY4_D_KEEP_AFFINITY')!='1':
        raise RuntimeError('Dedicated low-pressure affinity trial only')
'''+marker).replace('local full-prompt affinity enabled','low-pressure full-prompt affinity enabled')
    ast.parse(text)
    file.write_text(text)
    return {str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(dest.rglob('*')) if f.is_file()}


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
