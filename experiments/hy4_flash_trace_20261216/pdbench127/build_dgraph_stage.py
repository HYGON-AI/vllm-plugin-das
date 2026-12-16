"""Build only the isolated graph draft entry; the P and D baselines stay intact."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    here=Path(__file__).resolve().parent
    assert dest.name=='graph_stage' and not dest.is_symlink()
    pins=json.loads((here/'kit_sources.json').read_text())
    for k,h in pins.items():
        if k.startswith('stage/'):
            assert hashlib.sha256((here/k).read_bytes()).hexdigest()==h
    shutil.copytree(here/'stage',dest,ignore=shutil.ignore_patterns('__pycache__','p.py'))
    shutil.copyfile(here/'graph_policy.py',dest/'graph_policy.py')
    file=dest/'d.py'
    text=file.read_text()
    assert text.count('    return baseline')==1
    text=text.replace('    return baseline','''    from graph_policy import graph_argv, install
    install()
    ref[:]=graph_argv(ref)
    return baseline''')
    ast.parse(text)
    file.write_text(text)
    return {str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(dest.rglob('*')) if f.is_file()}


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
