"""Add a periodic 8K SWA checkpoint only in a separate single-D launch."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    here=Path(__file__).resolve().parent
    assert dest.name=='retention_stage' and not dest.is_symlink()
    pins=json.loads((here/'kit_sources.json').read_text())
    for k,h in pins.items():
        if k.startswith('stage/'):
            assert hashlib.sha256((here/k).read_bytes()).hexdigest()==h
    shutil.copytree(here/'stage',dest,ignore=shutil.ignore_patterns('__pycache__','p.py'))
    for filename,before,after in (
        ('d.py','    return baseline', '''    if os.environ.get('HY4_D_PERIODIC_SWA')!='8192':
        raise RuntimeError('Dedicated 8K SWA checkpoint test only')
    ref.extend(['--prefix-cache-retention-interval','8192'])
    return baseline'''),
        ('serve_role.py','    from cold import evidence', '''    if opts.role!='d' or os.environ.get('HY4_D_PERIODIC_SWA')!='8192':
        raise RuntimeError('Dedicated D16 experiment only')
    argv.extend(['--prefix-cache-retention-interval','8192'])
    from cold import evidence'''),
        ('serve_role.py',"            'target_enforce_eager':", """            'retention_interval': config.cache_config.prefix_cache_retention_interval,
            'target_enforce_eager':""")):
        file=dest/filename
        text=file.read_text()
        assert text.count(before)==1
        text=text.replace(before,after)
        ast.parse(text)
        file.write_text(text)
    return {str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(dest.rglob('*')) if f.is_file()}


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
