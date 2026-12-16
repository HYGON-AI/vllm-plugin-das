"""Use the verified parallel encoder with real DP16 KV routing on a fresh endpoint."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    if dest.name!='dsegment_stage' or dest.is_symlink():
        raise ValueError('Requires its own launch directory')
    here=Path(__file__).resolve().parent
    files=json.loads((here/'kit_sources.json').read_text())
    libs=json.loads((here/'segment_bin.json').read_text())
    chosen=('parallel_encode.py','parallel_chat.py')
    for name,digest in list(files.items())+[(f,libs[f]) for f in chosen]:
        if name.startswith('stage/') or name in chosen:
            if hashlib.sha256((here/name).read_bytes()).hexdigest()!=digest:
                raise ValueError(name)
    shutil.copytree(here/'stage',dest,ignore=shutil.ignore_patterns('p.py','__pycache__'))
    for name in chosen:
        shutil.copyfile(here/name,dest/'bin'/name)
    entry=dest/'bin/vllm'
    s=entry.read_text()
    marker='    install()\n    sys.exit(main())'
    if s.count(marker)!=1:
        raise RuntimeError('Check DP16 CLI wrapper')
    s=s.replace(marker,'''    import os
    if (os.environ.get('HY4_SEGMENTED_PROMPT') != '1'
            or sys.argv[2]!='/model_copy/Hy4-flash-Channel-INT4-w4a8'
            or sys.argv[sys.argv.index('--api-server-count')+1]!='1'
            or sys.argv[sys.argv.index('--data-parallel-size')+1]!='16'
            or sys.argv[sys.argv.index('--tokenizer')+1]!='/model_copy/chenhw5_hy4_night_20261216/ref_tokenizer'):
        raise RuntimeError('Dedicated DP16 segmented prompt experiment only')
    install()
    from parallel_chat import install as install_renderer
    install_renderer()
    sys.exit(main())''')
    ast.parse(s)
    entry.write_text(s)
    return {str(f.relative_to(dest.parent)):hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(dest.rglob('*')) if f.is_file()}


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
