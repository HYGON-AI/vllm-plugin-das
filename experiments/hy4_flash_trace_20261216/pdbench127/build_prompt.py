"""Create isolated executables, using the unchanged client and DP16 affinity."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys


def build(dest):
    root=Path(__file__).resolve().parent
    manifest={}
    pins=json.loads((root/'kit_sources.json').read_text())
    for k,h in pins.items():
        if k.startswith('stage/') and hashlib.sha256((root/k).read_bytes()).hexdigest()!=h:
            raise ValueError('Check stage '+k)
    for role in ('p','d'):
        if role=='p':
            path=dest/'encode_bin'
            path.mkdir()
            entry=path/'vllm'
            shutil.copyfile(root/'segment_vllm',entry)
        else:
            path=dest/'dencode_stage'
            shutil.copytree(root/'stage',path,ignore=shutil.ignore_patterns('p.py','__pycache__'))
            entry=path/'bin/vllm'
        body=entry.read_text()
        if role=='d':
            marker='    install()\n    sys.exit(main())'
            assert body.count(marker)==1
            body=body.replace(marker,'''    if (sys.argv[2]!='/model_copy/Hy4-flash-Channel-INT4-w4a8'
            or sys.argv[sys.argv.index('--api-server-count')+1]!='1'
            or sys.argv[sys.argv.index('--data-parallel-size')+1]!='16'
            or sys.argv[sys.argv.index('--tokenizer')+1]!='/model_copy/chenhw5_hy4_night_20261216/ref_tokenizer'):
        raise RuntimeError('Dedicated DP16 experiment only')
    install()
    from parallel_prompt import install as install_renderer
    install_renderer()
    sys.exit(main())''')
        else:
            assert 'from parallel_chat import install' in body
            body=body.replace('from parallel_chat import install','from parallel_prompt import install')
        ast.parse(body)
        entry.write_text(body)
        entry.chmod(0o755)
        for target in ['parallel_prompt.py','parallel_encode.py','parallel_chat.py']:
            shutil.copyfile(root/target,entry.parent/target)
        manifest[path.name]={str(f.relative_to(path)):hashlib.sha256(f.read_bytes()).hexdigest()
                             for f in sorted(path.rglob('*')) if f.is_file()}
    return manifest


if __name__=='__main__':
    print(json.dumps(build(Path(sys.argv[1])),indent=2))
