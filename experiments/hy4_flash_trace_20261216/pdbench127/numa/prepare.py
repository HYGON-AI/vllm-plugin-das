"""Generate a separate experimental PCP16 worker tree from the verified control."""
import ast
import hashlib
import json
import shutil
from pathlib import Path
import sys

PIN='03f7cde13ce859eb2422a352c0371247f51fb8d79226d42b0b589e968f599226'
MOD=Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def build(root):
    original=root/'attn_f610f2e2'
    target=root/'p_n1_f610f2e2'
    if root!=root.resolve() or original.resolve()!=original or target.exists():
        raise ValueError('expected one verified original and a new target')
    docs=original/'inventory.json'
    if digest(docs)!=PIN:
        raise ValueError('unreviewed base')
    hashes=json.loads(docs.read_text())
    for name,value in hashes.items():
        if digest(original/name)!=value:
            raise ValueError(name)
    target.mkdir(mode=0o700)
    shutil.copytree(original/'adapter_extension',target/'adapter_extension',symlinks=True)
    file=target/MOD/'vl_model.py'
    token='        validate_runtime(vllm_config)\n        super().__init__()'
    text=file.read_text()
    if text.count(token)!=1:
        raise ValueError('model entry moved')
    text=text.replace(token,token+'\n        from .p_local import bind as bind_main\n        bind_main(vllm_config)')
    ast.parse(text)
    file.write_text(text)
    shutil.copyfile(Path(__file__).with_name('p_local.py'),target/MOD/'p_local.py')
    after={str(f.relative_to(target)):digest(f) for f in (target/'adapter_extension/src').rglob('*') if f.is_file()}
    changed={n for n in set(after)|set(hashes) if hashes.get(n)!=after.get(n)}
    if changed!={str(MOD/f) for f in ('vl_model.py','p_local.py')}:
        raise ValueError(changed)
    result=target/'inventory.json'
    result.write_text(json.dumps(after,sort_keys=True,indent=2)+'\n')
    print(digest(result))


if __name__=='__main__':
    build(Path(sys.argv[1]))
