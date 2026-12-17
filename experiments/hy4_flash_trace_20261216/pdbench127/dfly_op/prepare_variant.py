"""Offline, deterministic adapter tree for the paired-norm test. No node needed."""
import ast
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile

BASE='f23d0762abaeb2400fcbee5f5ba579580818dec0'
PAIR='5f089a945f600c28c03398183a80f9e4fb076cb7'
SRC=Path('adapter_extension/src')
MODULE=SRC/'hcu_vllm_das/models/hy_v4_flash'
ALLOWED={MODULE/'dfly.py',MODULE/'dfly_rms_pair.py'}
ALIAS=SRC/'triton_tmp_dir/minimax31_prefill_triton.py'


def build(repo,dest):
    if dest.resolve()!=dest or dest.name!='dfly_pair_v1':
        raise ValueError('Use a new, absolute dfly_pair_v1 directory')
    study=json.loads(Path(__file__).with_name('study.json').read_text())
    if study['codes']['gpu'] or study['codes']['head']:
        raise RuntimeError('incomplete microbenchmark')
    dest.mkdir(mode=0o700)
    git=['git','-C',str(repo)]
    with subprocess.Popen(git+['archive',BASE,'--',str(SRC)],stdout=subprocess.PIPE) as cmd:
        with tarfile.open(mode='r|',fileobj=cmd.stdout) as src:
            for member in src:
                rel=Path(member.name)
                if rel.is_absolute() or '..' in rel.parts or not (member.isfile() or member.isdir()
                        or member.issym() and rel==ALIAS):
                    raise ValueError(member.name)
                if member.issym():
                    target=(dest/rel.parent/member.linkname).resolve()
                    if target!=dest/SRC/'hcu_vllm_das/parallel/minimax31_prefill_triton.py':
                        raise ValueError(member.linkname)
                src.extract(member,path=dest)
        if cmd.wait():
            raise RuntimeError('git archive failed')
    def inventory():
        hashes={}
        for f in sorted((dest/SRC).rglob('*')):
            if f.is_file():
                if f.suffix=='.py':
                    ast.parse(f.read_text())
                hashes[str(f.relative_to(dest))]=hashlib.sha256(f.read_bytes()).hexdigest()
        return hashes
    before=inventory()
    for path in ALLOWED:
        (dest/path).write_bytes(subprocess.check_output(git+['show',PAIR+':'+str(path)]))
    after=inventory()
    changed={Path(name) for name in set(before)|set(after) if before.get(name)!=after.get(name)}
    if changed!=ALLOWED or after[str(MODULE/'dfly_rms_pair.py')]!=study['source']['dfly_rms_pair.py']:
        raise ValueError('expected only DFly integration and the tested kernel')
    data=(json.dumps(after,sort_keys=True,indent=2)+'\n').encode()
    (dest/'inventory.json').write_bytes(data)
    print(hashlib.sha256(data).hexdigest())


if __name__=='__main__':
    build(Path(sys.argv[1]),Path(sys.argv[2]))
