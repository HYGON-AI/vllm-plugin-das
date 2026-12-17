"""Stage a new offline A/B tree. Never modify the launcher, base, or service."""
import argparse
import ast
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys

from build import build

BASE_SHA = '15b7ae38a0b57e1072fd6c7b7219adbbae7480d4caed7e13756191d53a609f11'
MOD = Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')


def digest(f):
    return sha256(f.read_bytes()).hexdigest()


def all_files(root):
    files = {}
    for f in (root/'adapter_extension/src').rglob('*'):
        alias = root/'adapter_extension/src/triton_tmp_dir/minimax31_prefill_triton.py'
        expected = root/'adapter_extension/src/hcu_vllm_das/parallel/minimax31_prefill_triton.py'
        if f.is_symlink() and (f != alias or f.readlink().is_absolute() or f.resolve() != expected):
            raise ValueError('symlink in experimental inventory')
        if f.is_file():
            files[str(f.relative_to(root))] = digest(f)
    return files


def stage(base, dest, src):
    if dest.exists() or base in dest.parents or dest in base.parents:
        raise ValueError("expected new separate output")
    manifest = base/'inventory.json'
    r0 = json.loads(Path(__file__).parents[1].joinpath('p_budget/map_pins.json').read_text())['build']['adapter']
    if digest(manifest) not in {BASE_SHA,r0}:
        raise ValueError('unreviewed ef0832 tree')
    files = json.loads(manifest.read_bytes())
    if files != all_files(base):
        raise ValueError('source inventory drift')
    path = MOD/'core_moe.py'
    core = (base/path).read_text()
    old = ('import torch\nfrom torch import nn', '            pcp = pcp_enabled(current)\n')
    hook = """            if pcp and os.environ.get('HCU_HY4_FLASH_P_PACKED_IDS') in ('1', 'native', 'chunks'):
                from .packed_ids import prepare_prefill
                prepare_prefill(current)
"""
    if any(core.count(t)!=1 for t in old) or hook not in (src/path).read_text():
        raise ValueError('unexpected hook site')
    changed = core.replace(old[0], 'import os\n\n'+old[0]).replace(old[1],old[1]+hook)
    ast.parse(changed)
    packed = MOD/'packed_ids.py'
    ast.parse((src/packed).read_text())
    dest.mkdir(mode=0o700)
    for rel in files:
        (dest/rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base/rel, dest/rel, follow_symlinks=False)
    (dest/path).write_text(changed)
    shutil.copyfile(src/packed, dest/packed)
    lib = build(dest/MOD)
    inventory = all_files(dest)
    delta = sorted(set(files) | set(inventory))
    delta = [key for key in delta if files.get(key) != inventory.get(key)]
    if set(delta) != {str(path), str(packed), str(lib.relative_to(dest))}:
        raise ValueError("unexpected overlay edits")
    inventory_file = dest/'inventory.json'
    inventory_file.write_text(json.dumps(inventory,sort_keys=True,indent=2)+'\n')
    print(json.dumps(dict(abi=sys.implementation.cache_tag,base=digest(manifest), inventory=digest(inventory_file),
                          changes=delta),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('base','dest','src'):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    stage(a.base.resolve(), a.dest.resolve(), a.src.resolve())
