"""Install the two provider changes over a verified N1 inventory, never in place."""
import ast
import hashlib
import json
from pathlib import Path
import shutil
import sys

def sha(x):
    return hashlib.sha256(x.read_bytes()).hexdigest()

def build(root, src):
    original = root/'p_n1_f610f2e2'
    dest = root/'p_n1_ef0832'
    assert sha(original/'inventory.json')=='39f58e8440591a8723aa44d170909cbef4b1ce39f0d5e86e0799ec65534736dd'
    inventory = json.loads((original/'inventory.json').read_text())
    for name,digest in inventory.items():
        assert sha(original/name)==digest, name
    shutil.copytree(original,dest,symlinks=True)
    for name in ('megamoe_runtime.py','megamoe_w4a8.py'):
        file=Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')/name
        content=(src/file).read_bytes()
        ast.parse(content)
        (dest/file).write_bytes(content)
        inventory[str(file)]=sha(dest/file)
    (dest/'inventory.json').write_text(json.dumps(inventory,sort_keys=True,indent=2)+'\n')
    assert sha(dest/'inventory.json')=='15b7ae38a0b57e1072fd6c7b7219adbbae7480d4caed7e13756191d53a609f11'

if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
