"""Build an isolated, single-file change to the mapped or linear P16 overlay."""
import json
import hashlib
from pathlib import Path
import shutil
import sys
from prepare import HERE,MOD,inventory,digest

MODULE=MOD.parent/'megamoe_w4a8.py'
DEST=Path('variants/p_tile64_ef0832')

def build(lab,plugin):
    base=lab/'variants/p_budget_r0_ef0832'
    out=lab/DEST
    pin=json.loads((HERE/'map_pins.json').read_text())['build']['adapter']
    if out.exists() or out.resolve()!=out or digest(base/'inventory.json')!=pin:
        raise ValueError('unexpected input')
    files=json.loads((base/'inventory.json').read_bytes())
    if inventory(base,base/'adapter_extension/src')!=files:
        raise ValueError('source mismatch')
    files[str(MODULE)]=digest(plugin/MODULE)
    raw=(json.dumps(files,sort_keys=True,indent=2)+'\n').encode()
    if hashlib.sha256(raw).hexdigest()!=(HERE/'tile64.sha256').read_text().strip():
        raise ValueError('tile overlay changed')
    for name in files:
        target=out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile((plugin if name==str(MODULE) else base)/name,target,follow_symlinks=False)
    if inventory(out,out/'adapter_extension/src')!=files:
        raise ValueError('destination mismatch')
    (out/'inventory.json').write_bytes(raw)

if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
