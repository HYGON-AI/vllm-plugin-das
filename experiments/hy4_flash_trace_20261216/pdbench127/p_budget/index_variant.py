"""Build an isolated IndexPool-only overlay from the pinned matched P16 plugin."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

from prepare import HERE, MOD, inventory, digest

MODULE = MOD.parent / 'indexpool_prepare.py'
DEST = Path('variants/p_idx_ef0832')


def build(lab, plugin):
    base = lab/'variants/p_budget_r0_ef0832'
    out = lab/DEST
    pin = json.loads((HERE/'map_pins.json').read_text())['build']['adapter']
    if out.exists() or out.resolve()!=out or base.resolve()!=base or digest(base/'inventory.json')!=pin:
        raise ValueError('unverified source or destination')
    files = json.loads((base/'inventory.json').read_bytes())
    if inventory(base,base/'adapter_extension/src')!=files:
        raise ValueError('source mismatch')
    if (plugin/MODULE).resolve()!=plugin/MODULE or files[str(MODULE)]==digest(plugin/MODULE):
        raise ValueError('check the IndexPool patch')
    files[str(MODULE)] = digest(plugin/MODULE)
    raw = (json.dumps(files,sort_keys=True,indent=2)+'\n').encode()
    if hashlib.sha256(raw).hexdigest()!=(HERE/'index.sha256').read_text().strip():
        raise ValueError('unreviewed IndexPool adapter')
    out.mkdir(mode=0o700)
    for name in files:
        target = out/name
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile((plugin if name==str(MODULE) else base)/name,target,follow_symlinks=False)
    if inventory(out,out/'adapter_extension/src')!=files:
        raise ValueError('destination mismatch')
    (out/'inventory.json').write_bytes(raw)


if __name__=='__main__':
    build(*map(Path,sys.argv[1:]))
