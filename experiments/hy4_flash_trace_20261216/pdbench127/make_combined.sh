#!/bin/bash
# PCP16 trials retain the same graph ownership fix as the repaired baseline.
set -euo pipefail
test "$(hostname -s)" = pod2c2
N=/model_copy/chenhw5_hy4_night_20261216
dest="$N/variants/p_trace_fix_20261217"
mkdir -m 700 "$dest"
cd "$dest"
src=adapter_extension/src
module="$src/hcu_vllm_das/models/hy_v4_flash"
cp -a ../trace2f183ee/adapter_extension .
cp "../attn_f610f2e2/$module/attention.py" "$module/"
python3 -B - <<'PY'
import ast,json,hashlib
from pathlib import Path
src=Path('adapter_extension/src')
digest={}
for f in sorted(src.rglob('*')):
    if f.is_file():
        if f.suffix=='.py':
            ast.parse(f.read_text())
        digest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
Path('inventory.json').write_text(json.dumps(digest,sort_keys=True,indent=2)+'\n')
print('staged',len(digest),hashlib.sha256(Path('inventory.json').read_bytes()).hexdigest())
PY
