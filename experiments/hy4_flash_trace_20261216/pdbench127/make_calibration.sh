#!/bin/bash
# Isolated Flash EP16 recording and R0 placement adapter. Same base as pfix.
set -euo pipefail
test "$(hostname -s)" = pod2c2
repo=/home/chenhw5/vllmhcu033
N=/model_copy/chenhw5_hy4_night_20261216
dest="$N/variants/r0_f610f2e2_51a1d84"
mkdir -m 700 "$dest"
cd "$dest"
src=adapter_extension/src
module="$src/hcu_vllm_das/models/hy_v4_flash"
git -C "$repo" archive f23d076 "$src" |tar -xf -
git -C "$repo" show "f610f2e2:$module/attention.py" > "$module/attention.py"
git -C "$repo" diff 51a1d84^ 51a1d84 -- "$module" | git apply --check
git -C "$repo" diff 51a1d84^ 51a1d84 -- "$module" | git apply
python3 -B - <<'PY'
import ast,hashlib,json
from pathlib import Path
src=Path('adapter_extension/src')
ref=Path('../attn_f610f2e2/inventory.json')
assert hashlib.sha256(ref.read_bytes()).hexdigest()=='03f7cde13ce859eb2422a352c0371247f51fb8d79226d42b0b589e968f599226'
pins=json.loads(ref.read_bytes())
digest={}
for f in sorted(src.rglob('*')):
    if f.is_file():
        if f.suffix=='.py':
            ast.parse(f.read_text())
        digest[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
expected={str(src/'hcu_vllm_das/models/hy_v4_flash'/name) for name in
          ('core_moe.py','model.py','flash_static.py','flash_static_calibration.py','flash_static_routing.py')}
assert {k for k in set(digest)|set(pins) if digest.get(k)!=pins.get(k)}==expected
out=Path('inventory.json')
out.write_text(json.dumps(digest,sort_keys=True,indent=2)+'\n')
print(hashlib.sha256(out.read_bytes()).hexdigest())
PY
