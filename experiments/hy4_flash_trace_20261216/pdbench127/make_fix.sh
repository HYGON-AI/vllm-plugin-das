#!/bin/bash
# Isolate the storage fix from every other candidate.
set -euo pipefail
test "$(hostname -s)" = pod2c2
repo=/home/chenhw5/vllmhcu033
N=/model_copy/chenhw5_hy4_night_20261216
dest="$N/variants/attn_f610f2e2"
mkdir -m 700 "$dest"
cd "$dest"
src=adapter_extension/src
module="$src/hcu_vllm_das/models/hy_v4_flash"
testfile=tests/vllm033/test_hyv4_flash_active_attention_compile_boundary.py
git -C "$repo" archive f23d076 "$src" |tar -xf -
git -C "$repo" archive f610f2e2 "$testfile" |tar -xf -
git -C "$repo" diff --exit-code f23d076 f610f2e2^ -- "$module/attention.py"
git -C "$repo" show "f610f2e2:$module/attention.py" >"$module/attention.py"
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
