#!/bin/bash
# Assemble an immutable adapter for short-lived experiments outside the user's checkout.
set -euo pipefail
test "$(hostname -s)" = pod2c2
repo=/home/chenhw5/vllmhcu033
N=/model_copy/chenhw5_hy4_night_20261216
dest="$N/variants/trace2f183ee"
mkdir -m 700 -p "$N/variants"
mkdir -m 700 "$dest"
cd "$dest"
src=adapter_extension/src
module="$src/hcu_vllm_das/models/hy_v4_flash"
git -C "$repo" archive f23d076 "$src" |tar -xf -
git -C "$repo" diff 2f183ee^ 2f183ee -- "$module/core_moe.py"|git apply --check
git -C "$repo" diff 2f183ee^ 2f183ee -- "$module/core_moe.py"|git apply
for f in deepep1536_phase.py flash_dp_metadata.py packed_ids.py compressed_indexer.py indexpool_scored_prefix.py sparse_backend.py; do
    git -C "$repo" show "2f183ee:$module/$f" > "$module/$f"
done
test ! -e "$module/flash_static.py"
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
