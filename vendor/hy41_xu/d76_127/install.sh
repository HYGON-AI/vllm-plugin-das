#!/usr/bin/env bash
set -euo pipefail
# Install only after the target runtime is idle. The caller must pass the
# d76_native directory from the active Xu v149 core. Existing files are backed up.
root=${1:?usage: install.sh /path/to/d76_native}
base=$(cd "$(dirname "$0")" && pwd)
test -d "$root"
for f in bind76.py pin.py probe.py runtime76.py roc.so lt.so table.json; do test -s "$base/$f"; done
stamp=$(date +%Y%m%d_%H%M%S)
backup="$root/backup_d76_127_$stamp"
mkdir -p "$backup"
for f in bind76.py pin.py probe.py runtime76.py roc.so lt.so table.json; do
  test ! -e "$root/$f" || cp -a "$root/$f" "$backup/$f"
  install -m 0644 "$base/$f" "$root/$f"
done
python3 - <<'PY' "$root"
import hashlib,json,sys
from pathlib import Path
p=Path(sys.argv[1]); files=['runtime76.py','roc.so','lt.so','bind76.py','probe.py']
def sha(x):
 h=hashlib.sha256();
 with x.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''): h.update(b)
 return h.hexdigest()
def digest(o): return hashlib.sha256(json.dumps(o,sort_keys=True,separators=(',',':')).encode()).hexdigest()
pin={}; exec((p/'pin.py').read_text(),pin)
assert pin['TABLE_SHA']==sha(p/'table.json')
assert pin['CODE_SHA']['digest']==digest({n:sha(p/n) for n in files})
t=json.loads((p/'table.json').read_text()); assert len(t['mapping'])==102
print('D76_INSTALL_OK rows=102 table_sha='+pin['TABLE_SHA'])
PY
echo "D76 backup: $backup"
