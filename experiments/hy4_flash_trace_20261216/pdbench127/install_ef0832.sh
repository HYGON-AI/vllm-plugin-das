#!/bin/bash
# Run on the idle pod2c2 benchmark host only, from the pinned bench directory.
set -euo pipefail
test "$(hostname -s)" = pod2c2
test ! -f /model_copy/chenhw5_hy4_night_20261216/STOP
exec 8>kit.lock
flock -n 8
cid=$(python3 -B -c 'import controller as ct; print(ct.check_config())')
test "$cid" = 8340d2234a8f6aab48665ac9dc53020e946117bb47e9b21a21ff248e176461df
docker exec -i "$cid" bash -se <<'INSIDE'
set -eu
cd /model_copy/chenhw5_hy4_night_20261216/wheel_ef0832
echo "d3c850e4e6b12755935a3a6fe57646d0ca850ce05cd74f91017760d210641d20  $(ls deepgemm*ef0832*.whl)" | sha256sum -c -
python3 -m pip install --force-reinstall --no-cache-dir --no-deps --no-index ./deepgemm*ef0832*.whl
python3 -B - <<'PY'
import torch,deepgemm.mega as mm
import importlib.metadata as m
print(torch.__version__,m.version("deepgemm"),mm.__file__)
assert m.version('deepgemm').endswith('2612161609.gef0832')
assert mm.__file__.startswith('/usr/local/lib/python3.12/site-packages/deepgemm/mega/')
PY
INSIDE
