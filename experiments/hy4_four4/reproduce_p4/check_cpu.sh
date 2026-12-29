#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
t=$(cd "$(dirname "$0")" && pwd -P)
cd "$t/../../.."
export PYTHONDONTWRITEBYTECODE=1
scratch=$(mktemp -d)
echo "Offline output: $scratch"
variants=$(python3 -B "$t/prepare.py" --list-variants)
for profile in $variants; do
    python3 -B "$t/prepare.py" "$scratch/$profile" --source-only --variant "$profile"
done
python3 -B "$t/resident/build.py" "$scratch/kernels"
python3 -B "$t/resident/build_headmajor.py" "$scratch/head"
python3 -B "$t/resident/test_headmajor.py"
( cd "$t/topk"; python3 -B -m unittest -q test_single.py test_reproduce.py )
( cd "$t/mqa"; python3 -B -m unittest -q test_mqa.py test_scratch.py )
( cd "$t/head"; python3 -B -m unittest -q test_stage )
( cd "$t/routing"; python3 -B -m unittest -q test_router28.py )
python3 -B "$t/test_triton29_cpu.py"
python3 -B "$t/test_gate29_cpu.py"
python3 -B "$t/test_host_cpu.py"
( cd "$t/triton"; python3 -S -B -m unittest -q test_warm29_cpu.py )
python3 -B "$t/test_swa30_cpu.py"
cmp "$scratch/gate30serial/hcu_vllm_das/models/hy_v4_flash/attention.py" \
    "$scratch/gate30equal/hcu_vllm_das/models/hy_v4_flash/attention.py"
python3 -B "$t/test_gate30_cpu.py" "$scratch/gate30equal"
python3 -B "$t/test_gate30_cpu.py" "$scratch/gate30host"
python3 -B - "$scratch" "$t" <<'PYTEST'
from pathlib import Path
import json, sys, hashlib
scratch, tools = map(Path, sys.argv[1:])
def files(variant):
    root=scratch/variant
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*.py")}
host=files('ep4host')
sys.path.insert(0, str(tools))
import serve
import runpy
from prepare import OVERLAYS
for name, overlays in OVERLAYS.items():
    script = "warm52.py" if "async50" in overlays else "warm29.py"
    compiler = runpy.run_path(str(tools/"triton"/script))
    for module, allowed in compiler["PINS"].items():
        source = scratch/name/compiler["MODEL"]/(module+".py")
        assert serve.sha(source) in allowed, (name, module, script)
delta=json.loads((tools/'overlays/async50.json').read_text())
assert files('ep4async')=={**host,**delta}
assert len(delta)==6
extra=json.loads((tools/'overlays/async_shared.json').read_text())
assert files('ep4asyncshare')=={**host,**delta,**extra}
assert files('mix81')==files('mix89')==files('ep4asyncshare')
import csv
def table(name):
    with (tools/'data'/name).open() as f: rows=list(csv.reader(f))[1:]
    data={tuple(r[:-1]):r[-1] for r in rows}
    assert len(data)==len(rows)
    return data
base_csv=table('value_async.csv')
first=table('qv81.csv')
second=table('qv89.csv')
assert base_csv.items()<=first.items() and len(first)-len(base_csv)==23
assert first.keys()==second.keys()
changes=[k for k in first if first[k]!=second[k]]
assert len(changes)==8 and all(k[0]=='T' and k[4]=='64' and second[k] in ('24268','24310') for k in changes)

assert len(extra)==5
s=json.loads((tools/'service.json').read_text())
argv=s['argv']
serve.configure_async(argv,s['env'])
assert s['env']['HY4_ASYNC37']=='1' and '--async-scheduling' in argv
assert argv[argv.index('--scheduler-cls')+1].endswith('.HY4PackedSchedulerAsync')
assert argv[argv.index('--max-num-seqs')+1]=='20' and argv.count('40800')==2
assert serve.sha(tools/'data/value_async.csv')=='c17ac99a8ee7dae069f8dab55d0d70a545777da89e3d468c75bbd73f3cfdfa9b'

sharing=json.loads((tools/'overlays/shared.json').read_text())
assert files('ep4share')=={**host,**sharing}
assert {Path(k).name for k in sharing if host.get(k)!=sharing[k]}=={'sparse_backend.py','dsa_shared.py'}
expected=files('gate30equal')
delta=json.loads((tools/'overlays/ep4_host.json').read_text())
assert len(delta)==2 and all(expected[k]!=v for k,v in delta.items())
assert files('gate30host')=={**expected,**delta}
PYTEST
for profile in skip29 combo29 joint29 peak29 swa30; do
    python3 -B "$t/skip_meta/test_gate.py" "$scratch/$profile"
done
python3 -B "$t/serve.py" --help >/dev/null
python3 -B "$t/client/client.py" --help >/dev/null
python3 -B "$t/client/test_repeat.py"
( cd "$t"; python3 -B -m unittest -q test_audit_int8 test_audit_alloc test_audit_stalls )
python3 -B "$t/client/results.py" --help >/dev/null
bash -n "$t/client/make_data.sh"
bash -n "$t/build.sh"
printf 'Offline source and unit checks passed. Outputs retained at %s\n' "$scratch"
