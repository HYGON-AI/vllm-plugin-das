#!/bin/bash
set -eu
cd "$(dirname "$0")"
H=/root/chenhw5-hy4-20261216
N=/model_copy/chenhw5_hy4_night_20261216
ssh pod2c2 "test \$(hostname -s) = pod2c2 && test ! -e '$N/started'"
python3 -B build_controller.py
python3 -B build_stage.py
scp -rq host_samples.py report_internal.py client_env.sh client.sh manifest.py trace_only.py trace.sh stage "pod2c2:$N/"
scp -q controller.py run_candidate.py "pod2c2:$H/"
python3 -B - <<'PY'
import json,hashlib
from pathlib import Path
d={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [Path(x) for x in ('host_samples.py','report_internal.py','client_env.sh','client.sh','manifest.py','trace_only.py','trace.sh')]+list(Path('stage').glob('*.py'))+list(Path('stage/bin').glob('*')) if p.is_file()}
d.update({'ref_tokenizer/'+k:v for k,v in json.loads(Path('tokenizer.json.meta').read_text())['sha256'].items()})
d['repo/inference_bench/pd_single/kit/pdbench.py']='e0d4c7108a9abc2e845373bc30f6d61757b09f08f6d44059ffa292990a14a672'
Path('kit_sources.json').write_text(json.dumps(d,indent=2)+'\n')
PY
scp -q kit_sources.json "pod2c2:$H/kit_sources.json"
ssh pod2c2 "cd '$H' && python3 -Bu controller.py check && systemctl list-timers --all --no-pager|grep chenhw"
