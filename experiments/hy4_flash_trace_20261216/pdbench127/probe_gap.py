"""One-card probes run only between servers after the pdbench controller exits."""
from pathlib import Path
import fcntl
import hashlib
import json
import signal
import subprocess
import sys

import controller as ct

PINS = {
    "compile_pair.py":"37e4e133763f5417b3223918c290a3c89f8421d242e97c3ec0e1b2c9059cc91a",
    "check_pair.py":"675cdf27477eaed8edf3460c1d79b13bfa018d867da8182201e441e78de8d40d",
    "probe_head.py":"c72a7641b82541b6b7eccb676a7a7f7aa12fe17d44182f9860b9245a5ea8236f",
    "dfly_rms_pair.py":"3ca20747f516482b15264f4da2e136e1b6526b2e4954b5854b5f058e5f4ccfac",
}
TASKS = (("gpu", "check_pair.py", "--gpu"),
         ("head","probe_head.py","--gpu-model","/model_copy/Hy4-flash-Channel-INT4-w4a8"))


def validate(folder):
    ct.require(folder.resolve()==folder,'unexpected study directory')
    for name,pin in PINS.items():
        f=folder/name
        ct.require(f.resolve()==f and hashlib.sha256(f.read_bytes()).hexdigest()==pin,name)
    ct.require({f.name for f in folder.glob('*.py')} == PINS.keys(),'unreviewed module')


def launch(folder,cid,task):
    ct.checkpoint()
    ct.wait_free('dfly_'+task[0])
    ct.require(ct.check_config()==cid,'container changed')
    validate(folder)
    out=folder/(task[0]+'.jsonl')
    err=out.with_suffix('.stderr')
    cmd=[ct.DOCKER,'exec','-w',str(folder),'-e','TRITON_CACHE_DIR='+str(folder/'gpu_cc'),
         '-e','HIP_VISIBLE_DEVICES=0','-e','CUDA_VISIBLE_DEVICES=0','-e','ROCR_VISIBLE_DEVICES=0',
         '-e','OMP_NUM_THREADS=1',cid,'timeout','--kill-after=20s','240s','python3','-Bu',*task[1:]]
    ct.checkpoint()
    ct.say('Starting isolated experiment',task[0])
    with out.open('xb') as stream, err.open('xb') as diag:
        ret=subprocess.run(cmd,stdin=subprocess.DEVNULL,stdout=stream,stderr=diag)
    ct.say('Study result',task[0],ret.returncode, 'bytes',out.stat().st_size)
    return ret.returncode


def main():
    ct.require(sys.argv[1:] in (['check'],['run']), 'check | run')
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.checkpoint()
    cid=ct.check_config()
    folder=ct.N/'checks/dfly_op'
    validate(folder)
    ct.require(ct.HERE.resolve()==Path('/root/chenhw5-hy4-20261216'),'wrong lock directory')
    ct.require(all(not (folder/(t[0]+ext)).exists() for t in TASKS for ext in ('.jsonl','.stderr')),
               'existing outputs')
    subprocess.run([ct.DOCKER,'exec',cid,'timeout','--version'],stdout=subprocess.DEVNULL,check=True)
    ct.say('Study source checks passed')
    if sys.argv[1:] == ['check']:
        return
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        phase=ct.N/'segment_pencode_1m/p/status.json'
        ct.require(json.loads(phase.read_text())['phase']=='released','previous server still active')
        results = {t[0]:launch(folder,cid,t) for t in TASKS}
        ct.save(folder/'study.json',codes=results,source=PINS)
        ct.require(not any(results.values()), 'inspect per-probe diagnostics')


if __name__=='__main__':
    main()
