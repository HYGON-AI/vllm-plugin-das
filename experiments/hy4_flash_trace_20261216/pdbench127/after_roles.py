"""Wait for the final baseline to finish, then run fresh 256K repair and 1M frontend trials."""
import fcntl
import json
from pathlib import Path
import signal
import subprocess
import sys
import time

import controller as ct
from run_candidate import checked_stage, setup

SERVICE='chenhw5-hy4-pdbench-recover-20261217.service'
PHASES=[('fix_pfix_256k','pfix','256k'),('segment_psegment_1m','psegment','1m'),
        ('segment_psegment_256k','psegment','256k')]


def active():
    return subprocess.run(['systemctl','is-active','--quiet',SERVICE],timeout=10).returncode==0


def wait_held():
    path=ct.N/'base1m/d'
    while True:
        ct.checkpoint()
        if not active():
            raise RuntimeError('Main runner ended before its final hold. Check logs.')
        status=path/'status.json'
        if status.is_file() and json.loads(status.read_text())['phase']=='ready_for_next_experiment':
            data=json.loads((path/'progress.json').read_text())['results']['1m']
            ct.require(data['complete'],'D 1M missing result')
            ct.require((path.parent/'kit_1m/out/d_only/result.json').is_file(),'D 1M result missing')
            ct.checkpoint()
            with (path/'NEXT').open('x') as f:
                f.write('Proceed to next experiment after the completed role\n')
            ct.say('Handing off completed D 1M to new cold P')
            break
        time.sleep(20)
    for _ in range(100):
        ct.checkpoint()
        if not active():
            ct.require(json.loads(status.read_text())['phase']=='released','D 1M still active')
            return
        time.sleep(3)
    raise RuntimeError('Previous release not completed')


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.checkpoint()
    ct.check_config()
    ct.require(Path(ct.HERE).resolve()==Path('/root/chenhw5-hy4-20261216'),'wrong lock root')
    ct.require('KERNEL VMFault' in (ct.N/'base256k/p/services/p16/server.log').read_text(errors='ignore'),
               'Unrecognized P failure')
    for tag, choice, bucket in PHASES:
        checked_stage(tag)
        role, options=setup(choice,bucket)
        ct.require(role=='p' and options.get('HY4_P_STORAGE_FIX')=='1' and not (ct.N/tag).exists(),tag)
    ct.say('Prepared post-baseline trials',PHASES)
    if sys.argv[1:]==['check']: return
    ct.require(sys.argv[1:]==['run'],'invalid command')
    wait_held()
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,(tag,choice,bucket) in enumerate(PHASES):
            ct.checkpoint()
            role,options=setup(choice,bucket)
            if choice=='psegment':
                source='fix_pfix_256k' if bucket=='256k' else 'base1m'
                ct.require((ct.N/source/('kit_'+bucket)/'out/p_only/result.json').is_file(),'missing reference')
            result=ct.run_role(tag,role,[bucket],options,i==len(PHASES)-1)
            ct.require(result[bucket]['complete'],'missing result '+tag)
            if choice=='psegment':
                receipt=ct.N/tag/'p/segment_activation.json'
                ct.require(json.loads(receipt.read_text())['verified'],'no segment activation')


if __name__=='__main__':
    main()
