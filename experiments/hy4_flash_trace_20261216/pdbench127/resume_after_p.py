"""One-off recovery for 127 after a preflight failure with no benchmark requests sent."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
import traceback

import controller as ct

unit='chenhw5-hy4-pdbench-20261216.service'


def main_pid():
    return int(subprocess.check_output(['systemctl','show','-p','MainPID','--value',unit],text=True))


def gates():
    ct.check_config()
    ct.checkpoint()
    path=ct.N/'base256k/p'
    lost=json.loads((path/'progress.json').read_text())
    ct.require(not lost['results']['256k']['complete'],'P result already recorded')
    ct.require(json.loads((path/'status.json').read_text())['phase']=='released','initial P still active')
    ct.require('PosixPath' in (path/'256k.log').read_text(),'unknown preflight error')
    ct.require(not (ct.N/'base256k/kit_256k/out').exists(),'unexpected previous measurement')
    ct.require(not (ct.N/'base256k/d').exists(),'D already selected')
    return path


def wait_for_boundary():
    # Only request cancellation from the job controller as it tears down its
    # *completed* P service. It already owns the shutdown; do not signal vLLM.
    owner=json.loads((ct.N/'base1m/p/owner.json').read_text())
    value='Checked wrapper and service p %s %s dry_run False' % (
        owner['wrapper']['pid'],owner['service']['pid'])
    pid=main_pid()
    ct.require(pid>1,'missing controller')
    rec=ct.process(pid)
    ct.require(ct.argv(pid)==['/usr/bin/python3','-Bu',str(ct.HERE/'controller.py'),'run'],
               'controller executable changed')
    ct.say('Waiting for natural P1M teardown on',pid)
    with (ct.HERE/'pdbench.log').open() as f:
        while True:
            ct.checkpoint()
            line=f.readline()
            if not line:
                if not ct.matches(rec):
                    raise RuntimeError('controller exited outside handover')
                time.sleep(1)
                continue
            if value in line:
                break
    gates()
    path=ct.N/'base1m/p'
    state=json.loads((path/'progress.json').read_text())['results']['1m']
    ct.require(state['complete'],'first P1M run did not complete')
    fd=os.pidfd_open(pid)
    try:
        ct.require(main_pid()==pid and ct.matches(rec),'controller changed')
        signal.pidfd_send_signal(fd,signal.SIGTERM)
        ct.say('Requested queue handover after measured P1M and profile')
    finally:
        os.close(fd)
    for _ in range(250):
        ct.checkpoint()
        if not ct.matches(rec): return
        time.sleep(1)
    raise RuntimeError('queue handover did not finish')


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    gates()
    if sys.argv[1:]==['check']:
        ct.say('Checked recovery eligibility',main_pid(),ct.argv(main_pid()))
        return
    ct.require(sys.argv[1:]==['run'],'unknown mode')
    wait_for_boundary()
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        path=gates()
        root=ct.N
        phase=json.loads((root/'base1m/p/status.json').read_text())['phase']
        ct.require(phase=='released','previous service not released')
        archive=path.parent/'p_failed_manifest'
        ct.require(not archive.exists(),'failed stage already archived')
        path.rename(archive)
        results={'base256k_p_failed':json.loads((archive/'progress.json').read_text())['results'],
                 'base1m_p':json.loads((root/'base1m/p/progress.json').read_text())['results']}
        queue=[x for x in ct.QUEUE if x[:2]!=('base1m','p')]
        ct.require([(m,r) for m,r,*_ in queue]==[('base256k','p'),('base256k','d'),('base1m','d')],'changed plan')
        for mode,name,buckets,opts,hold in queue:
            ct.checkpoint()
            key=mode+'_'+name
            try:
                results[key]=ct.run_role(mode,name,buckets,opts,hold)
            except InterruptedError: raise
            except Exception as exc:
                traceback.print_exc()
                results[key]=dict(error=str(exc))
            ct.save(root/'overview.json',completed=results,internal_only=True)


if __name__=='__main__':
    main()
