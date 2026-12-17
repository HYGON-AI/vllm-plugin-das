"""One approved daytime P optimization, valid only on the Dec 17 reservation."""
import datetime as dt
import fcntl
import json
from pathlib import Path
import signal
import stat
import sys

import controller as ct
from run_candidate import check_prior, checked_stage, setup

START=dt.datetime(2026,12,17,12,0,tzinfo=ct.TZ)
# Only retire the empty marker written during the recorded 10:20 release.
OLD_STOP=(136480892,1797473992448981952,0)
ARCHIVE='STOP_20261217_1020'
CHOICE='pwideencode'
BUCKET='256k'


def identity(file):
    info=file.lstat()
    ct.require(stat.S_ISREG(info.st_mode) and info.st_nlink==1,'invalid stop file')
    return info.st_ino,info.st_mtime_ns,info.st_size


def preflight():
    ct.require(ct.HOST=='pod2c2' and ct.HERE==Path('/root/chenhw5-hy4-20261216'),'wrong host or lock')
    ct.require(identity(ct.STOP)==OLD_STOP and not (ct.N/ARCHIVE).exists(),'stop changed')
    ct.check_config()
    previous=ct.N/'segment_pencode_256k'/'p'
    scores=json.loads((previous/'progress.json').read_text())
    ct.require(scores['results'][BUCKET]['complete'] and
               json.loads((previous/'prompt_activation.json').read_text())['verified'],'unverified control')
    tag=check_prior(CHOICE,BUCKET,2)
    checked_stage(tag)
    role,opts=setup(CHOICE,BUCKET)
    ct.require(role=='p' and tag=='segment_pwideencode_256k_r2' and
               all(opts.get(name)=='1' for name in ('HY4_PARALLEL_PROMPT','HY4_P_STORAGE_FIX','HY4_WIDE_P_GRAPH'))
               and not any(k.startswith('HY4_D_') for k in opts),'unexpected trial')
    return tag,opts


def retire_old_marker():
    now=ct.now()
    ct.require(not ct.cancel and now.date()==START.date() and now>=START,'outside the approved start')
    ct.require(identity(ct.STOP)==OLD_STOP,'new stop request')
    archived=ct.N/ARCHIVE
    ct.require(not archived.exists(),'already started')
    ct.STOP.rename(archived)
    if identity(archived)!=OLD_STOP:
        ct.STOP.touch(exist_ok=True)
        raise InterruptedError('new stop while transitioning')
    ct.checkpoint()


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.require(sys.argv[1:] in (['check'],['run']),'expected check or run')
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        tag,options=preflight()
        if sys.argv[1:]==['check']:
            ct.say('Configuration only. No accelerator inspection or service launch.',tag)
            return
        retire_old_marker()
        ct.say('P-only window open. Check all 16 cards, never displace other workloads.')
        ct.run_role(tag,'p',[BUCKET],options,True)


if __name__=='__main__':
    main()
