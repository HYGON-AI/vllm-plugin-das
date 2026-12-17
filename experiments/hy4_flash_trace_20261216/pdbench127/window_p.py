"""Sequential customer P runs on the one reserved pod2c2, Dec 17/18 only."""
import argparse
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal

import controller as ct
import run_candidate as rc

MARK=b'chenhw5-hy4-reservation-end-20261217-2152\n'
START=dt.datetime(2026,12,17,19,54,tzinfo=ct.TZ)
END=dt.datetime(2026,12,17,21,52,tzinfo=ct.TZ)
REOPEN=dt.datetime(2026,12,18,0,30,tzinfo=ct.TZ)
# Bound unattended launches. A later manual stop request is respected via STOP.
LIMIT=dt.datetime(2026,12,18,7,45,tzinfo=ct.TZ)
PLANS={'evening': [('ptoff','256k'),('ptmap','1m')],
       'night': [('ptoff','1m'),('ptmap','256k')]}
def read(f):
    return json.loads(f.read_bytes())

def check_window(window,t):
    return START<=t<END if window=='evening' else window=='night' and REOPEN<=t<LIMIT

def resume():
    stamp = ct.STOP
    ct.require(check_window('night',ct.now()),'outside night shift')
    # Never clear a manual stop, a symlink, or a stale or updated marker.
    ino = stamp.lstat()
    ct.require(stamp.is_file() and not stamp.is_symlink() and ino.st_nlink==1 and
               stamp.read_bytes()==MARK and END.timestamp()<=ino.st_mtime<END.timestamp()+180,
               'expected the end-of-window marker only')
    os.link(stamp,ct.N/'STOP_20261217_2152',follow_symlinks=False)
    ct.require(stamp.lstat().st_ino==ino.st_ino and stamp.read_bytes()==MARK,'stop changed')
    stamp.unlink()

def qualified(name,cid):
    ct.require(re.fullmatch('mls_check_[0-9]{18,20}',name) is not None,'invalid diagnostic')
    folder=ct.N/name
    meta=read(folder/'launch.json')
    ct.require(folder.resolve()==folder and meta['container']==cid,'wrong diagnostic')
    for f in ('tile64.py','probe.py','verify.py','flash_ref.py'):
        digest=hashlib.sha256((ct.HERE/'mls16'/f).read_bytes()).hexdigest()
        ct.require(digest==meta['hashes'][f]==hashlib.sha256((folder/f).read_bytes()).hexdigest(),
                   'different probe')
    s=read(folder/'passed.json')
    ct.require((folder/'exit.txt').read_text().strip()=='0' and s['case']=='tile64'
               and s['ranks']==16 and s['checks']==64 and s['transport']=='ipc'
               and s['capacity']==64 and 0<=s['worst_relative_l2']<.04
               and s['layout']['64']['local_bytes']==126747136 and s['performance_measured'],
               'tile64 diagnostics incomplete')
    ct.require('HSA_STATUS_ERROR' not in (folder/'console.log').read_text(errors='replace'),'runtime fault')

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('window', choices=PLANS)
    parser.add_argument('evidence')
    args=parser.parse_args()
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,ct.cancel_session)
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ct.require(check_window(args.window,ct.now()),'outside reservation')
        cid=ct.check_config()
        qualified(args.evidence,cid)
        if args.window=='night':
            # Only the exact time-based release may be archived.
            resume()
        ct.checkpoint()
        for choice,bucket in PLANS[args.window]:
            ct.checkpoint()
            ct.require(check_window(args.window,ct.now()),'outside reservation')
            if args.window=='evening':
                if END-ct.now()<dt.timedelta(minutes={'1m':50,'256k':31}[bucket]):
                    ct.say('Insufficient time before handover',choice,bucket)
                    break
                ct.require(ct.run('systemctl','is-active','chenhw5-hy4-end-1217.timer').strip()=='active',
                           'missing release timer')
            mode=rc.check_prior(choice,bucket,1)
            role,opts=rc.setup(choice,bucket)
            rc.checked_stage(mode)
            ct.require(role=='p' and opts.get('HY4_P_N1')=='1' and opts.get('HY4_PARALLEL_PROMPT')=='1',
                       'unrecognized trial')
            path=ct.N/mode/role
            ct.require(len(str(path/'cc/tmp'/('x'*36)).encode())<=107,'socket path too long')
            results=ct.run_role(mode,role,[bucket],opts,False)
            status=read(path/'status.json')
            ct.require(status['phase']=='released' and status['idle16'],'check handover')
            ct.require(results[bucket]['complete'] and results[bucket]['client_exit'] in (0,1),
                       'missing or failed client, review')
            ct.require(read(path/'prompt_activation.json')['verified'] and read(path/'numa_check.json')['verified'],
                       'missing activation')
            trace=read(path/'trace_check/trace_report.json')
            ct.require((trace['n'],trace['role'],trace['bucket'])==(16,role,bucket)
                       and len(trace['ranks'])==16 and all(Path(r['path']).stat().st_size>0
                       for r in trace['ranks']),'check trace')
            ct.say('Preserved all client checks, including any failures',mode,results[bucket]['failures'])

if __name__=='__main__':
    main()
