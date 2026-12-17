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

def qualified(name,cid,*,four=False):
    ct.require(re.fullmatch('mls_check_[0-9]{18,20}',name) is not None,'invalid diagnostic')
    folder=ct.N/name
    meta=read(folder/'launch.json')
    ct.require(folder.resolve()==folder and meta['container']==cid,'wrong diagnostic')
    for f in ('tile64.py','probe.py','verify.py','flash_ref.py'):
        digest=hashlib.sha256((ct.HERE/('mls4w' if four else 'mls16')/f).read_bytes()).hexdigest()
        ct.require(digest==meta['hashes'][f]==hashlib.sha256((folder/f).read_bytes()).hexdigest(),
                   'different probe')
    s=read(folder/'passed.json')
    ct.require((folder/'exit.txt').read_text().strip()=='0' and s['case']==('int8_4w' if four else 'tile64')
               and s['ranks']==16 and s['checks']==(400 if four else 64) and s['transport']=='ipc'
               and s['capacity']==(3072 if four else 64) and 0<=s['worst_relative_l2']<.04
               and s['layout'][str(s['capacity'])]['local_bytes']==(4891876352 if four else 126747136) and s['performance_measured'],
               'MLS diagnostics incomplete')
    ct.require('HSA_STATUS_ERROR' not in (folder/'console.log').read_text(errors='replace'),'runtime fault')

def released(d,status):
    if status['phase']!='released':
        return False
    if status['idle16']:
        return True
    from handover import free_cards
    report=d/'handover_recheck.json'
    if not report.is_file() or report.is_symlink():
        return False
    proof=read(report)
    if (proof['prior']!=status['at'] or not proof['idle16'] or
        proof['container']!=ct.check_config() or len(set(proof['audit']))!=2 or
        not dt.datetime.fromisoformat(proof['at'])>dt.datetime.fromisoformat(status['at'])):
        return False
    for filename in proof['audit']:
        audit=ct.HERE/filename
        if audit.resolve()!=audit or audit.parent!=ct.HERE:
            return False
        raw=audit.read_text()
        if not free_cards(raw,raw,raw):
            return False
    return True

def completed(choice,bucket):
    # A repeatability check (e.g. C9) can block submission, but is not a GPU fault.
    # Keep it in the result, never turn a failed check into a pass.
    mode=rc.tag_for(choice,bucket)
    d=ct.N/mode/'p'
    status=read(d/'status.json')
    log=(d/'services/p16/server.log').read_text(errors='replace')
    ct.require(released(d,status) and
               status['results'][bucket]['complete'] and
               status['results'][bucket]['client_exit'] in (0,1),
               'incomplete prior run')
    ct.require(not any(code in log for code in ('HSA_STATUS_ERROR','KERNEL VMFault',
               'Traceback (most recent call last)','EngineDeadError','HIP error:')),
               'prior service fault, operator review required')
    ct.require(read(d/'prompt_activation.json')['verified'] and read(d/'numa_check.json')['verified'],
               'prior activation incomplete')
    raw=read(d.parent/('kit_'+bucket)/'out/p_only/result.json')
    ct.require(raw['role']=='p' and raw['profile']=='hy4-flash-'+bucket and
               raw['repeat']==2 and raw['tiers'] and all(
                   t['completed']==t['num_prompts']==80 and t['runs']==2 and len(t['repeat'])==2
                   for t in raw['tiers']), 'incomplete prior requests')
    ct.say('Prior customer checks retained',mode,status['results'][bucket].get('failures'))

def night_plan():
    completed('ptoff','256k')
    plan=list(PLANS['night'])
    # An unstarted 1M trial can be deferred by the evening handover budget.
    if (ct.N/rc.tag_for('ptmap','1m')).exists():
        completed('ptmap','1m')
    else:
        plan.insert(0,('ptmap','1m'))
    for choice,bucket in plan:
        rc.check_prior(choice,bucket,1)
    return plan

FOUR_PLAN=(('p4map','256k'), ('p4off','1m'), ('p4map','1m'))

def four_plan():
    completed('p4off','256k')
    # Require a real 4-wave launch, including the large-capacity INT8 combine.
    d=ct.N/rc.tag_for('p4off','256k')/'p'
    trace=read(d/'trace_check/trace_report.json')
    ct.require(trace['n']==len(trace['ranks'])==16 and all(
        any('w4a8_mls_decode_4w_kernel<false,' in name and us>0 for name,us in r['top_us'])
        for r in trace['ranks']), 'reference path not observed in all ranks')
    for choice,bucket in FOUR_PLAN:
        ct.require(choice in rc.FOUR,'unqualified selector')
        mode=rc.check_prior(choice,bucket,1)
        role,opts=rc.setup(choice,bucket)
        rc.checked_stage(mode)
        ct.require(role=='p' and opts['DG_W4A8_MLS_DECODE']=='4'
                   and opts['DG_W4A8_MLS_DECODE_BF16']=='0'
                   and bool(opts.get('HY4_FLASH_MAP_SHA256'))==choice.endswith('map')
                   and len(str(ct.N/mode/role/'cc/tmp'/('x'*36)).encode())<=107,
                   'invalid overnight control')
    return list(FOUR_PLAN)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('window', choices=PLANS)
    parser.add_argument('evidence')
    parser.add_argument('--four',action='store_true')
    args=parser.parse_args()
    for sig in (signal.SIGTERM,signal.SIGINT):
        signal.signal(sig,ct.cancel_session)
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ct.require(check_window(args.window,ct.now()),'outside reservation')
        cid=ct.check_config()
        qualified(args.evidence,cid,four=args.four)
        plan=PLANS[args.window]
        if args.four and args.window=='evening':
            completed('ptoff','256k')
            plan=[('p4off','256k')]
        if args.window=='night':
            plan=four_plan() if args.four else night_plan()
            # Only the exact time-based release may be archived.
            resume()
        ct.checkpoint()
        for i,(choice,bucket) in enumerate(plan):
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
            # The final service stays available until an explicit stop or next trial.
            hold=args.window=='night' and i+1==len(plan)
            results=ct.run_role(mode,role,[bucket],opts,hold)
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
