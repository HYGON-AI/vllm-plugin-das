"""127 only. Measure one P change at a time under the same original client."""
import fcntl
import json
import signal
import subprocess
import sys
import time
import controller as ct
import run_candidate as rc

PREV='chenhw5-hy4-p-r0-1m-20261217.service'
CONTROL=ct.N/'trial_pmapencode_1m/p'
PHASE='ready_for_next_experiment'
# Separate cold instances, unchanged original customer protocol and 8-thread tokenizer.
PLAN=(('pn1encode','256k',1,'HY4_P_N1'),
      ('pwideencode','256k',2,'HY4_WIDE_P_GRAPH'),
      ('pcompactencode','1m',1,'HY4_COMPACT_TRIAL'))


def read(file):
    return json.loads(file.read_bytes())


def unit():
    return subprocess.check_output(['systemctl','show',PREV,'-p','ActiveState','--value'],
                                   timeout=10,text=True).strip()


def verify_results(path,bucket,require_trace=True):
    result=read(path/'progress.json')['results'][bucket]
    ct.require(result['complete'] and result['tier_count']==8,'incomplete P scan')
    ct.require(read(path/'prompt_activation.json')['verified'],'missing online token verification')
    if require_trace:
        tr=read(path/'trace_check/trace_report.json')
        ct.require((tr['n'],tr['role'],tr['bucket'])==(16,'p',bucket) and len(tr['ranks'])==16
                   and all(ct.Path(r['path']).stat().st_size>0 for r in tr['ranks']),
                   'missing diagnostic trace')


def checked(choice,bucket,attempt,switch):
    ct.checkpoint()
    ct.check_config()
    tag=rc.check_prior(choice,bucket,attempt)
    rc.checked_stage(tag)
    ref=ct.N/('segment_pencode_'+bucket)/'p'
    verify_results(ref,bucket,False)
    role,opts=rc.setup(choice,bucket)
    control=read(ref/'progress.json')['options']
    ct.require(rc.setup('pencode',bucket)==('p',control),'control has changed')
    # Only change the isolated source directory and the feature under test.
    expected=dict(control,PYTHONPATH=opts['PYTHONPATH'])
    expected[switch]='1'
    if choice=='pcompactencode':
        expected['HCU_HY4_FLASH_P_MQA']='compact'
    ct.require(role=='p' and opts==expected,'unexpected change outside the P trial')
    return tag,opts


def advance():
    while True:
        ct.checkpoint()
        ct.require(unit()=='active','previous controller gone')
        if read(CONTROL/'status.json')['phase']==PHASE:
            break
        time.sleep(5)
    verify_results(CONTROL,'1m')
    from extra_driver import extra_for_previous
    extra_for_previous(CONTROL,unit)
    checked(*PLAN[0])
    ct.checkpoint()
    (CONTROL/'NEXT').touch(exist_ok=False)
    ct.say('Verified P1M result and trace. Waiting for owned P service shutdown')
    for _ in range(100):
        ct.checkpoint()
        state=unit()
        if read(CONTROL/'status.json')['phase']=='released' and state=='inactive':
            return
        ct.require(state!='failed','predecessor shutdown failed')
        time.sleep(3)
    raise TimeoutError('P service shutdown not confirmed')


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.require(sys.argv[1:] in (['check'],['run']),'expected check or run')
    ct.require(unit()=='active' and not (CONTROL/'NEXT').exists() and
               read(CONTROL/'status.json')['phase'] in ('starting','pdbench',PHASE),
               'invalid P predecessor')
    for trial in PLAN:
        ct.say('Verified isolated P configuration',checked(*trial)[0])
    if sys.argv[1:]==['check']:
        return
    advance()
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i,trial in enumerate(PLAN):
            tag,options=checked(*trial)
            bucket=trial[1]
            ct.checkpoint()
            path=ct.N/tag/'p'
            result=ct.run_role(tag,'p',[bucket],options,i==len(PLAN)-1)
            ct.require(result[bucket]['complete'],'review failed scan')
            verify_results(path,bucket)
            if trial[0]=='pn1encode':
                ct.require(read(path/'numa_check.json')['verified'],'review affinity proof')
            ct.require(read(path/'status.json')['phase']=='released','release not verified')


if __name__=='__main__':
    main()
