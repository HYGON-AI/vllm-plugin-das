"""Serial 127 handoff after the measured online tokenizer control."""
import fcntl
import json
import signal
import subprocess
import sys
import time
import controller as ct
from run_candidate import checked_stage, setup

PREV='chenhw5-hy4-online-20261217.service'
CONTROL=ct.N/'segment_pencode_1m'/'p'
PHASE='ready_for_next_experiment'
PLAN=(('segment_pwideencode_256k','p','pwideencode'),('graph_dgraph_256k','d','dgraph'))


def read(path):
    return json.loads(path.read_text())


def transition_data(folder, bucket):
    state=read(folder/'status.json')
    ct.require(state['phase']==PHASE and state['results'][bucket]['complete'],'incomplete reference')
    ct.require(state['results'][bucket]['tier_count']==8,'expected all P tiers')
    ct.require(read(folder/'prompt_activation.json')['verified'],'unverified encoder')
    trace=read(folder/'trace_check/trace_report.json')
    ct.require((trace['n'],trace['role'],trace['bucket'])==(16,'p',bucket),'bad trace')
    ct.require(len(trace['ranks'])==16 and all(ct.Path(x['path']).stat().st_size>0 for x in trace['ranks']),
               'incomplete trace')


def previous_unit():
    return subprocess.check_output(['systemctl','show',PREV,'--property=ActiveState','--value'],
                                   timeout=10,text=True).strip()


def advance():
    while True:
        ct.checkpoint()
        ct.require(previous_unit()=='active','previous unit unavailable')
        if read(CONTROL/'status.json')['phase']==PHASE:
            break
        time.sleep(6)
    transition_data(CONTROL,'1m')
    ct.check_config()
    ct.checkpoint()
    (CONTROL/'NEXT').touch(exist_ok=False)
    ct.say('1m scan complete. Waiting for service shutdown')
    for _ in range(120):
        ct.checkpoint()
        if read(CONTROL/'status.json')['phase']=='released' and previous_unit()=='inactive':
            return
        time.sleep(3)
    raise TimeoutError('shutdown not confirmed')


def probe(action):
    ct.checkpoint()
    path=ct.Path(__file__).with_name('probe_gap.py')
    return subprocess.call([sys.executable,'-Bu',str(path),action],stdin=subprocess.DEVNULL)


def validate():
    ct.check_config()
    ct.checkpoint()
    ct.require(ct.HERE.resolve()==ct.Path('/root/chenhw5-hy4-20261216'),'wrong lock root')
    ct.require(not (CONTROL/'NEXT').exists(),'already transitioned')
    for tag,role,choice in PLAN:
        ct.require(not (ct.N/tag).exists(),'existing trial')
        checked_stage(tag)
        r,options=setup(choice,'256k')
        ct.require(role==r and options['HY4_WIDE_P_GRAPH' if r=='p' else 'HY4_D_GRAPH_TRIAL']=='1',
                   'bad graph variant')
        ref=ct.N/('segment_pencode_256k' if r=='p' else 'base256k')/r
        ct.require(read(ref/'progress.json')['results']['256k']['complete'],'missing reference')
    ct.require(probe('check')==0,'invalid diagnostic stage')
    ct.require(previous_unit()=='active' and read(CONTROL/'status.json')['phase'] in ('pdbench',PHASE),
               'unexpected predecessor')


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    validate()
    if sys.argv[1:]==['check']:
        ct.say('Handoff validation passed')
        return
    ct.require(sys.argv[1:]==['run'],'expected check or run')
    ct.say('Awaiting completed control on 127')
    advance()
    ct.require(probe('run')==0,'inspect operator diagnostics')
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for tag,role,choice in PLAN:
            ct.checkpoint()
            ct.check_config()
            r,options=setup(choice,'256k')
            ct.require(r==role,'unexpected role')
            result=ct.run_role(tag,r,['256k'],options,r=='d')
            ct.require(result['256k']['complete'],'inspect '+tag)
            if r=='p':
                ct.require(read(ct.N/tag/r/'prompt_activation.json')['verified'],'unverified P tokenizer')
                ct.require(read(ct.N/tag/r/'status.json')['phase']=='released','release not confirmed')


if __name__=='__main__':
    main()
