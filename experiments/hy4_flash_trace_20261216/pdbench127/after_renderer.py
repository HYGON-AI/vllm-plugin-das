"""Hand over the inactive-template control to verified online tokenizer trials."""
import fcntl
import json
import signal
import subprocess
import sys
import time
import controller as ct
from run_candidate import checked_stage, setup

PREVIOUS='chenhw5-hy4-after-roles-20261217.service'


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.checkpoint()
    ct.check_config()
    ct.require(ct.HERE.resolve()==ct.Path('/root/chenhw5-hy4-20261216'),'wrong lock root')
    for b in ('256k','1m'):
        ct.require(not (ct.N/('segment_pencode_'+b)).exists(),'already started')
        role,opts=setup('pencode',b)
        ct.require(role=='p' and opts['HY4_PARALLEL_PROMPT']=='1' and opts['HY4_P_STORAGE_FIX']=='1','bad trial')
        checked_stage('segment_pencode_'+b)
    if sys.argv[1:]==['check']:
        ct.say('Online prompt trials validated')
        return
    ct.require(sys.argv[1:]==['run'],'expected check or run')
    ct.say('Waiting for the current psegment 1m control to complete on 127')
    while True:
        ct.checkpoint()
        state=subprocess.check_output(['systemctl','show',PREVIOUS,'--property=ActiveState','--value'],
                                      text=True,timeout=8).strip()
        if state in ('failed','inactive'):
            break
        ct.require(state in ('active','deactivating','activating'),'missing predecessor')
        time.sleep(8)
    ct.checkpoint()
    ref=ct.N/'segment_psegment_1m/p'
    ct.require(json.loads((ref/'segment_activation.json').read_text())['verified'] is False,
               'Unexpected template path, inspect results')
    ct.require(json.loads((ref/'status.json').read_text())['phase']=='released','not released')
    ct.require(json.loads((ref/'progress.json').read_text())['results']['1m']['complete'],'missing control')
    ct.require(not (ct.N/'segment_psegment_256k').exists(),'second service was launched')
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for b in ('256k','1m'):
            ct.checkpoint()
            prior='fix_pfix_256k' if b=='256k' else 'segment_psegment_1m'
            ct.require((ct.N/prior/('kit_'+b)/'out/p_only/result.json').is_file(),'missing reference')
            role,opts=setup('pencode',b)
            tag='segment_pencode_'+b
            r=ct.run_role(tag,role,[b],opts,b=='1m')
            ct.require(r[b]['complete'],'incomplete '+b)
            ct.require(json.loads((ct.N/tag/role/'prompt_activation.json').read_text())['verified'],
                       'Prompt validation did not run')


if __name__=='__main__':
    main()
