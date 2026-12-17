"""127 P: sample the larger profile, verify it, then isolate EPLB with online encoding."""
import fcntl
import json
import signal
import sys
import controller as ct
import run_candidate as rc

BASE = ct.N/'segment_pencode_1m/p'
LAST = ct.N/'trial_pmap_256k/p'
REC = 'trial_precord_1m'
MAP = 'trial_pmapencode_1m'


def read(path):
    return json.loads(path.read_bytes())


def prepare():
    ct.check_config()
    ct.checkpoint()
    ref = read(BASE/'progress.json')
    ct.require(ref['results']['1m']['complete'] and ref['results']['1m']['tier_count'] == 8
               and read(BASE/'prompt_activation.json')['verified'], 'invalid P1M reference')
    ct.require(rc.setup('pencode','1m') == ('p', ref['options']), 'P1M control configuration changed')
    for choice,tag in (('precord',REC), ('pmapencode',MAP)):
        ct.require(rc.check_prior(choice,'1m',1) == tag and rc.checked_stage(tag) == ct.N/'r0_stage',
                   'invalid calibration or replay')
    for c in (4,8):
        path = ct.N/'prep/1m/datasets'/f'dataset_hy4flash_1m_prefix94_ponly100_c{c}_r3.jsonl'
        ct.require(path.is_file() and path.stat().st_size > 0, 'missing P1M calibration data')
    role,options = rc.setup('precord','1m')
    ct.require(role=='p' and options['HY4_FLASH_MAP_MODE']=='record', 'invalid calibration')
    return options,ref['options']


def main():
    signal.signal(signal.SIGTERM,ct.cancel_session)
    signal.signal(signal.SIGINT,ct.cancel_session)
    ct.require(sys.argv[1:] in (['check'],['run']), 'expected check or run')
    opts,base = prepare()
    if sys.argv[1:] == ['check']:
        ct.say('P1M configuration validated without occupying any accelerators.')
        return
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        last = read(LAST/'status.json')
        ct.require(last['phase']=='released' and last['results']['256k']['complete'],
                   '256K EPLB trial not complete')
        ct.checkpoint()
        ct.run_role(REC,'p',['1m'],opts,False)
        ct.checkpoint()
        path=ct.N/REC/'p'
        ev=read(path/'calibration_only/evidence.json')
        ct.require(read(path/'status.json')['phase']=='released' and ev['sample']['requests']==80
                   and ev['sample']['concurrency']==8 and ev['sample']['file'].endswith('_c8_r3.jsonl')
                   and ev['plan']['estimated_peak_sum_reduction']>=0, 'missing calibration')
        role,env = rc.setup('pmapencode','1m')
        expected = dict(base, PYTHONPATH=opts['PYTHONPATH'], HY4_FLASH_MAP_MODE='apply',
                        HY4_FLASH_MAP_SOURCE=str(path/'routes'), HY4_FLASH_MAP_SHA256=ev['plan']['sha256'])
        ct.require(role=='p' and env==expected, 'unexpected secondary optimization')
        ct.say('P1M calibration complete. Applying map', ev['plan']['sha256'])
        ct.run_role(MAP,'p',['1m'],env,True)


if __name__ == '__main__':
    main()
