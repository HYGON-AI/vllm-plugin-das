"""Dec 17 noon reservation. Calibrate Flash 256K single P, then test the static map."""
import fcntl
import hashlib
import json
import signal
import sys

import controller as ct
import noon_p
import run_candidate as rc

BUCKET = '256k'
RECORD = 'trial_precord_256k'
APPLY = 'trial_pmap_256k'


def read(path):
    return json.loads(path.read_bytes())


def checked_record():
    ct.require(ct.HOST == 'pod2c2' and str(ct.HERE) == '/root/chenhw5-hy4-20261216',
               'wrong host or session')
    ct.require(noon_p.identity(ct.STOP) == noon_p.OLD_STOP and not (ct.N/noon_p.ARCHIVE).exists(),
               'stop changed')
    ct.check_config()
    ref = read(ct.N/'fix_pfix_256k/p/progress.json')['results'][BUCKET]
    ct.require(ref['complete'] and ref['tier_count'] == 8, 'missing reference')
    for name, tag in [('precord', RECORD), ('pmap', APPLY)]:
        ct.require(rc.check_prior(name, BUCKET, 1) == tag and rc.checked_stage(tag) == ct.N/'r0_stage',
                   'wrong stage')
    for c in (4, 8):
        data = ct.N/'prep/256k/datasets'/f'dataset_hy4flash_256k_prefix95_ponly100_c{c}_r3.jsonl'
        ct.require(data.is_file() and data.stat().st_size > 0, 'missing calibration sample')
    role, opts = rc.setup('precord', BUCKET)
    ct.require(role == 'p' and opts.get('HY4_FLASH_MAP_MODE') == 'record'
               and opts.get('HY4_P_STORAGE_FIX') == '1'
               and opts.get('HY4_FLASH_MAP_SOURCE') == str(ct.N/RECORD/'p/routes'),
               'bad P calibration configuration')
    return opts


def checked_apply(reference):
    ct.checkpoint()
    ct.check_config()
    rec = ct.N/RECORD/'p'
    ct.require(read(rec/'status.json')['phase'] == 'released', 'recording instance still live')
    ev = read(rec/'calibration_only/evidence.json')
    plan = ev['plan']
    measured = ev['sample']
    ct.require(ev['calibration_only'] and ev['role'] == plan['role'] == 'p' and ev['bucket'] == BUCKET
               and measured['requests'] == 80 and measured['concurrency'] == 8 and measured['length'] == 1
               and measured['file'] == 'dataset_hy4flash_256k_prefix95_ponly100_c8_r3.jsonl',
               'calibration scope')
    data = ct.N/'prep/256k/datasets'/measured['file']
    ct.require(hashlib.sha256(data.read_bytes()).hexdigest() == measured['sha256'], 'sample changed')
    ct.require(0 < plan['changed_layers'] <= 41 and plan['routes'] > 0
               and 1 <= plan['proposed_weighted_max_over_mean_estimate'] <= plan['identity_weighted_max_over_mean'],
               'no candidate placement')
    ct.require(rc.check_prior('pmap', BUCKET, 1) == APPLY, 'unexpected map trial')
    role, opts = rc.setup('pmap', BUCKET)
    expected = dict(reference, HY4_FLASH_MAP_MODE='apply', HY4_FLASH_MAP_SHA256=plan['sha256'])
    ct.require(role == 'p' and opts == expected, 'unintended change')
    ct.say('R0 verified. Estimated load only', plan)
    return opts


def main():
    signal.signal(signal.SIGTERM, ct.cancel_session)
    signal.signal(signal.SIGINT, ct.cancel_session)
    ct.require(sys.argv[1:] in (['check'], ['run']), 'expected check or run')
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        opts = checked_record()
        if sys.argv[1:] == ['check']:
            ct.say('Verified R0 preflight without accelerator access', RECORD, APPLY)
            return
        noon_p.retire_old_marker()
        ct.say('Noon P reservation. Wait for all 16 cards before each launch.')
        ct.run_role(RECORD, 'p', [BUCKET], opts, False)
        ct.run_role(APPLY, 'p', [BUCKET], checked_apply(opts), True)


if __name__ == '__main__':
    main()
