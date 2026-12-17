"""Launch a separate diagnostic only after the original score, trace and checks."""
import json
from pathlib import Path
import subprocess
import time

import controller as ct


def command(tag,bucket):
    return ['/bin/bash','-c','source "$1" && exec python3 -Iu "$2" run "$3" "$4"',
            'extra_p',str(ct.N/'client_env.sh'),str(Path(__file__).with_name('extend_p.py')),bucket,tag]


def extra_for_previous(path,unit):
    # Only this approved service is running. Its controller is holding until NEXT.
    tag=path.parent.name
    ct.require(tag=='trial_pmapencode_1m' and path==ct.N/tag/'p','unexpected P trial')
    owner=json.loads((path/'owner.json').read_bytes())
    def validate():
        ct.checkpoint()
        ct.require(unit()=='active' and not (path/'NEXT').exists()
                   and json.loads((path/'status.json').read_bytes())['phase']=='ready_for_next_experiment'
                   and all(ct.matches(owner[x]) for x in ('wrapper','service')),
                   'P endpoint is no longer reserved')
    validate()
    ct.require(ct.is_ready(ct.URL['p']),'P unavailable')
    ct.say('Separate extended high-concurrency measurements',tag)
    with (path/'extra_p.log').open('xb') as output:
        proc=subprocess.Popen(command(tag,'1m'),stdin=subprocess.DEVNULL,stdout=output,
                              stderr=subprocess.STDOUT,cwd=ct.N,start_new_session=True)
        try:
            deadline=time.monotonic()+2400
            while proc.poll() is None:
                validate()
                ct.require(time.monotonic()<deadline,'inspect stalled extended P measurement')
                time.sleep(3)
        finally:
            ct.terminate_client(proc)
    ct.say('Extended measurement exit',proc.returncode)
    validate()
    ct.require(proc.returncode==0 and (path/'extra_p/extended.json').is_file(),
               'inspect diagnostic client before changing P')
