"""Same P-only reservation, pin and verify the newly installed system wheel."""
import fcntl, json, signal, subprocess, sys
import controller as ct
import run_candidate as rc
from after_map import verify_results
MODE='fix_pmlsencode_256k'
OLD=ct.N/'segment_pn1encode_256k'/'p'
NEW='2.1.0+dtk2610.torch2130.2612161609.gef0832'
if __name__=='__main__':
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, ct.cancel_session)
    ct.checkpoint()
    cid=ct.check_config()
    ct.require(len(str(ct.N/MODE/"p/cc/tmp"/("x"*36)).encode())<=107, "ZMQ IPC path too long")
    with (ct.HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        role,opts=rc.setup('pmlsencode','256k')
        reference=dict(opts, PYTHONPATH=opts['PYTHONPATH'].replace('p_n1_ef0832','p_n1_f610f2e2'))
        ct.require((role,reference)==('p',json.loads((OLD/'progress.json').read_bytes())['options']),'control differs')
        verify_results(OLD,'256k')
        ct.require(json.loads((OLD/'status.json').read_bytes())['phase']=='released','old service not released')
        ct.require(not (ct.N/MODE).exists(),'duplicate experiment')
        v=subprocess.check_output([ct.DOCKER,'exec',cid,'python3','-c',
          'import importlib.metadata as m;print(m.version("deepgemm"))'],text=True,timeout=40).strip()
        ct.require(v==NEW,'wrong installed wheel')
        ct.say('Confirmed DeepGEMM',v)
        ct.run_role(MODE,role,['256k'],opts,True)
