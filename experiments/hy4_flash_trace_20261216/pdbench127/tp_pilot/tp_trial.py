"""Start the first TP-only group after a clean handover on pod2c2. Hold for review."""
import sys, hashlib, socket, os, json, time, re, subprocess, fcntl
from pathlib import Path
import signal
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from tp_server import make, BASE
ctl=Path('/root/chenhw5-hy4-20261216/benchidx')
sys.path.insert(0,str(ctl))
import controller as ct

def filehash(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def assert_free(ports):
    for port in ports:
        with socket.socket() as s:s.bind(('127.0.0.1',port))

def run(t,q,trial,start):
    tag=f'tp{t}_q{q}_v{trial}'
    root=BASE/tag
    worker=root/'gpu0'
    flags,argv=make(worker,t,0,q)
    prog=BASE/'tpcheck18/tp_server.py'
    cid=ct.docker_id(ct.CID_NAME)
    assert ct.HOST=='pod2c2' and ct.N==BASE and cid.startswith('8340d2234a8f') and ct.DOCKER=='/usr/bin/docker'
    assert filehash(prog)==filehash(here/'tp_server.py')
    assert (Path(flags['PYTHONPATH'].split(':')[0])/'hcu_vllm_das').is_dir()
    assert not (BASE/'STOP').exists() and not root.exists()
    assert_free((31000,31100,31200))
    print(tag,flags['HIP_VISIBLE_DEVICES'],argv[2],flush=True)
    if not start:return
    with (ctl/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        for i in range(2):
            assert ct.scan('tp_pilot_'+tag)[0] and not (BASE/'STOP').exists()
            if i==0:time.sleep(3)
        root.mkdir(mode=0o700)
        (root/'owner').write_text(filehash(prog))
        ct.save(root/'status.json',phase='starting',cards=t,tag=tag)
        server=subprocess.Popen([ct.DOCKER,'exec',cid,'python3','-Bu',str(prog),'serve',tag,str(t),str(q),'0'],
                                stdout=(root/'wrapper.log').open('xb'),stderr=subprocess.STDOUT)
        def check():
            if ct.cancel or (BASE/'STOP').exists() or (root/'STOP').exists():raise InterruptedError('stop requested')
            if server.poll() is not None:raise RuntimeError('server exit '+str(server.returncode))
        try:
            deadline=time.monotonic()+1500
            while time.monotonic()<deadline:
                check()
                if ct.is_ready('http://127.0.0.1:31000'):break
                time.sleep(5)
            else:raise TimeoutError('server readiness timeout')
            meta=json.loads((worker/'start.json').read_bytes())
            assert meta['argv']==argv and meta['env']==flags
            text=(worker/'server.log').read_text(errors='replace')
            assert 'HY4 W4A8 MoE: backend=' in text and 'GPU KV cache size:' in text
            print('ready',ct.now(),flush=True)
            for bucket in ('256k','1m'):
                check()
                ct.save(root/'status.json',phase='pilot',bucket=bucket,cards=t,tag=tag)
                with (worker/(bucket+'.pilot.log')).open('xb') as log:
                    bench=subprocess.Popen(['/bin/bash','-c','source "$1/client_env.sh"; exec python3 -I "$2" "$3" "$4"', 'trial',
                           str(BASE),str(here/'pilot_client.py'),tag,bucket],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                    try:
                        while bench.poll() is None:check();time.sleep(2)
                    finally:
                        if bench.poll() is None:
                            os.killpg(bench.pid,signal.SIGTERM)
                            bench.wait(timeout=60)
                    if bench.returncode!=0:raise RuntimeError('pilot client failed '+bucket)
                print('pilot done',bucket,ct.now(),flush=True)
            ct.save(root/'status.json',phase='pilot_done',cards=t,tag=tag)
            while not (root/'NEXT').exists():check();time.sleep(3)
        except BaseException as e:
            ct.save(root/'failure.json',exception=repr(e))
            raise
        finally:
            (root/'STOP').touch(exist_ok=True)
            if server.poll() is None:server.wait(timeout=210)
            ct.save(root/'status.json',phase='stopped',cards=t,tag=tag,returncode=server.returncode)
if __name__=='__main__':
    assert len(sys.argv) in (4,5) and (len(sys.argv)==4 or sys.argv[4]=='--start')
    signal.signal(signal.SIGTERM,ct.cancel_session)
    run(*map(int,sys.argv[1:4]),len(sys.argv)==5)
