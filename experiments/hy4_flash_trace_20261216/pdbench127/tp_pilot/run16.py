"""Wait for both clean pilot completion and full replica health, then run one bucket at a time."""
import json,os,sys,time,subprocess,signal,re,fcntl
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from tp_trial import ct,BASE
def run(tag):
    assert ct.HOST=='pod2c2' and re.fullmatch('tp2_q8192_v[0-9]+',tag)
    root=BASE/tag
    def ok():
        return not ct.cancel and not any(p.exists() for p in (BASE/'STOP',root/'STOP',root/'NEXT',root/'STOP_POOL',root/'failure.json',
            root/'expansion/failure.json', root/'STOP_BENCH'))
    path=root/'measure.json'
    assert not path.exists() and root.is_dir() and ok()
    ct.save(path,phase='await_ready')
    start=time.monotonic()
    while ok() and time.monotonic()-start<7200:
        pool=root/'expansion/status.json'
        if pool.is_file() and json.loads(pool.read_text())['phase']=='ready':
            assert json.loads((root/'status.json').read_text())['phase']=='pilot_done'
            break
        time.sleep(5)
    else:raise RuntimeError('no complete replica set or cancelled')
    summary={}
    for b in ('256k','1m'):
        if not ok():break
        assert ct.is_ready('http://127.0.0.1:31300')
        assert not (root/('kit_'+b)).exists()
        ct.save(path,phase='measuring',bucket=b,prior=summary)
        with (root/('measure_'+b+'.log')).open('xb') as f:
            p=subprocess.Popen(['/bin/bash','-c','source "$1/client_env.sh"; exec python3 -Iu "$2" "$3" "$4"','bench',
                                str(BASE),str(here/'pool_measure.py'),tag,b],stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
            try:
                while p.poll() is None and ok():time.sleep(3)
            finally:
                if p.poll() is None:
                    os.killpg(p.pid,signal.SIGTERM)
                    p.wait(timeout=100)
            score=root/f'kit_{b}/out/p_only/result.json'
            summary[b]={'exit':p.returncode,'results':score.is_file()}
            if score.is_file():
                d=json.loads(score.read_bytes())
                summary[b].update(grade=d['submission_grade'],metrics=d['baseline_metrics'])
            ct.save(path,phase='finished_bucket',results=summary)
    ct.save(path,phase='completed' if ok() else 'interrupted',results=summary)
if __name__=='__main__':
    signal.signal(signal.SIGTERM,ct.cancel_session)
    run(sys.argv[1])
