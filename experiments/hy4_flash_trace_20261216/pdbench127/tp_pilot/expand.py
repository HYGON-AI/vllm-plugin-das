"""Expand a validated single TP group into equal, disjoint services on pod2c2."""
import sys, signal, re, subprocess, time, json, shutil
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here))
from tp_trial import ct, BASE, make, filehash, assert_free

def check_idle(rest,t,cid,report):
    jobs=[row.split() for row in report.splitlines() if re.search(r'\bDCU\d+\s+',row)]
    assert len(jobs)==16 and {x[1] for x in jobs}=={'DCU'+str(i) for i in range(16)}
    for x in jobs:
        dev=int(x[1][3:])
        if dev in rest:
            assert x[0]=='-' and x[-1]=='无运行任务',x[1]
        else:
            assert x[5]==cid[:12] and x[-1]==ct.CID_NAME,x[1]
    assert len(rest)%t==0

def run(tag,start):
    m=re.fullmatch(r'tp(2|4|8)_q(\d+)_v\d+',tag)
    assert m and not sys.flags.optimize
    t,q=map(int,m.groups())
    cid=ct.docker_id(ct.CID_NAME)
    assert ct.HOST=='pod2c2' and cid.startswith('8340d2234a8f') and ct.N==BASE
    root=BASE/tag
    code=here/'tp_server.py'
    assert here==BASE/'tpcheck18' and filehash(code)==(root/'owner').read_text()
    children=[]
    pool=None
    def check():
        if ct.cancel or any(f.exists() for f in (BASE/'STOP',root/'STOP',root/'NEXT',root/'STOP_POOL')):
            raise InterruptedError('trial stopped')
        assert all(p.poll() is None for p in children)
        assert not pool or pool.poll() is None
        assert not (root/'gpu0/end.json').exists()
    check()
    status=json.loads((root/'status.json').read_bytes())
    assert status['phase'] in ('pilot','pilot_done') and status['tag']==tag
    rows=json.loads((root/'gpu0/pilot_256k/pilot.json').read_text())
    low=[x for x in rows if x['c']==1][-2:]
    assert len(low)==2 and all(x['ttir_delta']==x['failed']==x['preemptions']==0
        and .9345<=x['hit']<=.9845 and x['completed']==x['n'] for x in low)
    assert 0.92<low[0]['ttft_ms']/low[1]['ttft_ms']<1.08
    assert not (root/'failure.json').exists()
    assert int(next(x for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')).split()[1])>900*1024**2
    assert ct.is_ready('http://127.0.0.1:31000')
    assert shutil.disk_usage(BASE).free>60*2**30
    assert_free([31300]+[i+port for i in range(t,16,t) for port in (31000,31100,31200)])
    assert all(not (root/f'gpu{i}').exists() for i in range(t,16,t))
    check_idle(range(t,16),t,cid,ct.scan('expand_'+tag)[1])
    if not start:return
    lock=root/'expansion'
    lock.mkdir(mode=0o700)
    try:
        # Start at most four cold groups at once. Recheck each group and its physical cards.
        for step in range(t,16,4*t):
            check()
            check_idle(range(step,16),t,cid,ct.scan('expand_'+tag+'_'+str(step))[1])
            group=list(range(step,min(step+4*t,16),t))
            for i in group:
                with (lock/f'wrapper{i}.log').open('xb') as f:
                    children.append(subprocess.Popen([ct.DOCKER,'exec',cid,'python3','-Bu',str(code),
                            'serve',tag,str(t),str(q),str(i)],stdout=f,stderr=subprocess.STDOUT))
                print(ct.now(),i,'loading',flush=True)
                time.sleep(4)
            end=time.monotonic()+1500
            while not all(ct.is_ready(f'http://127.0.0.1:{31000+i}') for i in group):
                check()
                if time.monotonic()>=end:raise TimeoutError(group)
                time.sleep(4)
            for i in group:
                worker=root/f'gpu{i}'
                flags,argv=make(worker,t,i,q)
                evidence=json.loads((worker/'start.json').read_text())
                assert evidence['argv']==argv and evidence['env']==flags
                text=(worker/'server.log').read_text(errors='replace')
                assert 'HY4 W4A8 MoE: backend=' in text and 'GPU KV cache size:' in text
                print(ct.now(),i,'ready',flush=True)
        check()
        while json.loads((root/'status.json').read_text())['phase']!='pilot_done':
            check()
            time.sleep(4)
        check_idle([],t,cid,ct.scan('expanded_'+tag)[1])
        with (lock/'router.log').open('xb') as f:
            pool=subprocess.Popen(['/bin/bash','-c','source "$1/client_env.sh"; exec python3 -I "$2" "$3"',
                     'pool',str(BASE),str(here/'local_pool.py'),str(root)],stdout=f,stderr=subprocess.STDOUT)
        for _ in range(30):
            check()
            if ct.is_ready('http://127.0.0.1:31300'):break
            time.sleep(2)
        else:raise TimeoutError('router readiness')
        ct.save(lock/'status.json',phase='ready',cards=16,tp=t,copies=16//t)
        while not (root/'STOP_POOL').exists():
            check()
            time.sleep(3)
    except BaseException as exc:
        ct.save(lock/'failure.json',exception=repr(exc))
        raise
    finally:
        if pool and pool.poll() is None:pool.terminate()
        for i in range(t,16,t):
            path=root/f'gpu{i}'
            if path.exists():(path/'STOP').touch()
        for p in children:p.wait(timeout=200)
        if pool:pool.wait(timeout=50)
        ct.save(lock/'status.json',phase='stopped',codes=[p.returncode for p in children])

if __name__=='__main__':
    signal.signal(signal.SIGTERM,ct.cancel_session)
    assert len(sys.argv)==2 or sys.argv[2:]==['--start']
    run(sys.argv[1],len(sys.argv)>2)
