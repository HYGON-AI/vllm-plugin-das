"""2026-12-16 single reservation. All actions are local to pod2c2."""
import fcntl
import hashlib
import json
from pathlib import Path
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
import datetime as dt

from handover import (HOST, HERE, TZ, DOCKER, now, say, run, require, scan,
                      identify, docker_id, matches, stop, process, argv, verify_release)

N = Path('/model_copy/chenhw5_hy4_night_20261216')
CID_NAME = 'chenhw5_hy4_flash_d_20261213'
START = dt.datetime(2026, 12, 16, 23, 55, tzinfo=TZ)

URL = {'p': 'http://127.0.0.1:29420', 'd': 'http://127.0.0.1:29430'}
CLIENT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
STOP = N/'STOP'
cancel = False


def cancel_session(*_):
    global cancel
    cancel = True


def save(path, **data):
    tmp = path.with_suffix('.new')
    tmp.write_text(json.dumps(dict(at=now().isoformat(), **data), indent=2)+'\n')
    tmp.replace(path)


def check_config():
    require(HOST == 'pod2c2', 'refuse to run outside 127')
    require(N.is_dir() and N.resolve() == N and Path('/model_copy').is_mount(), 'missing local volume')
    require(shutil.disk_usage(N).free > 8 * 2**30, 'low disk space')
    day = json.loads((HERE/'day.json').read_text())
    require(day['host'] == HOST and day['role'] == 'd', 'wrong reservation')
    require(docker_id(CID_NAME) == day['container'], 'dedicated container unavailable')
    for name, expected in json.loads((HERE/'kit_sources.json').read_text()).items():
        src = N/name
        require(src.resolve() == src and hashlib.sha256(src.read_bytes()).hexdigest() == expected,
                f'unexpected change in {name}')
    return day['container']


def checkpoint():
    if cancel or STOP.exists():
        raise InterruptedError('local stop requested')
    if now() < START:
        raise InterruptedError('outside night reservation')


def wait_free(tag):
    streak = 0
    while True:
        checkpoint()
        try:
            clear, _ = scan('night_'+tag)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            clear = False
            say('Occupancy uncertain, retrying', repr(error))
        streak = streak+1 if clear else 0
        if streak >= 2:
            checkpoint()
            return
        if not clear:
            say('Awaiting validated handover. No unrelated PID signaled.')
        time.sleep(3 if clear else 30)


def is_ready(base):
    try:
        with CLIENT.open(base+'/health', timeout=5) as resp:
            if resp.status != 200:
                return False
        with CLIENT.open(base+'/v1/models', timeout=5) as resp:
            return any(m['id'] == 'hy4-flash-int4-w4a8' and int(m['max_model_len']) >= 307212
                       for m in json.load(resp)['data'])
    except (OSError, ValueError, KeyError):
        return False


def task_by_args(cid, args):
    """Find a single exact docker-exec command, never a worker by process name."""
    found = []
    for row in run(DOCKER, 'top', cid, '-eo', 'pid').splitlines()[1:]:
        pid = int(row.strip())
        try:
            rec = process(pid)
            cmd = argv(pid)
            if (cmd[2:] == args and cmd[:2] == ['python3', '-Bu']
                    and cid in Path('/proc', str(pid), 'cgroup').read_text()):
                found.append(rec)
        except (FileNotFoundError, ProcessLookupError):
            continue
    require(len(found) <= 1, 'ambiguous process identity')
    return found[0] if found else None


def terminate_owned(cid, args):
    record = task_by_args(cid, args)
    if record:
        fd = os.pidfd_open(record['pid'])
        try:
            require(matches(record) and argv(record['pid'])[2:] == args, 'process changed')
            signal.pidfd_send_signal(fd, signal.SIGTERM)
        finally:
            os.close(fd)


def wait_ready(proc, path, name, args, cid, ownership):
    deadline = time.monotonic() + 3600
    state = path/'services'/(name+'16')/'state.json'
    failures = 0
    while time.monotonic() < deadline:
        checkpoint()
        if proc.poll() is not None:
            raise RuntimeError(f'{name} launcher exited {proc.returncode}')
        if not ownership and state.is_file() and json.loads(state.read_text()).get('service_pid'):
            try:
                rec=identify(cid, state, name, args)
                ownership.update(rec)
            except (KeyError, FileNotFoundError, ProcessLookupError, subprocess.SubprocessError):
                failures += 1
                if failures > 4:
                    raise
                time.sleep(2)
                continue
            save(path/'owner.json', **ownership)
            say('Validated owner', name, ownership['wrapper']['pid'], ownership['service']['pid'])
        if ownership and is_ready(URL[name]):
            require(matches(ownership['wrapper']) and matches(ownership['service']), 'service changed')
            return
        time.sleep(5)
    raise TimeoutError('model startup exceeded one hour')


def terminate_client(proc):
    # Start the client in its own session. Never signal a Docker, login or system group.
    if proc.poll() is None:
        require(os.getpgid(proc.pid)==proc.pid, 'unexpected client group')
        os.killpg(proc.pid,signal.SIGTERM)
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            if proc.poll() is None and os.getpgid(proc.pid)==proc.pid:
                os.killpg(proc.pid,signal.SIGKILL)
            proc.wait(timeout=20)


def healthy(proc, owner):
    checkpoint()
    require(proc.poll() is None and all(matches(owner[key]) for key in ('wrapper','service')),
            'owned service exited or changed')


def command(cmd, log, proc, owner):
    with log.with_suffix('.host.log').open('xb') as hostlog:
        monitor=None
        try:
            monitor=subprocess.Popen([sys.executable,'-Bu',str(N/'host_samples.py'),
                                      str(log.with_suffix('.host.csv'))],
                                      cwd=N,stdin=subprocess.DEVNULL,stdout=hostlog,
                                      stderr=subprocess.STDOUT,start_new_session=True)
        except OSError as e:
            say('Optional scheduler counters unavailable',str(e))
        try:
            return measured_command(cmd, log, proc, owner)
        finally:
            if monitor is not None and monitor.poll() is None:
                monitor.terminate()
                try:
                    monitor.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    monitor.kill()
                    monitor.wait()


def measured_command(cmd, log, proc, owner):
    say('Client', log)
    with log.open('xb') as out:
        p=subprocess.Popen(cmd,cwd=N,stdin=subprocess.DEVNULL,stdout=out,stderr=subprocess.STDOUT,
                           start_new_session=True)
        try:
            while p.poll() is None:
                healthy(proc,owner)
                time.sleep(4)
        finally:
            terminate_client(p)
    return p.returncode


def measure(mode,name,bucket,path,proc,owner):
    healthy(proc,owner)
    work=path.parent/('kit_'+bucket)
    work.mkdir(exist_ok=True)
    save(path/'status.json',phase='pdbench',role=name,bucket=bucket)
    cmd=['/bin/bash',str(N/'client.sh'),bucket,name,mode,str(work),str(path)]
    rc=command(cmd,path/(bucket+'.log'),proc,owner)
    summary=work/'out'/(name+'_only')/'result.json'
    if not summary.is_file():
        say('No result file',name,bucket,rc)
        return {'client_exit':rc,'complete':False}
    r=json.loads(summary.read_text())
    require(r['role']==name and r['profile']=='hy4-flash-'+bucket, 'wrong bucket or role')
    data=dict(client_exit=rc,complete=True,kit_grade=r.get('submission_grade'),
              internal_only=True,baseline=r.get('baseline_metrics'),
              failures=[k['id'] for k in r['checks'] if k['status']!='PASS'],
              tier_count=len(r['tiers']))
    say('Result',name,bucket,data)
    return data


def deepgemm_workers(log):
    expression=re.compile(r'HY4 P DeepGEMM MQA pid=(\d+) pcp=(\d+) ep=(\d+) heads=16 '
                          r'stride=(\d+) rows=(\d+) width=(\d+)\b')
    hits={}
    pids={}
    with log.open(errors='replace') as stream:
        for line in stream:
            match=expression.search(line)
            if match:
                pid,rank,ep,stride,rows,width=map(int,match.groups())
                require(pid>0 and 0<=rank<16 and ep==rank and stride>=8448 and rows>0
                        and 0<width<=81920 and width%64==0,'unexpected DeepGEMM source')
                require(pids.setdefault(pid,rank)==rank and hits.get(rank,{}).get('pid',pid)==pid,
                        'DeepGEMM PID or rank changed')
                hits[rank]=dict(pid=pid,stride=stride,rows=rows,width=width)
    return hits


def joined_workers(log, hits):
    """Only count physical-page joins made by the verified service processes."""
    pattern = re.compile(r'HY4 P MQA joined pid=(\d+) live=(\d+) groups=(\d+)\b')
    ranks = {data['pid']: rank for rank, data in hits.items()}
    active = {}
    with log.open(errors='replace') as stream:
        for line in stream:
            match = pattern.search(line)
            if match:
                pid, live, groups = map(int, match.groups())
                require(pid in ranks and 0 < groups < live <= 2 * groups,
                        'invalid MQA page join')
                active[ranks[pid]] = dict(pid=pid, live=live, groups=groups)
    return active


def compact_workers(log):
    # Log strings are emitted only when score_prefix actually returned indices.
    expression=re.compile(r'Worker_PCP(\d+)_EP(\d+)\b.*Flash P16 IndexPool prefix selector=compact stride=(\d+)')
    hits={}
    with log.open(errors='replace') as h:
        for line in h:
            m=expression.search(line)
            if not m:
                continue
            r,ep,stride=map(int,m.groups())
            require(0<=r<16 and r==ep and stride>0 and hits.get(r,stride)==stride,'unexpected MQA source')
            hits[r]=stride
    return hits


def run_role(mode,name,buckets,options,hold):
    require(len(buckets)==1, 'one cold start per profile')
    path=N/mode/name
    path.mkdir(parents=True,mode=0o700)
    save(path/'status.json',phase='waiting',options=options)
    wait_free(name)
    cid=check_config()
    checkpoint()
    experiment = None
    args=[str(N/'stage'/(name+'.py')),'--run-dir',str(path)]
    env=[]
    if mode.startswith(('trial_', 'render_', 'segment_', 'fix_', 'graph_', 'retention_', 'affinity_')):
        from run_candidate import MLS, TILED, FOUR, setup, checked_stage
        args[0] = str(checked_stage(mode)/(name+'.py'))
        trial=mode.split('_')[1]
        r,expected=setup(trial,buckets[0])
        if trial in MLS or trial in TILED or trial in FOUR:
            from p_budget.policy import MATCHED
            require(mode.startswith('fix_') and name=='p', 'P16 trial role mismatch')
            experiment=MATCHED.get(FOUR.get(trial,TILED.get(trial,trial)),trial)
            installed=subprocess.check_output([DOCKER,'exec',cid,'python3','-c',
                'from importlib.metadata import version;print(version("deepgemm"))'],
                text=True,timeout=40).strip()
            require(installed=='2.1.0+dtk2610.torch2130.2612161609.gef0832', 'wrong MLS wheel')
            save(path/'p16_control.json',trial=trial,control=experiment,release=installed,
                 placement=options.get('HY4_FLASH_MAP_SHA256'),stage=args[0],
                 plugin=options['PYTHONPATH'].split(':')[0])
        require(r==name and options==expected, 'unverified trial environment')
        if name=='p':
            require(options.get('HY4_P_STORAGE_FIX')=='1', 'P trial must use the storage fix')
            save(path/'adapter.json',reference='f23d076',patch='f610f2e2',source=options['PYTHONPATH'].split(':')[0],
                 description='PCP16 caller-owned attention output for piecewise graph replay')
    else:
        require(set(options) <= {'HY4_D_BUDGET','HY4_D_ROUTE'},'unexpected switch')
    if options.get('HY4_FLASH_MAP_MODE')=='record':
        require(options['HY4_FLASH_MAP_SOURCE']==str(path/'routes'), 'wrong calibration directory')
        (path/'routes').mkdir(mode=0o700)
    for key,val in options.items():
        env.extend(['-e',key+'='+val])
    save(path/'status.json',phase='starting',options=options)
    say('Launching',mode,name,options)
    with (path/'wrapper.log').open('xb') as log:
        server=subprocess.Popen([DOCKER,'exec',*env,cid,'python3','-Bu',*args],
                        stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
    owner={}; results={}
    try:
        wait_ready(server,path,name,args,cid,owner)
        say('Ready',mode,name)
        state=json.loads((path/'state.json').read_text())
        declared=[v.replace('@INSTANCE@',str(path if name=='p' else path/'local_d')).replace('@CC@',str(path/'cc'))
                  for v in json.loads((N/('checked_'+name+'.json')).read_text())]
        if name=='d':
            for flag in ['--max-num-batched-tokens','--max-num-scheduled-tokens']:
                declared[declared.index(flag)+1]=options.get('HY4_D_BUDGET','128')
        if experiment is not None:
            from p_budget.policy import command as budget_argv, validate_active
            declared=budget_argv(declared,experiment)
            validate_active(state,(path/'services/p16/server.log').read_text(errors='replace'),experiment,
                            tiled=trial in TILED)
        if options.get('HY4_RENDER_THREADS')=='4':
            declared.extend(['--renderer-num-workers', '4'])
        if options.get('HY4_WIDE_P_GRAPH')=='1':
            from p_graph_policy import wide_argv
            declared=wide_argv(declared)
        if options.get('HY4_D_GRAPH_TRIAL')=='1':
            from graph_policy import graph_argv
            declared=graph_argv(declared)
        if options.get('HY4_D_PERIODIC_SWA')=='8192':
            declared.extend(['--prefix-cache-retention-interval','8192'])
        if 'HY4_FLASH_MAP_MODE' in options:
            from calibration_policy import update_argv
            # The controller must see the same pinned map and role as the child.
            declared=update_argv(declared,name,options)
        require(state['argv']==declared, 'unexpected active command')
        if options.get('HY4_P_N1')=='1':
            from numa.p_local import select
            from numa_evidence import launched, cpu_nodes, residence
            require(name=='p' and len(buckets)==1,'N1 role mismatch')
            placement=launched(path/'services/p16/server.log',
                               lambda bdf:select(bdf,os.sched_getaffinity(0)))
            save(path/'numa_placement.json',workers=placement)
        if options.get('HY4_FLASH_MAP_MODE')=='record':
            save(path/'status.json',phase='calibration_only',role=name,bucket=buckets[0])
            script=Path(__file__).resolve().with_name('record_routes.py')
            cmd=['/bin/bash','-c','source "$1" && exec python3 -Iu "$2" "$3" "$4" "$5"',
                 'calibrate',str(N/'client_env.sh'),str(script),name,buckets[0],str(path)]
            rc=command(cmd,path/'record.log',server,owner)
            require(rc==0 and (path/'calibration_only/evidence.json').is_file(),'inspect standalone calibration')
            say('Standalone route recording complete',mode)
            return results
        if mode.startswith('fix_p4') and trial not in ('p4off','p4map'):
            bucket=buckets[0]
            require(name=='p' and trial in FOUR,'isolated P16 preheat only')
            save(path/'status.json',phase='preheat',role=name,bucket=bucket)
            pre=Path(__file__).resolve().with_name('shape_preheat.py')
            cmd=['/bin/bash','-c','source "$1" && exec python3 -Iu "$2" run "$3" "$4"',
                 'preheat',str(N/'client_env.sh'),str(pre),bucket,mode]
            rc=command(cmd,path/'preheat.log',server,owner)
            require(rc==0 and (path/'preheat/review.json').is_file(),'inspect P16 shape preheat')
            review=json.loads((path/'preheat/review.json').read_bytes())
            say('Standalone P16 shape preheat, retain any residual spread for review',review['checks'])
        for bucket in buckets:
            results[bucket]=measure(mode,name,bucket,path,server,owner)
            save(path/'progress.json',results=results,options=options)
            if options.get('HY4_P_N1')=='1':
                sample=residence(path/(bucket+'.host.csv'),cpu_nodes(),placement)
                save(path/'numa_check.json',sample=sample,verified=True)
            if results[bucket].get('client_exit') not in (0,1):
                say('Check logs before next stage',name,bucket)
                if not is_ready(URL[name]):
                    raise RuntimeError('endpoint no longer ready')
        if results and any(v['complete'] for v in results.values()):
            healthy(server,owner)
            rc=command(['/bin/bash',str(N/'trace.sh'),name,mode,str(path)],path/'trace.log',server,owner)
            say('Separate diagnostic profile',name,rc)
            if mode.startswith(('fix_p4dmap_', 'fix_p4rmap_', 'fix_p4drmap_', 'fix_p4jmap_',
                                'fix_p4wmap_', 'fix_p4cmap_')):
                require(rc==0, 'incomplete P diagnostic, preserve scored runs and inspect trace_check')
        if options.get('HY4_PARALLEL_PROMPT')=='1':
            log=path/'services'/(name+'16')/'server.log'
            lines=[l.strip() for l in log.open(errors='replace') if 'HY4 online prompt IDs verified' in l]
            save(path/'prompt_activation.json',verified=bool(lines),evidence=lines[:4])
            say('Online encoder verified',bool(lines))
            require(bool(lines),'Missing real online encoder evidence')
        if options.get('HY4_P_INDEX_STEP')=='1' and options.get('HY4_P_DG_MQA')!='prefix':
            from p_budget.dg_mqa_trace import review as review_index
            stats=review_index(path/'profiles/p16')['ranks']
            save(path/'index_step_aiter.json',workers=stats)
            require(set(stats)==set(range(16)) and all(v['aiter']['count'] and
                    not v['deepgemm']['count'] for v in stats.values()),'inspect AITER control kernels')
        if options.get('HY4_P_DG_MQA')=='prefix':
            hits=deepgemm_workers(path/'services/p16/server.log')
            save(path/'deepgemm_mqa_active.json',workers=hits,verified=len(hits)==16)
            from p_budget.dg_mqa_trace import review as review_dg
            evidence=review_dg(path/'profiles/p16')
            save(path/'deepgemm_mqa_trace.json',**evidence)
            require(name=='p' and trial in ('p4dmap','p4drmap','p4jmap') and len(hits)==16,
                    'missing native DeepGEMM MQA evidence on one or more ranks')
            require(evidence['verified'],'inspect native DeepGEMM and residual AITER launches')
            if trial == 'p4jmap':
                merged = joined_workers(path/'services/p16/server.log', hits)
                save(path/'index_pages_active.json', workers=merged, verified=len(merged)==16)
                require(len(merged)==16, 'missing actual MQA page joins on one or more ranks')
        if options.get('HY4_P_INDEX_STEP')=='1':
            from p_budget.communications import run as check_comm
            require(name=='p' and trial in ('p4rmap','p4drmap','p4jmap') and __debug__,
                    'IndexPool step trial requires P16 with trace checks enabled')
            steps=check_comm(path/'profiles/p16',path/'index_step_comm',index_step=True)
            save(path/'index_step_active.json',verified=True,workers=16,steps=steps,
                 positions_per_step=1,index_keys_per_step=12,allgather_per_step=98)
        if options.get('HY4_COMPACT_TRIAL')=='1':
            require(name=='p' and buckets==['1m'],'compact limited to 1M P')
            hits=compact_workers(path/'services/p16/server.log')
            save(path/'compact_activation.json',worker_stride=hits,verified=len(hits)==16)
            say('Compact MQA activation ranks',len(hits))
        if options.get('HY4_SEGMENTED_PROMPT')=='1':
            log=path/'services'/(name+'16')/'server.log'
            activated=any('HY4 segmented prompt IDs verified' in line for line in log.open(errors='replace'))
            save(path/'segment_activation.json',verified=activated)
            say('Segmented encoder activated',activated)
        if options.get('HCU_HY4_FLASH_P_PACKED_IDS')=='chunks':
            log=(path/'services/p16/server.log').read_text(errors='replace')
            bound=re.findall(r'HY4 Flash P int32 chunks pid=(\d+) rows=(\d+) tokens=(\d+)',log)
            pids={int(pid) for pid,n,t in bound if int(n)>0 and int(t)>=8192}
            save(path/'chunks_active.json',verified=len(pids)==16,first_use=bound)
            require(name=='p' and len(pids)==16, 'missing 16-worker staging evidence')
        if options.get('HCU_HY4_FLASH_P_KV_GATHER_656')=='1':
            log=(path/'services/p16/server.log').read_text(errors='replace')
            hits=re.findall(r'HY4 P packed KV pid=(\d+) layer=(\S+) rows=(\d+)',log)
            counts={pid:len({l for p,l,n in hits if p==pid and int(n)>0}) for pid,_,_ in hits}
            ok=len(counts)==16 and set(counts.values())=={42}
            save(path/'packed_active.json',verified=ok,layers_per_worker=counts,first_use=hits)
            say('P16 packed KV activation',ok,counts)
        extra={'segment_pn1encode_256k':'256k','fix_pmlsencode_256k':'256k',
               'fix_p4map_256k':'256k','fix_p4map_1m':'1m','fix_p4off_1m':'1m'}
        if mode in extra and results.get(extra[mode],{}).get('complete'):
            from extra_driver import command as extra_client
            bucket=extra[mode]
            require(name=='p' and buckets==[bucket] and options.get('HY4_P_N1')=='1',
                    'wrong high-concurrency test')
            trace=json.loads((path/'trace_check/trace_report.json').read_text())
            require(trace['n']==16 and trace['bucket']==bucket,'diagnostic trace missing')
            if mode.startswith('fix_p4'):
                require(len(trace['ranks'])==16 and all(
                    any('w4a8_mls_decode_4w_kernel<false,' in n and u>0 for n,u in r['top_us'])
                    for r in trace['ranks']),'check INT8 4-wave activation')
                require(results[bucket]['client_exit'] in (0,1) and
                        results[bucket]['tier_count']==8,'incomplete first sweep')
            save(path/'status.json',phase='extended_only',results=results)
            rc=command(extra_client(mode,bucket),path/'extra_p.log',server,owner)
            say('Separate extended measurement exit',mode,rc)
            require(rc==0 and (path/'extra_p/extended.json').is_file(), 'review extended P run')
        if hold:
            require(all(r['complete'] and r['client_exit'] in (0,1) for r in results.values()),
                    'incomplete run, do not hold a failed service')
            save(path/'status.json',phase='ready_for_next_experiment',results=results)
            say('Awaiting next authorized experiment or stop with current service online')
            while not (path/'NEXT').exists():
                healthy(server,owner)
                time.sleep(8)
    finally:
        if owner:
            stop(owner)
        elif server.poll() is None:
            terminate_owned(cid,args)
        require(server.wait(timeout=170) is not None,'launcher still active')
        idle=verify_release('kit_after_'+name,cid)
        for attempt in (1,2,3):
            if idle:
                break
            time.sleep(5)
            idle=verify_release(f'{mode}_after_{name}_{attempt}_',cid)
        save(path/'status.json',phase='released',results=results,idle16=idle)
    return results


def main():
    signal.signal(signal.SIGTERM,cancel_session)
    signal.signal(signal.SIGINT,cancel_session)
    check_config()
    if sys.argv[1:]==['check']:
        say('Checked configuration only. Starts',START.isoformat(),'end on user stop')
        return
    require(sys.argv[1:]==['run'],'invalid action')
    checkpoint()
    with (HERE/'kit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with (N/'started').open('x') as f:
            f.write(now().isoformat()+'\n')
        results={}
        for mode,name,buckets,options,hold in QUEUE:
            checkpoint()
            key=mode+'_'+name
            try:
                results[key]=run_role(mode,name,buckets,options,hold)
            except InterruptedError:
                raise
            except Exception as exc:
                traceback.print_exc()
                results[key]=dict(error=str(exc))
                say('Failed stage',key,'see logs. Next launch requires new occupancy checks.')
            save(N/'overview.json',completed=results,internal_only=True)
        say('All scheduled stages returned',results)

QUEUE=[
    ('base256k','p',['256k'],{},False),
    ('base1m','p',['1m'],{},False),
    ('base256k','d',['256k'],{'HY4_D_BUDGET':'128','HY4_D_ROUTE':'1'},False),
    ('base1m','d',['1m'],{'HY4_D_BUDGET':'128','HY4_D_ROUTE':'1'},True),
]

if __name__=='__main__':
    try:
        main()
    except InterruptedError as e:
        say('Stopped',repr(e))
