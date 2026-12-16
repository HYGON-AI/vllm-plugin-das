"""2026-12-16 single reservation. All actions are local to pod2c2."""
import fcntl
import hashlib
import json
from pathlib import Path
import os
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
START = dt.datetime(2026, 12, 16, 23, tzinfo=TZ)
END = START + dt.timedelta(hours=7)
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
    for name, expected in json.loads((HERE/'sources.json').read_text()).items():
        src = N/'src'/name
        require(src.resolve() == src and hashlib.sha256(src.read_bytes()).hexdigest() == expected,
                f'unexpected change in {name}')
    return day['container']


def checkpoint():
    if cancel or STOP.exists():
        raise InterruptedError('local stop requested')
    if not START <= now() < END - dt.timedelta(minutes=4):
        raise InterruptedError('outside night reservation')


def wait_free(tag):
    streak = 0
    while True:
        checkpoint()
        if now() >= END - dt.timedelta(minutes=30):
            raise InterruptedError('Insufficient remaining time for another role')
        try:
            clear, _ = scan('night_'+tag)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            clear = False
            say('Occupancy uncertain, retrying', repr(error))
        streak = streak+1 if clear else 0
        if streak >= 2:
            checkpoint()
            return
        time.sleep(3 if clear else 45)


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
                ownership.update(identify(cid, state, name, args))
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


def bench(cid, name, path, server, owner, bucket=None):
    # The local client implements its own alarm, including the fill stage.
    checkpoint()
    seconds = {None:1800, '256k':6600, '1m':10800}[bucket]
    suffix = '_1m' if bucket == '1m' else ''
    argv = [str(N/'src'/name/'bench.py'), '--run-dir', str(path), '--base', URL[name],
            '--timeout', str(seconds)]
    if bucket:
        argv += ['--bucket', bucket]
    argv += ['--repeats', '2']
    with (path/('client'+suffix+'.log')).open('xb') as log:
        proc = subprocess.Popen([DOCKER, 'exec', cid, 'python3', '-Bu', *argv],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        end = time.monotonic()+seconds+75
        try:
            while proc.poll() is None:
                checkpoint()
                require(server.poll() is None and matches(owner['wrapper']) and matches(owner['service']),
                        'lost service during run')
                if time.monotonic() >= end:
                    raise TimeoutError('client timeout')
                time.sleep(4)
        finally:
            if proc.poll() is None:
                (path/'STOP').touch()
                terminate_owned(cid, argv)
                proc.wait(timeout=30)
        require(proc.returncode == 0, f'client exited {proc.returncode}')
    report = path/('bench'+suffix)/'summary.json'
    require(report.is_file(), 'missing result')
    result = json.loads(report.read_text())
    require(result.get('complete') and result.get('customer_submission') is False and
            len(result.get('measurements', [])) == (8 if name == 'p' else 2), 'incomplete internal run')
    valid = all(r.get('valid_internal_sample' if name == 'p' else 'valid_internal_measurement')
                and not r['issues'] for r in result['measurements'])
    say('Finished internal measurements', report, 'valid timed samples', valid)
    return valid


def role(name):
    path = N/('run_'+name)
    path.mkdir(mode=0o700)
    save(path/'status.json', phase='waiting')
    wait_free(name)
    cid = check_config()
    args = [str(N/'src'/name/'launch.py'), '--run-dir', str(path)]
    checkpoint()
    say('Starting', name, path)
    save(path/'status.json', phase='starting')
    with (path/'wrapper.log').open('xb') as log:
        server = subprocess.Popen([DOCKER, 'exec', cid, 'python3', '-Bu', *args],
                                  stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
    ok = False
    owner = {}
    try:
        wait_ready(server, path, name, args, cid, owner)
        say('Ready', name)
        save(path/'status.json', phase='bench')
        if name == 'p':
            ok = bench(cid, name, path, server, owner)
        else:
            passed = bench(cid, name, path, server, owner, '256k')
            save(path/'status.json', phase='bench_1m', measured_256k=passed)
            ok = bench(cid, name, path, server, owner, '1m') and passed
    except InterruptedError:
        raise
    except Exception:
        traceback.print_exc()
        say('Error, no score for this run', name)
    finally:
        if owner:
            stop(owner)
        elif server.poll() is None:
            # Startup failed early. Only TERM the exact per-run wrapper in this container.
            terminate_owned(cid, args)
        require(server.wait(timeout=170) is not None, 'launcher still active')
        # The next role must see two clean hardware snapshots as well.
        idle = verify_release('night_after_'+name, cid)
        save(path/'status.json', phase='released', measurements_ok=ok, idle16=idle)
        say(name, 'released', 'measured', ok)
    return ok


def main():
    signal.signal(signal.SIGTERM, cancel_session)
    signal.signal(signal.SIGINT, cancel_session)
    if sys.argv[1:] == ['check']:
        check_config()
        say('Checks only, no service action', 'start', START.isoformat(), 'end guard', END.isoformat())
        return
    require(sys.argv[1:] == ['run'], 'use check or run')
    checkpoint()
    check_config()
    with (HERE/'night.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (N/'started').open('x') as f:
            f.write(now().isoformat()+'\n')
        results = {}
        for name in ('p', 'd'):
            results[name] = role(name)
            save(N/'overview.json', completed=results, customer_submission=False)
        say('Night session done', results)
        require(all(results.values()), 'see per-role logs')


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        traceback.print_exc()
        say('Night session stopped')
        sys.exit(1)
