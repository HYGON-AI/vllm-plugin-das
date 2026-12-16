"""One-time, local-only handover. Verify owner, boot, PID start and argv before TERM."""
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Shanghai")
HERE = Path(__file__).resolve().parent
HOST = socket.gethostname().split('.')[0]
SMI = '/opt/hyhal/bin/hy-smi'
DOCKER = '/usr/bin/docker'
PATH = '/opt/hyhal/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin'
os.environ.update(PATH=PATH, LANG='C.UTF-8', TZ='Asia/Shanghai')


def now():
    return dt.datetime.now(TZ)


def say(*msg):
    print(now().isoformat(timespec='seconds'), HOST, *msg, flush=True)


def run(*args, timeout=25):
    return subprocess.run(args, stdin=subprocess.DEVNULL, capture_output=True,
                          check=True, text=True, timeout=timeout).stdout


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def docker_id(name):
    value = run(DOCKER, 'inspect', '--format', '{{.Id}} {{.State.Running}}', name).split()
    require(len(value) == 2 and len(value[0]) == 64 and value[1] == 'true', 'container changed')
    return value[0]


def process(pid):
    p = Path('/proc', str(pid))
    status = (p/'status').read_text()
    return dict(pid=pid, start=(p/'stat').read_text().rsplit(')', 1)[1].split()[19],
                argv_sha=hashlib.sha256((p/'cmdline').read_bytes()).hexdigest(),
                parent=int(re.search(r'^PPid:\s+(\d+)', status, re.M)[1]),
                ns=int(re.search(r'^NSpid:\s+(.*)', status, re.M)[1].split()[-1]),
                cgroup=hashlib.sha256((p/'cgroup').read_bytes()).hexdigest())


def argv(pid):
    return Path('/proc', str(pid), 'cmdline').read_bytes().decode().rstrip('\0').split('\0')


def identify(container, state, role, wrapper_args):
    meta = json.loads(state.read_text())
    port = {'p':'29420', 'd':'29430'}[role]
    require(meta['role'] == role and str(meta['http_port']) == port, 'wrong service')
    require(meta['phase'] == 'service_starting', 'service not active')
    cid = docker_id(container)
    ids = {}
    for row in run(DOCKER, 'top', cid, '-eo', 'pid').splitlines()[1:]:
        try:
            rec = process(int(row.strip()))
        except (FileNotFoundError, ProcessLookupError):
            continue
        ids[rec['ns']] = rec
    w = ids[meta['wrapper_pid']]
    s = ids[meta['service_pid']]
    require(s['parent'] == w['pid'], 'not a child')
    require(argv(w['pid'])[-len(wrapper_args):] == wrapper_args, 'unexpected wrapper')
    cmd = argv(s['pid'])
    require(cmd[cmd.index('serve'):] == meta['argv'][1:] and cmd[cmd.index('--port')+1] == port
            and 'Hy4-flash-Channel-INT4-w4a8' in cmd[cmd.index('serve')+1], 'unexpected service')
    return dict(host=HOST, boot=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                container=cid, role=role, wrapper=w, service=s)


def matches(rec):
    try:
        return process(rec['pid']) == rec
    except (FileNotFoundError, ProcessLookupError):
        return False


def alive(rec):
    try:
        stat = Path('/proc', str(rec['pid']), 'stat').read_text().rsplit(')', 1)[1].split()
        return stat[19] == rec['start'] and stat[0] != 'Z'
    except (FileNotFoundError, ProcessLookupError):
        return False


def stop(owner, dry=False):
    require(owner['host'] == HOST and owner['boot'] == Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
            'host or boot ID mismatch')
    w, s = owner['wrapper'], owner['service']
    if not alive(w) and not alive(s):
        say('Original processes have exited')
        return
    require(docker_id(owner['container']) == owner['container'], 'container mismatch')
    fd = os.pidfd_open(w['pid'])
    try:
        require(matches(w) and matches(s) and s['parent'] == w['pid'], 'pid identity mismatch')
        say('Checked wrapper and service', owner['role'], w['pid'], s['pid'], 'dry_run', dry)
        if dry:
            return
        signal.pidfd_send_signal(fd, signal.SIGTERM)
    finally:
        os.close(fd)
    for _ in range(140):
        if not alive(w) and not alive(s):
            say('Wrapper and service exited')
            return
        time.sleep(1)
    raise RuntimeError('owned wrapper did not exit')


def free_cards(smi, pod, procs):
    cards = [row.split() for row in smi.splitlines() if re.match(r'^\s*\d+\s+', row)]
    jobs = [row.split() for row in pod.splitlines() if re.search(r'\bDCU\d+\s+', row)]
    if (len(cards) != 16 or len(jobs) != 16 or {int(x[0]) for x in cards} != set(range(16))
            or {x[1] for x in jobs} != {'DCU'+str(i) for i in range(16)}):
        return False
    return (all(len(x) >= 10 and x[9] == 'Normal' and
                all(re.fullmatch(r'0(?:\.0+)?%', v) for v in x[5:7]) for x in cards)
            and all(x[0] == '-' and x[-1] == '无运行任务' for x in jobs)
            and bool(re.search(r'PIDs for KFD processes|[Nn]o (?:KFD )?process|End of SMI Log', procs))
            and not re.search(r'^\s*PID:\s*\d+', procs, re.M))


def scan(tag):
    smi = run(SMI)
    pod = run('/usr/local/bin/pod', timeout=45)
    pids = run(SMI, '--showpids')
    text = smi + '\n' + pod + '\n' + pids
    (HERE / (tag + '.txt')).write_text(text)
    idle = free_cards(smi, pod, pids)
    say('hy-smi / pod / showpids', tag, 'idle16', idle)
    return idle, text


def verify_release(tag, cid):
    for attempt in range(4):
        try:
            idle, report = scan(tag+str(attempt))
            pids = set(re.findall(r'^\s*PID:\s*(\d+)', report, re.M))
            process_list = run(DOCKER, 'top', cid, '-eo', 'pid,comm')
            rows = [r.split(None, 1) for r in process_list.splitlines()[1:] if r.strip()]
            own_pids = {r[0] for r in rows}
            workers = [r for r in rows if len(r) > 1 and 'vllm' in r[1].lower()]
            if not workers and not (own_pids & pids) and cid[:12] not in report:
                say('RELEASED owned workload gone', 'idle' if idle else 'other occupancy or incomplete scan')
                return idle
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            say('Retry release inspection', repr(error))
        time.sleep(3)
    raise RuntimeError('Cannot verify release of GPU workers')


def main(mode, role, base):
    require(HOST == {'p':'pod2c1','d':'pod2c2'}[role], 'wrong node')
    owner_file = HERE/'day.json'
    if mode == 'bind':
        name = 'chenhw5_hy4_flash_' + role + '_20261213'
        state = base/'runs/opt03tail'/role/'services'/(role+'16')/'state.json'
        owner = identify(name, state, role, [str(base/'launch.py'), role, 'start', 'opt03tail'])
        stop(owner, dry=True)
        with owner_file.open('x') as f:
            json.dump(owner, f, indent=2)
        return
    owner = json.loads(owner_file.read_text())
    require(owner['role'] == role, 'role mismatch')
    if mode == 'verify':
        stop(owner, dry=True)
        scan('before')
        return
    require(mode == 'release' and dt.datetime(2026,12,16,18,57,tzinfo=TZ) <= now()
            < dt.datetime(2026,12,16,19,5,tzinfo=TZ), 'outside handover window')
    stop(owner)
    verify_release('after', owner['container'])


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], Path(sys.argv[3]) if len(sys.argv) == 4 else None)
