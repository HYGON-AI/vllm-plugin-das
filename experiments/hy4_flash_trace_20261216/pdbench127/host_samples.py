"""Read scheduler counters for our worker main threads. No process control or GPU API."""
from pathlib import Path
import csv
import json
import os
import re
import sys
import time
import subprocess

PROC=Path('/proc')
ROLE=re.compile(r'VLLM::(?:Worker|EngineCore)(?:_[A-Za-z]+[0-9]+)*')


def counters(pid):
    base=PROC/str(pid)
    fields=(base/'stat').read_text().rsplit(')',1)[1].split()
    running,waiting,turns=map(int,(base/'schedstat').read_text().split()[:3])
    return fields[19],int(fields[36]),running,waiting,turns


def workers(own):
    cid=own['container']
    assert re.fullmatch('[0-9a-f]{64}',cid)
    entry=own['service']['pid']
    start=str(own['service']['start'])
    assert counters(entry)[0]==start
    table=subprocess.check_output(['/usr/bin/docker','top',cid,'-eo','pid,ppid'],text=True,timeout=15)
    parents={int(a):int(b) for a,b in (s.split() for s in table.splitlines()[1:] if s.strip())}
    def belongs(pid):
        for _ in range(len(parents)):
            if pid==entry: return True
            if pid not in parents: break
            pid=parents[pid]
        return False
    picked={}
    for pid in parents:
        if pid==entry or not belongs(pid): continue
        try:
            proc=PROC/str(pid)
            if cid not in (proc/'cgroup').read_text(): continue
            title=(proc/'cmdline').read_bytes()[:128].decode(errors='replace')
            match=ROLE.match(title)
            if not match: continue
            birth,cpu,_,_,_=counters(pid)
            picked[pid]=(birth,match[0],os.sched_getaffinity(pid))
        except (FileNotFoundError,ProcessLookupError): continue
    assert counters(entry)[0]==start
    return picked


def record(own,output,interval):
    os.nice(12)
    me=os.getppid()
    tasks=workers(own)
    if not tasks:
        print('No matching main threads',flush=True)
        return
    output.with_suffix('.affinity.json').write_text(json.dumps({
        p:dict(title=t,cpus=sorted(c)) for p,(s,t,c) in tasks.items()})+'\n')
    print('CPUs sampled for',len(tasks),'owned main threads',flush=True)
    with output.open('x',buffering=64*1024) as file:
        w=csv.writer(file,lineterminator='\n')
        w.writerow(['real_ns','mono_ns','pid','name','cpu','runtime_ns','rq_wait_ns','slices'])
        i=0
        while os.getppid()==me and counters(own['service']['pid'])[0]==str(own['service']['start']):
            now=time.monotonic_ns()
            count=0
            for pid,(birth,title,_) in tasks.items():
                try:
                    epoch,cpu,run,wait,turns=counters(pid)
                except (ProcessLookupError,FileNotFoundError):
                    continue
                if epoch!=birth: continue
                w.writerow([time.time_ns(),time.monotonic_ns(),pid,title,cpu,run,wait,turns])
                count+=1
            if not count: break
            if i%max(1,int(1/interval))==0: file.flush()
            i+=1
            time.sleep(max(interval/2,interval-(time.monotonic_ns()-now)/1e9))


if __name__=='__main__':
    import signal
    def done(*_): raise SystemExit(0)
    signal.signal(signal.SIGTERM,done)
    dst=Path(sys.argv[1])
    record(json.loads((dst.parent/'owner.json').read_text()),dst,
           0.025 if dst.name=='trace.host.csv' else .5)
