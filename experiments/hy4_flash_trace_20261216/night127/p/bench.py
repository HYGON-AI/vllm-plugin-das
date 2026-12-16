#!/usr/bin/env python3
"""Anonymous direct streaming smoke benchmark on the owned localhost P16 only."""

import argparse
import concurrent.futures as futures
import json
import math
from pathlib import Path
import os
import random
import signal
import statistics
import threading
import time
import uuid

import requests
from launch import ROOT, MODEL, MAXLEN, local_dir, require, save
import role_metrics

BASE = 'http://127.0.0.1:29420'
NAME = 'hy4-flash-int4-w4a8'
# PD kit profile lengths, nominal D output, P cache-hit acceptance range (%),
# input and miss TPM targets from the role brief, concurrency control, seed.
CASES = {
    '256k': (98960,4720,848,(93.45,98.45),9100000,410000,16,160000),
    '1m': (288912,17776,524,(92.20,97.20),5300000,300000,10,100000),
}
_tls = threading.local()


def session():
    if not hasattr(_tls, 'client'):
        _tls.client = requests.Session()
        _tls.client.trust_env = False
    return _tls.client


def get(path):
    require(path in ('/v1/models', '/metrics'), 'unsupported local endpoint')
    response = session().get(BASE+path, timeout=(3,30), allow_redirects=False)
    require(response.status_code==200, f'local {path} failed with {response.status_code}')
    return response.text


def owner(run):
    folder = run / 'services/p16'
    info = json.loads((folder/'state.json').read_text())
    expected = json.loads((folder/'expected.json').read_text())
    require(info['role']=='p' and info['http_port']==29420 and info['phase']=='service_starting'
            and info['wrapper_pid']==expected['wrapper_pid'] and info['argv']==expected['command']
            and info['argv'][2]==str(MODEL) and info.get('engram_mode')=='ep16'
            and info['environment']['VLLM_HOST_IP']=='10.243.1.6'
            and '--prefill-context-parallel-size' in info['argv'], 'P service mismatch')
    if Path('/.dockerenv').is_file():
        svc = Path('/proc')/str(info['service_pid'])
        fields = (svc/'cmdline').read_bytes().decode().strip(chr(0)).split(chr(0))
        ppid = int(next(line.split()[1] for line in (svc/'status').read_text().splitlines()
                        if line.startswith('PPid:')))
        require(ppid==info['wrapper_pid'] and 'serve' in fields and str(MODEL) in fields
                and fields[fields.index('--port')+1]=='29420', 'P process changed')
    return info['service_pid']


def tokens(n,seed):
    rng = random.Random(seed)
    return ','.join(str(rng.randrange(1024,51024)) for _ in range(n)).encode()


def check_stop(run):
    if (ROOT/'STOP').exists() or (run/'STOP').exists():
        raise RuntimeError('P benchmark stop requested')


def snapshot(path,before=None,count=0):
    deadline = time.monotonic()+35
    while True:
        payload = get('/metrics')
        metrics = role_metrics.parse(payload) if before is None else role_metrics.delta(before,payload)
        if metrics['running']==metrics['waiting']==0 and (before is None or metrics['requests']==count):
            path.write_text(payload)
            return payload
        if time.monotonic() >= deadline:
            path.write_text(payload)
            raise RuntimeError(f'P counters did not settle: {metrics}')
        time.sleep(.5)


class SingleP:
    def __init__(self,root,bucket):
        self.run = root
        self.bucket = bucket
        self.path = root/'bench'/bucket
        self.path.mkdir(parents=True,exist_ok=False)
        (self.prefix,self.suffix,self.pdf_output,self.pc,self.target,self.miss_target,
         self.c,self.offset) = CASES[bucket]
        self.length = self.prefix+self.suffix
        self.salt = None
        self.shared = tokens(self.prefix,413)
        self.pid = owner(root)
        model = json.loads(get('/v1/models'))['data'][0]
        require(model['id']==NAME and model['max_model_len']==MAXLEN, 'unexpected model or context')
        self.meta = dict(role='p', bucket=bucket, model=NAME, endpoint=BASE, service_pid=self.pid,
                         prefix=self.prefix, input=self.length, output=1, measured_output=1,
                         nominal_output=self.pdf_output, limit=MAXLEN, cards=16, temperature=.9,
                         streaming=True, rate_setting='inf', rate=0, suffix=self.suffix,
                         profile='hy4-flash-'+bucket, profile_hit_pct=list(self.pc),
                         nominal_pc_pct=100*self.prefix/self.length, cache_block_tokens=256,
                         whole_block_prefix_estimate=self.prefix//256*256,
                         whole_block_pc_pct_estimate=100*(self.prefix//256*256)/self.length,
                         quantization='W4A8', customer_submission=False, seed=0,
                         synthetic_comparison_only=True, timed_PD_transfer=False,
                         workload='internal single-P representative token IDs, one output token')
        save(self.path/'plan.json', self.meta)

    def payload(self,i):
        # Use opt03tail token construction with the new lengths. No D request or KV-transfer field.
        fields = dict(model=NAME, temperature=.9, stream=True, max_tokens=1, ignore_eos=True,
                      cache_salt=self.salt, seed=0, stream_options=dict(
                          include_usage=True, continuous_usage_stats=True))
        return (json.dumps(fields).encode()[:-1]+b',"prompt":['+self.shared+b','+
                tokens(self.suffix,2037+i)+b']}')

    def one(self,i,body):
        check_stop(self.run)
        start = time.perf_counter()
        first = None
        done = False
        count = 0
        with session().post(BASE+'/v1/completions', data=body, stream=True,
                            headers={'Content-Type':'application/json','X-Request-Id':uuid.uuid4().hex},
                            timeout=(5,600), allow_redirects=False) as resp:
            require(resp.status_code==200, f'local P status {resp.status_code}')
            for line in resp.iter_lines(chunk_size=None):
                if not line.startswith(b'data:'):
                    continue
                value = line[5:].strip()
                if value==b'[DONE]':
                    done = True
                    break
                event = json.loads(value)
                require('error' not in event, 'streaming response error')
                usage = event.get('usage')
                if usage:
                    require(usage['prompt_tokens']==self.length, 'prompt length changed')
                    if usage['completion_tokens']>count:
                        count = usage['completion_tokens']
                        first = first or time.perf_counter()
        require(done and count==1 and first is not None, 'incomplete streaming counters')
        return dict(index=i,output=count,ttft_ms=1000*(first-start),
                    e2e_ms=1000*(time.perf_counter()-start))

    def prime(self, tag):
        # Every tier gets distinct cache keys but identical token IDs, preventing
        # accidental reuse of the suffixes measured by the preceding tier.
        self.salt = 'p127-'+self.bucket+'-'+uuid.uuid4().hex
        self.meta['salt'] = self.salt
        row = self.one(585000,self.payload(585000))
        save(self.path/('seed_'+tag+'.json'),dict(salt=self.salt,measured=False,result=row))

    def phase(self,label,n,c,offset):
        require(owner(self.run)==self.pid, 'service changed before '+label)
        check_stop(self.run)
        folder = self.path/label
        folder.mkdir()
        print(time.strftime('%T'),self.bucket,label,n,'C',c,'preparing',flush=True)
        bodies = [self.payload(offset+i) for i in range(n)]
        before = snapshot(folder/'before.prom')
        rows=[]
        with futures.ThreadPoolExecutor(max_workers=c) as pool, (folder/'requests.jsonl').open('x') as log:
            t0 = time.perf_counter()
            stamp = time.time()
            pending = set()
            i = 0
            while i<n or pending:
                while i<n and len(pending)<c:
                    pending.add(pool.submit(self.one,i,bodies[i]))
                    i+=1
                done,pending = futures.wait(pending,return_when=futures.FIRST_COMPLETED)
                for task in done:
                    row = task.result()
                    rows.append(row)
                    log.write(json.dumps(row)+'\n')
                    if len(rows)%25==0 or len(rows)==n:
                        log.flush()
                        print(time.strftime('%T'),self.bucket,label,len(rows),'/',n,flush=True)
            elapsed = time.perf_counter()-t0
        after = snapshot(folder/'after.prom',before,n)
        require(owner(self.run)==self.pid, 'service changed in '+label)
        delta = role_metrics.delta(before, after)
        issues = []
        total = n*self.length
        hits = delta['hits']
        if (delta['requests']!=n or delta['prompt_tokens']!=total or delta['queries']!=total
                or delta['generated']!=n or hits is None or not 0<=hits<=total):
            issues.append('request or token counters')
        if delta['external_hits'] not in (0,None) or delta['preemptions']!=0:
            issues.append('external KV, missing counter or preemptions')
        pc = 100*hits/total if hits is not None else None
        # Use the kit's P hit range rather than the old representative PDF
        # range. Block-aligned estimates are diagnostic, never substituted.
        in_profile = pc is not None and self.pc[0]<=pc<=self.pc[1]
        if not in_profile:
            issues.append('P hit ratio outside kit range')
        scale = 60/elapsed/16
        m = dict(self.meta, phase=label,count=n,contexts=n,max_concurrency=c,
                 first_send_unix=stamp,duration_s=elapsed,rps=n/elapsed,completed=len(rows),
                 failed=n-len(rows),total_input=total,total_output=n,metrics=delta,
                 observed_pc_pct=pc,pc_within_profile=in_profile,
                 observed_hits_per_request=hits/n if hits is not None else None,
                 observed_misses_per_request=(total-hits)/n if hits is not None else None,
                 input_tpm_per_card=scale*total,
                 miss_tpm_per_card=scale*(total-hits) if hits is not None else None,
                 issues=issues)
        for key in ['ttft_ms','e2e_ms']:
            vals = sorted(r[key] for r in rows)
            m['mean_'+key] = statistics.mean(vals)
            m['p95_'+key] = vals[math.ceil(.95*n)-1]
        m['latency_ok'] = m['mean_ttft_ms'] <= 7000
        m['throughput_ok'] = (m['input_tpm_per_card']>=self.target and
                              (m['miss_tpm_per_card'] or 0)>=self.miss_target)
        m['valid_internal_sample'] = not issues
        save(folder/'summary.json',m)
        print(json.dumps(m),flush=True)
        # Keep other tiers available even if cache reuse is outside the target.
        require(not any(i!='P hit ratio outside kit range' for i in issues),
                'invalid internal sample '+str(issues))
        return m


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir',required=True)
    ap.add_argument('--base',choices=[BASE],default=BASE)
    ap.add_argument('--bucket',choices=['256k','1m','both'],default='both')
    ap.add_argument('--warmup',type=int,default=10)
    ap.add_argument('--count',type=int,default=80)
    ap.add_argument('--repeats',type=int,choices=[1,2],default=1)
    ap.add_argument('--timeout',type=int,default=1200)
    a = ap.parse_args()
    require(1<=a.warmup<=1200 and 1<=a.count<=1200,'invalid sample count')
    run = local_dir(a.run_dir)
    check_stop(run)
    owner(run)
    require(1<=a.timeout<=3600,'client timeout must be within 1..3600 seconds')
    out = run/'bench'
    out.mkdir(exist_ok=True)
    target = out/'summary.json'
    results = json.loads(target.read_text())['measurements'] if target.exists() else []
    slots = ['256k','1m'] if a.bucket=='both' else [a.bucket]
    marker = (out/'deadline.txt').open('ab')

    def deadline(*_):
        os.write(marker.fileno(), b'P interrupted before completion. See individual bucket summaries.\n')
        os._exit(124)

    signal.signal(signal.SIGALRM,deadline)
    signal.signal(signal.SIGTERM,deadline)
    signal.alarm(a.timeout)
    try:
        for i,bucket in enumerate(slots):
            case = SingleP(run,bucket)
            for rep in range(1,a.repeats+1):
                for c in (8,case.c):
                    tag = 'c'+str(c)+('' if rep==1 else '_r'+str(rep))
                    case.prime(tag)
                    warm = case.phase('warmup_'+tag,a.warmup,min(c,a.warmup),586000)
                    sample = case.phase('scan_'+tag,a.count,c,case.offset)
                    sample.update(repeat=rep,warmup_count=a.warmup,warmup_valid=warm['valid_internal_sample'])
                    results.append(sample)
                    complete = i+1==len(slots) and rep==a.repeats and c==case.c
                    save(target,dict(complete=complete,measurements=results,customer_submission=False))
    except Exception as e:
        save(out/'error.json',dict(complete=False,error=repr(e)[:1000]))
        raise
    finally:
        signal.alarm(0)
        marker.close()


if __name__=='__main__':
    main()
