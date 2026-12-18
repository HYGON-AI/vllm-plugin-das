"""Post-score torch profiler run. Never mixes data with kit results."""
import collections
import gzip
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time
from types import SimpleNamespace
from urllib.request import build_opener,ProxyHandler,Request
import uuid

N=Path(os.environ['N'])
role,experiment,instance=sys.argv[1:]
path=Path(instance)
# P diagnostic only. A five-iteration capture can contain an empty scheduler
# iteration. Record more slots instead of lowering the five-live-step minimum.
extended=role=='p' and experiment.startswith((
    'fix_p4dmap_', 'fix_p4rmap_', 'fix_p4drmap_', 'fix_p4jmap_', 'fix_p4wmap_', 'fix_p4cmap_'))
slots=8 if extended else 5
state=json.loads((path/'state.json').read_text())
assert role==state['role'] and state['phase']=='service_starting' and path==N/experiment/role
url='http://127.0.0.1:'+str(state['http_port'])
client=build_opener(ProxyHandler({}))
def api(route,body=None):
    req=Request(url+'/'+route,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    with client.open(req,timeout=240 if body is not None else 8) as f:
        return f.read().decode()
def progress():
    lines=api('metrics').splitlines()
    def counter(key):
        rows=[float(r.split()[-1]) for r in lines if r.startswith('vllm:'+key+'{')]
        if not rows:
            raise RuntimeError('Missing metric '+key)
        return int(sum(rows))
    return counter('num_requests_running'),counter('time_to_first_token_seconds_count')
spec=importlib.util.spec_from_file_location('pdbench',os.environ['KIT'])
kit=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=kit
spec.loader.exec_module(kit)
out=path/'trace_check'
out.mkdir()
# Only visit a measured bucket. Match the most recent long-context resident D prompts.
bucket=next(b for b in ['1m','256k'] if (path.parent/('kit_'+b)/'out'/(role+'_only')/'result.json').is_file())
kit.select_profile('hy4-flash-'+bucket)
data=N/'prep'/bucket/'datasets'
args=SimpleNamespace(base_url=url,model_path=str(N/'ref_tokenizer'),served_model_name='hy4-flash-int4-w4a8')
if role=='p':
    ds=data/kit.P_FILE_REP.format(c=8,rep=3)
    conc,length,n,warm=8,1,80,10
else:
    ds=data/kit.D_FILE
    conc,length,n,warm=16,kit.PROTO['d_output_len'],40,2
cmd=kit.client_cmd(args,str(ds),conc,length,n,warm,str(out),'diagnostic','ttft,e2el')
prof=json.loads(state['argv'][state['argv'].index('--profiler-config')+1])
folder=Path(prof['torch_profiler_dir'])
prefix='torch_'+role+'_'+bucket+'_'+uuid.uuid4().hex[:8]
running,initial=progress()
assert not running
before=set(folder.rglob('*.pt.trace.json.gz'))
print('Only a torch profile. Excluded from throughput report.',role,bucket,prefix,folder,flush=True)
with (out/'client.log').open('x') as f:
    proc=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT)
    triggered=False
    try:
        while proc.poll() is None:
            running,count=progress()
            # Single-token prefills leave RUNNING before the gauge is scraped.
            # Wait for the diagnostic client to pass warmup and reach steady work.
            if count-initial>=warm+conc and (role=='p' or running>=conc//2):
                print('Diagnostic trigger',running,count-initial,flush=True)
                try:
                    api('start_profile',dict(profile_prefix=prefix,max_iterations=slots))
                    triggered=True
                    time.sleep(16 if extended else 9 if role=='p' else 3)
                finally:
                    api('stop_profile',{})
                break
            time.sleep(.5)
        assert proc.wait()==0 and triggered
    finally:
        if proc.poll() is None:
            proc.terminate()
            proc.wait(60)
files=sorted(set(folder.rglob('*.pt.trace.json.gz'))-before)
assert len(files)==16,('Unexpected number of new traces',len(files))
assert all(prefix in f.name for f in files),'Trace prefix mismatch'
stats=[]
for item in files:
    with gzip.open(item) as f: events=json.load(f)['traceEvents']
    busy=[]; times=collections.Counter()
    for e in events:
        if e.get('cat') not in ('kernel','gpu_memset','gpu_memcpy') or e.get('dur',0)<=0: continue
        busy.append((e['ts'],e['ts']+e['dur']))
        times[e['name']]+=e['dur']
    if not busy: continue
    busy.sort()
    gaps=[]; end=busy[0][0]
    for a,b in busy:
        if a>end: gaps.append(a-end)
        end=max(end,b)
    contexts=[e['name'] for e in sorted((x for x in events if x.get('cat')=='user_annotation'
              and x['name'].startswith('execute_context_')),key=lambda e:e['ts'])]
    stats.append(dict(path=str(item),contexts=contexts,span_ms=(end-busy[0][0])/1000,gap_ms=sum(gaps)/1000,
                      long_gap_ms=sum(g for g in gaps if g>1000)/1000,top_us=times.most_common(25)))
(out/'trace_report.json').write_text(json.dumps(dict(role=role,bucket=bucket,slots=slots,n=len(stats),ranks=stats),indent=2))
print('Ranks captured',len(stats))
assert len(stats)==16
def validate_contexts(stats, slots):
    if len(stats)!=16:
        raise ValueError('need all 16 P ranks')
    for entry in stats:
        contexts=entry['contexts']
        live=[s for s in contexts if re.fullmatch(r'execute_context_[1-9]\d*\([1-9]\d*\)_generation_0\(0\)',s)]
        if len(contexts)>slots or len(live)<5:
            raise ValueError(('incomplete P diagnostic',entry['path'],contexts))
        if not all(s in live or s=='execute_context_0(0)_generation_0(0)' for s in contexts):
            raise ValueError('unexpected P context')
        if contexts!=stats[0]['contexts']:
            raise ValueError('P rank steps differ')


if extended:
    validate_contexts(stats, slots)
