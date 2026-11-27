import datetime as dt,json,time,urllib.request,urllib.error
from pathlib import Path
WORK=Path('/pod/workspace/wt_hisparse_nmz20')
folder=Path(json.loads((WORK/'nmz20/full12-off-latest.json').read_text())['folder'])
config=json.loads((folder/'config.json').read_text())
log=folder/'serve.log'
def note(message):
 for name in ['nmz20_progress.md','nmz20_perf.md']:
  with Path('/pod/workspace/kimi31pro/hisparse_handoff',name).open('a') as f:f.write('\n- '+dt.datetime.now(dt.timezone.utc).isoformat()+' — 12L full-feature residency-OFF '+message+'\n')
for attempt in range(180):
 text=log.read_text(errors='replace')
 if any(x in text for x in ('WorkerProc hit an exception','EngineCore failed to start','Engine core initialization failed')):
  lines=text.splitlines();start=next((i for i,l in enumerate(lines) if 'ERROR' in l or 'Traceback (most recent call last)' in l),0)
  (folder/'first_error.txt').write_text('\n'.join(lines[start:start+220]))
  note('startup FAILED; first traceback '+str(folder/'first_error.txt'))
  raise SystemExit(2)
 if 'Application startup complete' in text:break
 time.sleep(5)
else:note('startup not ready after15min; see '+str(log));raise SystemExit(3)
base=Path('/pod/workspace/kimi31pro/hisparse_handoff/results')
fixtures=[json.loads((base/f).read_text()) for f in ['r09/gates/A-payload.json','r09/gates/B-on-payload.json','r09/gates/A-payload.json']]
records=[]
for i,payload in enumerate(fixtures):
 payload['cache_salt']='full12-'+folder.name+'-'+str(i)
 rank=i%2
 (folder/f'request-{i+1}-payload.json').write_text(json.dumps(payload))
 req=urllib.request.Request('http://127.0.0.1:19044/v1/completions',json.dumps(payload).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':str(rank)})
 start=time.monotonic()
 try:
  with urllib.request.urlopen(req,timeout=300) as response:status=response.status;data=json.load(response)
  (folder/f'request-{i+1}-response.json').write_text(json.dumps(data,ensure_ascii=False,indent=2))
  assert status==200 and data['choices'][0]['text'] and data['usage']['completion_tokens']>0
  assert data['usage']['prompt_tokens']==4096
  record=dict(request=i+1,dp_rank=rank,status=status,nonempty=True,usage=data['usage'],wall_s=time.monotonic()-start)
 except Exception as error:
  if isinstance(error,urllib.error.HTTPError):(folder/f'request-{i+1}-error-body.txt').write_bytes(error.read())
  note(f'request{i+1} FAILED: {type(error).__name__}: {error}; evidence {folder}')
  raise
 records.append(record);(folder/'requests.json').write_text(json.dumps(records,indent=2));print(json.dumps(record),flush=True)
 note(f'request{i+1} HTTP200, nonempty,4096 in/{data["usage"]["completion_tokens"]} out,DP{rank},wall{record["wall_s"]:.3f}s; evidence {folder}')
(folder/'three-requests-pass.json').write_text(json.dumps(dict(passed=True,consecutive_successes=3,records=records),indent=2))
note('startup +3 consecutive real-prefill requests PASSED. Beginning requested 4k/32k/128k x1024 benchmarks.')
