from pathlib import Path
import json,ast,csv,hashlib,collections,sys
d=Path(__file__).resolve().parent
root=d.parent
f=Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')
base=(d/'ep8d80/.base80').read_text()
plan=ast.literal_eval((d/'ep8d80'/f/'plan80.py').read_text().split('=',1)[1])
qkv=ast.literal_eval(next(l for l in (d/'ep8d80'/f/'correction.py').read_text().splitlines() if l.startswith('QKV=')).split('=',1)[1])
for p in ('dispatch8.py','fused_routing.py','hy41_heads.py','dfly_speculator.py','hy41_ops.py'):
    assert (root/base/f/p).read_bytes()==(d/'ep8d80'/f/p).read_bytes(),p
records=list(map(json.loads,(d/'checks80.jsonl').read_text().splitlines()))
assert len(records)==128
for r in records:
    key=(r['op'],r['m'])
    accepted=bool(r['exact'] and r.get('checks')==164 and r['layers']==41 and r['new']<r['old'])
    assert (key in plan)==accepted,key
    if accepted:assert plan[key]==(r['n'],r['k'],r['layout'],r['solution'])
    r['qualified']=accepted
    r['dispatchable']=accepted and (r['op'] not in ('qa','kv') or (('qkv',r['m']) not in plan and r['m'] not in qkv))
    r['reason']='qualified' if r['dispatchable'] else 'covered by combined QKV' if accepted else 'bit mismatch' if not r['exact'] else 'no win'
    r['probe_delta_us']=r.get('delta')
    r['capture_count']=None
if len(sys.argv)>1:
    log=Path(sys.argv[1]).read_text(errors='replace')
    import re
    hits=collections.Counter((op,int(m)) for op,m in re.findall(r'DG80_CAPTURE (\w+) (\d+) ',log))
    for r in records:r['capture_count']=hits[r['op'],r['m']]
    print('captured groups',len(hits),'calls',sum(hits.values()),'M12',[(k[0],v) for k,v in hits.items() if k[1]==12])
with (d/'verified80.csv').open('w',encoding='utf-8-sig',newline='') as h:
    w=csv.DictWriter(h,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
    w.writeheader()
    w.writerows(records)
print('rows',len(records),'accepted',len(plan),'effective',sum(r['dispatchable'] for r in records))
for m in [12,18,24,48]:
    print(m,[(x['op'],x['delta']) for x in records if x['m']==m and x['dispatchable']],round(sum(x['delta'] for x in records if x['m']==m and x['dispatchable'])*41/1000,4))

