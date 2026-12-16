"""Audit logs from the parent agent without querying devices or services."""
import json,ast,statistics as st,sys,hashlib
from pathlib import Path
root=Path(__file__).resolve().parent
def parse(path):
    name=path.name
    rows=[]; edges=[];warnings=[]
    body=path.read_text()
    assert 'Traceback' not in body, body[-1200:]
    for line in body.splitlines():
        if line.startswith('ENV '): print(line)
        elif line.startswith('{'):
            row=json.loads(line)
            assert row.get('original_repeat',True),row
            assert sum(row['top511_mismatches'].values())==0,row
            rows.append(row)
        elif line.startswith('edge '):
            d=ast.literal_eval(line.split('mismatch ',1)[-1])
            assert sum(d.values())==0,d
            edges.append(d)
        elif line.strip():warnings.append(line)
    print('file',name,'sum',hashlib.sha256(body.encode()).hexdigest(),'checks',len(rows),len(edges),'warnings',warnings)
    configs=[(18,81920,77312),(60,81920,26496)]
    istrial=name.startswith('trial')
    if istrial: assert len(edges)==2
    cases={}
    for cfg in configs:
        print('Case',cfg)
        timed=[r for r in rows if tuple(r['shape'])==cfg and r['median_us']]
        assert len(timed)==(5 if istrial else 4)
        if not istrial:assert len([r for r in rows if tuple(r['shape'])==cfg and not r['median_us']])==3
        for r in timed:print(r['distribution'],r['median_us'])
        avg={k:round(st.mean(r['median_us'][k] for r in timed),4) for k in timed[0]['median_us']}
        print('Equal weighted duration',avg)
        cases[str(cfg)]=dict(equal_weight=avg,details=timed)
        base='orig' if istrial else 'mask_plus_select'
        keys=[k for k in avg if k.startswith('all_')] if istrial else [k for k in avg if k!=base]
        for k in keys:
            gain=[r['median_us'][base]-r['median_us'][k] for r in timed]
            print(k,'save min/mean/max us',*(round(f(gain),3) for f in (min,st.mean,max)),'percent based on equally weighted means',round(100*(1-avg[k]/avg[base]),2))
    return cases
if __name__=='__main__':
    for name in sys.argv[1:] or ['trial1.log','pipeline1.log']:parse(root/name)
