"""Read only, compare 16 seeded samples per distribution."""
import json,statistics as st,hashlib
from pathlib import Path
p=Path(__file__).resolve().with_name('sweep1.log')
ls=p.read_text().splitlines()
print('sha256',hashlib.sha256(p.read_bytes()).hexdigest())
assert not any('Traceback' in l for l in ls)
data=[json.loads(l) for l in ls if l.startswith('{')]
assert len(data)==14 and len({(tuple(r['shape']),r['kind']) for r in data})==14
print('live | dist | min | median | max | <80 | >=150 | fast_seeds')
for r in data:
    v=r['all_us']
    assert len(v)==r['samples']==16
    assert r['shape'][:2]==[18,81920] and r['shape'][2] in (26496,77312)
    assert abs(st.median(v)-r['median_us'])<.001
    print(r['shape'][2],r['kind'],round(min(v),3),round(st.median(v),3),round(max(v),3),sum(q<80 for q in v),sum(q>=150 for q in v), [6529+i for i,q in enumerate(v) if q<80],sep=' | ')
