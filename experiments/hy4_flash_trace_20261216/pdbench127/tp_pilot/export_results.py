"""Export the isolated pilot, configuration, and kernel records. Never merge pilot with pdbench scores."""
from pathlib import Path
import csv,hashlib,io,json,sys,zipfile
here=Path(__file__).resolve().parent
src,output=map(Path,sys.argv[1:])
sha=lambda s:hashlib.sha256(s).hexdigest()
def read(p):
    return json.loads(p.read_bytes())
def as_csv(rows):
    f=io.StringIO()
    if rows:
        w=csv.DictWriter(f,fieldnames=rows[0])
        w.writeheader()
        w.writerows(rows)
    return f.getvalue().encode('utf-8-sig')
cases=[]
k={}
for trial in ['m1','m2']:
    key=read(src/trial/'choice.json')['pair']
    assert read(src/trial/'passed.json')['nrmse_max']<=.03
    for r in read(src/trial/'micro.json'):
        k.setdefault(r['m'],{})[key]=r['us']
        cases.append(dict(mode=key,**r))
assert len(cases)==12 and all(len(ms)==2 for ms in k.values())
selected=read(src/'tpcheck18/atp2/choice.json')
assert all(selected['pair'][str(m)]==min(ms,key=ms.get) for m,ms in k.items())
pilot=[]
for f in sorted(src.glob('tp2*/gpu0/pilot_*/pilot.json')):
    for row in read(f):
        pilot.append(dict(service=f.parts[-4],bucket=f.parts[-2],**row))
records={'operators.csv':as_csv(cases),'preheat_only.csv':as_csv(pilot)}
for p in src.rglob('*'):
    if not p.is_file() or p.suffix not in ('.log','.json','.csv','.py'):continue
    if p.name=='start.json':
        d=read(p)
        assert set(d)=={'begin','env','argv','pid'}
        assert not any(any(s in key.lower() for s in ('password','secret','auth','api_key')) for key in d['env'])
    records['data/'+p.relative_to(src).as_posix()]=p.read_bytes()
for f in [*here.glob('*.py'),here/'README.md']:
    records['source/'+f.name]=f.read_bytes()
records['SHA256SUMS']=''.join(f'{sha(v)}  {k}\n' for k,v in sorted(records.items())).encode()
with zipfile.ZipFile(output,'w',compression=zipfile.ZIP_DEFLATED) as z:
    for name,value in records.items():z.writestr(name,value)
with zipfile.ZipFile(output) as z:
    assert z.testzip() is None
    for line in z.read('SHA256SUMS').decode().splitlines():
        h,f=line.split('  ',1)
        assert sha(z.read(f))==h
print(len(records)-1,'verified files,',len(cases),'operator measurements,',len(pilot),'preheat rounds')
