"""Build in d80 only. Input is a private pre-integrated service copy, preserving D76 and D78."""
import sys,os,shutil,json,hashlib,difflib
from pathlib import Path
d=Path(__file__).resolve().parent
root=d.parent
name=sys.argv[1] if len(sys.argv)>1 else ('ep8s78' if (root/'ep8s78').exists() else 'ep8fp78')
src=root/name
assert src.is_dir() and src.resolve().parent==root
dst=d/'ep8d80'
q=Path('adapter_extension/src/hcu_vllm_das/models/hy_v4_flash')
assert (d/'test.rc').read_text().strip()=='0' and 'D80_PROBE_DONE 128' in (d/'test.log').read_text()
checks=list(map(json.loads,(d/'checks80.jsonl').read_text().splitlines()))
assert len(checks)==128 and len(set((r['op'],r['m']) for r in checks))==128
rules={}
for r in checks:
    if not r.get('exact') or r.get('checks')!=164 or r.get('layers')!=41:continue
    if not r['new']<r['old']:continue
    rules[r['op'],r['m']]=(r['n'],r['k'],r['layout'],r['solution'])
for role in ('router','latent_up','shared_gate_up','shared_down'):
    assert (role,12) in rules
if not dst.exists():
    shutil.copytree(src,dst,symlinks=True)
    (dst/'.base80').write_text(name)
assert (dst/'.base80').read_text()==name and dst.resolve().parent==d
changes={}
def rep(s,a,b):
    assert s.count(a)==1,(s.count(a),a)
    return s.replace(a,b)
s=(src/q/'model.py').read_text()
a="                print('D8_QKV_INPUT_PACK',packed_layers,flush=True)"
changes['model.py']=rep(s,a,a+"""
                from .bind80 import bind as bind80
                bind80(self.model.layers)""")
s=(src/q/'attention.py').read_text()
a='            latent,kv=correction.qkv(hidden_states,self._d8_qkv).split((1024,576),dim=-1)'
changes['attention.py']=rep(s,a,"""            if getattr(self,'_use_d80',False):
                from .bind80 import qkv80
                latent,kv=qkv80(hidden_states,self._d8_qkv).split((1024,576),dim=-1)
            else:
    """+a)
for k in ('roc80.py','bind80.py'):changes[k]=(d/k).read_text()
changes['plan80.py']='RULES='+repr(rules)+'\n'
patch=[]
for fn,s in changes.items():
    path=q/fn
    old=(src/path).read_text() if (src/path).is_file() else ''
    compile(s,str(path),'exec')
    assert not (dst/path).is_symlink()
    (dst/path).write_text(s)
    patch.extend(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='a/'+str(path) if old else '/dev/null',tofile='b/'+str(path)))
(d/'D80.patch').write_text(''.join(patch))
assert (dst/q/'dispatch8.py').read_bytes()==(src/q/'dispatch8.py').read_bytes()
print('D80_READY',dst,len(rules),[k for k in rules if k[1]==12])

