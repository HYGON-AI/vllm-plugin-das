# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual dispatch, including recording and synchronization, on CPU."""
from pathlib import Path
from types import SimpleNamespace as NS
from contextlib import nullcontext
import ast,sys,os,functools
from gate30 import ATTN
tree=ast.parse((Path(sys.argv[1])/ATTN).read_text())
fns=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('_gate_attention_impl','_gate_stream','_gate30_equal_stream','_gate30_policy')]
assert len(fns)==4
class FlashWindowIndexer:window=512
class Stream:
    def __init__(self,device,priority):self.priority=priority
    def wait_stream(self,other):events.append(('wait',self.priority,other.priority))
class Tensor:
    def __init__(self,r):self.shape=(r,3072);self.device='test'
    def record_stream(self,s):events.append(('record',s.priority))
def att(*a):
    events.append('att')
    if failure:raise ValueError('test')
cuda=NS(Stream=Stream,current_stream=lambda d:Stream(d,7),stream=lambda s:nullcontext(),is_current_stream_capturing=lambda:capture)
ns=dict(torch=NS(cuda=cuda,Tensor=Tensor),FlashWindowIndexer=FlashWindowIndexer,os=os,lru_cache=functools.lru_cache,
        _flash_attention_owner=lambda _:owner,_write_linear_gate=lambda *args:events.append('gate'),_GATE30_SEEN=set())
exec(compile(ast.Module(body=fns,type_ignores=[]),'check','exec'),ns)
count=0
for mode in ('default','serial','equal'):
    ns['_GATE30']=mode
    for rows in (0,128,1023,1024,10208,10240,10241):
        for capture in (True,False):
            for kind in ('swa','dsa','other','off'):
                for failure in (False,True):
                    owner=NS(indexer=FlashWindowIndexer() if kind!='other' else None,num_local_heads=32 if kind=='dsa' else 64,
                             is_window_layer=kind!='dsa',_gate29=kind!='off',_indexer_and_attn=att)
                    active=kind=='swa' and 1024<=rows<=10240 and not capture
                    events=[];t=Tensor(rows)
                    try:ns['_gate_attention_impl'](t,t,t,t,t,t,t,t,'test')
                    except ValueError as exc:assert failure and str(exc)=='test'
                    if capture or rows<1024 or (active and mode=='serial'):
                        expected=['att']+([] if failure else ['gate'])
                    else:
                        p=0 if active and mode=='equal' else -1
                        expected=[('wait',p,7),('record',p),('record',p),'gate','att',('wait',7,p)]
                    assert events==expected,(events,expected)
                    count+=1
print('dispatch checks',count)
