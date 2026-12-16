"""CPU-only replay of model source and exact Core staging methods with fake UVA storage."""
from __future__ import annotations
import ast, os, sys, time, statistics
from pathlib import Path
from types import SimpleNamespace as NS
from typing import cast
SupportsMRoPE=object
from array import array
import numpy as np

root=Path(__file__).resolve().parent
M=Path(os.getenv('HY4_FLASH_PATH', Path(__file__).resolve().parents[2] / 'adapter_extension/src/hcu_vllm_das/models/hy_v4_flash'))
os.environ.update(HIP_VISIBLE_DEVICES='',CUDA_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='')
try:
    import torch
except ImportError:
    class X(np.ndarray):
        def repeat(self, a,b):return np.tile(np.asarray(self),(a,b))
    torch=NS(Tensor=X,int32=np.int32,long=np.int64, arange=lambda n:np.arange(n).view(X), tensor=lambda t,dtype:np.asarray(t,dtype=dtype))
    core=root.parents[3]/'review_20261215/eplb_flash/core/vllm'
else:
    import importlib.util
    torch.set_num_threads(1)
    core=Path(importlib.util.find_spec("vllm").origin).parent
print('Core',core, 'device CPU')
def pick(path,names):
    node=ast.parse(path.read_text())
    node.body=[b for b in node.body if getattr(b,'name',None) in names]
    assert len(node.body)==len(names)
    for n in node.body:
        if n.name=='_enable_text_mrope':
            n.body=[b for b in n.body if not isinstance(b,ast.ImportFrom)]
    exec(compile(node,str(path),'exec'),globals())
pick(core/'v1/worker/gpu/buffer_utils.py',{'UvaBufferPool','StagedWriteTensor'})
pick(core/'v1/worker/gpu/mm/rope.py',{'RopeState'})
pick(M/'vl_model.py',{'get_mrope_input_positions'})
pick(M/'model_state.py',{'_enable_text_mrope','_PositionBuffer'})
class HYV4FlashVLForConditionalGeneration:
    def get_mrope_input_positions(self,tokens,mm):
        if mm:
            return np.arange(len(tokens))[None,:]+np.arange(3)[:,None]*8,-2
        return get_mrope_input_positions(None,tokens,mm)
class Pool:
    def __init__(self,n):
        self.cpu=self.np=np.empty(n,dtype=np.int32)
    def uva(self,n):return self.np[:n]
def setup(fast):
    r=RopeState.__new__(RopeState)
    r.max_model_len=327680
    r.num_dims=3
    r.prefill_delta=NS(np=np.zeros(6,dtype=np.int32))
    w=r.prefill_positions=StagedWriteTensor.__new__(StagedWriteTensor)
    w.dtype=torch.int32
    w._staged_write_indices=[];w._staged_write_starts=[];w._staged_write_cu_lens=[]
    w._staged_write_contents=[];w._staged_write_max_len=0
    b=w.write_contents=UvaBufferPool.__new__(UvaBufferPool)
    b.max_concurrency=2;b._curr=0;b._uva_bufs=[Pool(3*r.max_model_len*3) for _ in range(2)]
    if fast:assert _enable_text_mrope(r,model)
    return r
def execute(r,requests):
    w=r.prefill_positions
    start=time.perf_counter()
    for i,t,mm in requests:r.init_prefill_positions(i,model,t,mm_features=mm)
    dst=w.write_contents.copy_to_uva(w._staged_write_contents)
    meta=(w._staged_write_indices[:],w._staged_write_starts[:],w._staged_write_cu_lens[:],w._staged_write_max_len)
    w.clear_staged_writes()
    return (time.perf_counter()-start)*1000,dst,meta,r.prefill_delta.np.copy()
model=HYV4FlashVLForConditionalGeneration()
a,b=setup(False),setup(True)
def compare(batch):
    t0,x,m,d=execute(a,batch);t1,y,m2,d2=execute(b,batch)
    assert m==m2 and np.array_equal(x,y) and np.array_equal(d,d2)
    return [t0,t1]
for n in [1,105985,309249,327680]:
    timings=np.array([compare([(4,[103]*n,[])]) for _ in range(4)])
    print('text',n,'median stage ms, original/fast',np.median(timings,axis=0))
for batch in [[(3,[101]*105985,[]),(4,[106]*9,[1])],[(4,[6]*309249,[]),(3,[7]*103,[1])],[(1,[],[]),(3,[88]*7,[])]]:
    compare(batch)
assert b.prefill_delta.np[3]==0
q=setup(False)
q.prefill_positions.write_contents=None
assert not _enable_text_mrope(q,model)
assert not _enable_text_mrope(a,None)
print('PASS for same-length and mixed-input staging, queue metadata, request slot reuse, delta reset, and non-UVA fallback')
