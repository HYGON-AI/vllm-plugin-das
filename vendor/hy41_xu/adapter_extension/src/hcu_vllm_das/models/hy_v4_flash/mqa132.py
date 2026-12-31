"""M48-only selector. Keep model route, transformed score and Top511 semantics."""
import torch,ctypes as C
from . import finish
from functools import lru_cache
T=torch.cuda
@lru_cache(None)
def lib():
    f=C.CDLL('/workspace/d132/kernel132.so').d132_run
    f.argtypes=[C.c_void_p]*7+[C.c_int]*6+[C.c_uint64,C.c_void_p,C.c_void_p,C.c_int]
    f.restype=C.c_int
    return f
def score132(q,k,w,ends,table,owner,N,group,it):
    assert q.shape==(48,16,128) and N in (32768,98304)
    out=torch.empty((48,N),device=q.device,dtype=torch.float32)
    meta=torch.empty((2,48),device=q.device,dtype=torch.int32)
    rc=lib()(*(t.data_ptr() for t in (q,k,w,ends,table,out,owner)),
             table.shape[0],table.stride(0),N,48,16,group,k.stride(0),
             T.current_stream(q.device).cuda_stream,meta.data_ptr(),it)
    if rc:raise RuntimeError(rc)
    return out,meta
def finish132(x,meta,pos,live,y):
    ids=torch.empty((48,512),device=y.device,dtype=torch.int32)
    finish.load()(x,meta[0],out_offsets=meta[1],out_indices=ids)
    finish._finish[(48,)](x,ids,meta[0],pos,live,y,x.size(1),num_warps=4)

_seen=set()
def execute(q,k,w,ends,table,owner,N,pos,live,out,layer):
    g=3 if N==32768 else 6
    assert N in (32768,98304) and q.shape==(48,16,128)
    assert ends.shape==owner.shape==pos.shape==live.shape==(48,)
    assert live.dtype==torch.bool and pos.dtype in (torch.int32,torch.int64)
    assert out.is_contiguous() and out.dtype==torch.int32 and out.shape==(48,2048)
    x,meta=score132(q,k,w,ends,table,owner,N,g,4)
    finish132(x,meta,pos,live,out)
    if T.is_current_stream_capturing() and layer not in _seen:
        _seen.add(layer)
        print("D132_MQA48",N,g,4,len(_seen),flush=True)
