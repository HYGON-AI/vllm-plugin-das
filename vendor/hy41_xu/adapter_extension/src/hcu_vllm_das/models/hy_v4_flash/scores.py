"""IndexPool 16-head ragged scoring. All kernels use the current host process and HIP stream."""
import ctypes
import torch
from functools import lru_cache
@lru_cache(None)
def library():
    lib=ctypes.CDLL('/workspace/mqa19/index19.so')
    f=lib.d8_mqa_run
    f.argtypes=[ctypes.c_void_p]*7+[ctypes.c_int]*6+[ctypes.c_uint64,ctypes.c_void_p]
    f.restype=ctypes.c_int
    return f
def supports(q,k,w,ends,table,owner,N,g):
    if not (q.is_cuda and q.ndim==3 and q.shape[1:] in ((16,128),(32,128))
          and q.is_contiguous() and q.dtype==torch.float8_e4m3fn and 0<q.shape[0]<=128
          and all(x.device==q.device for x in (k,w,ends,table,owner))
          and k.dtype==torch.uint8 and k.ndim==3 and k.shape[1:]==(64,132)
          and k.stride()[1:]==(132,1) and k.stride(0)>=8448 and k.stride(0)%16==0
          and k.data_ptr()%16==0 and q.data_ptr()%16==0
          and w.dtype==torch.float32 and w.shape==q.shape[:2] and w.is_contiguous()
          and ends.dtype==torch.int32 and ends.shape==q.shape[:1] and ends.is_contiguous()
          and owner.shape==ends.shape and owner.dtype==torch.int64 and owner.is_contiguous()
          and table.ndim==2 and table.dtype==torch.int32 and table.stride(1)==1
          and table.shape[0]>0 and table.stride(0)>=table.shape[1] and table.shape[1]*64>=N
          and 0<N<=262144 and N%64==0 and g in (1,2,3,4) and q.shape[0]%g==0
          and (q.shape[1]==16 or g==1)):return False
    return torch.cuda.get_device_properties(q.device).gcnArchName.split(':')[0]=='gfx938'
def score(q,k,w,ends,table,owner,N,g):
    assert supports(q,k,w,ends,table,owner,N,g)
    out=torch.empty((q.size(0),N),device=q.device,dtype=torch.float32)
    rc=library()(*(t.data_ptr() for t in (q,k,w,ends,table,out,owner)),
         table.shape[0],table.stride(0),N,q.size(0),q.size(1),g,k.stride(0),
         torch.cuda.current_stream(q.device).cuda_stream)
    if rc!=0:raise RuntimeError('M16 HIP launch returned '+str(rc))
    return out

