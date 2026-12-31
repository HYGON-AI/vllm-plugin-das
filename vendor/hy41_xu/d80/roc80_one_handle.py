"""D80 private rocBLAS dispatch with bounded shape-aware handle reuse.

The rocBLAS solution index is shape-specific. Reusing one handle for all m and
layout values makes ``d74_run`` return status 6 after the first warmup shape.
We therefore retain one handle per qualified shape and share its workspace per
device/stream. With ``ROCBLAS_PRE_TRANSPOSE=0`` this stays within the 96 GiB
card budget while preserving the tuned Xu solution indices.
"""
import os,ctypes as C,torch
from pathlib import Path
from functools import lru_cache
P=C.c_void_p; I=C.c_int
@lru_cache(None)
def lib():
    file=Path(__file__).with_name('roc.so')
    if not file.exists():file=Path('/workspace/d80/roc.so')
    obj=C.CDLL(str(file))
    obj.d74_create.argtypes=[C.POINTER(P),I,I,I,I,I,P,C.c_size_t,P]
    obj.d74_create.restype=I
    obj.d74_reconfigure.argtypes=[P,I,I,I,I,I]
    obj.d74_reconfigure.restype=I
    obj.d74_run.argtypes=[P,P,P,P,I]
    obj.d74_run.restype=I
    obj.d74_close.argtypes=[P]
    obj.d74_close.restype=None
    return obj
@lru_cache(None)
def workspace(dev,stream):
    with torch.inference_mode(False):
        # Keep one stable workspace per stream.  The old implementation retained
        # one 64-MiB tensor for every (shape, stream), multiplying memory at graph
        # warmup.  A single workspace is sufficient because calls on a stream are
        # ordered and the handle is reused.
        return torch.empty(64<<20,dtype=torch.uint8,device=dev)
@lru_cache(None)
def _handle(dev,stream,m,layout,n,k,fp32,solution):
    p=P(); ws=workspace(dev,stream)
    err=lib().d74_create(C.byref(p),int(m),int(layout),int(n),int(k),int(fp32),C.c_void_p(ws.data_ptr()),ws.numel(),C.c_void_p(stream))
    if err: raise RuntimeError('D80 handle create failed '+str(err))
    return p

@lru_cache(None)
def _standard_handle(dev,stream,fp32):
    """One low-memory handle for the 96 GiB diagnostic path.

    This mode deliberately uses rocBLAS' standard solution because a tuned
    solution index cannot be reused after changing the GEMM shape. It is an
    isolation fallback for validating the rest of the service when the
    per-shape tuned plans exhaust device memory.
    """
    p=P(); ws=workspace(dev,stream)
    err=lib().d74_create(C.byref(p),1,1,1,1,int(fp32),C.c_void_p(ws.data_ptr()),ws.numel(),C.c_void_p(stream))
    if err: raise RuntimeError('D80 standard handle create failed '+str(err))
    return p

def handle(dev,stream,m,layout,n,k,fp32,solution):
    if os.getenv('D80_STANDARD','0')=='1':
        p=_standard_handle(dev,stream,bool(fp32))
        err=lib().d74_reconfigure(p,int(m),int(layout=='NN'),int(n),int(k),int(fp32))
        if err: raise RuntimeError('D80 standard shape configure failed '+str(err))
        return p
    return _handle(dev,stream,int(m),int(layout=='NN'),int(n),int(k),bool(fp32),int(solution))

def call(x,t,n,k,layout,solution):
    m=x.shape[0]
    assert x.is_cuda and x.device==t.device and x.is_contiguous() and t.is_contiguous()
    assert x.dtype==t.dtype and x.dtype in (torch.bfloat16,torch.float32) and x.shape==(m,k)
    assert t.shape==((n,k) if layout=='TN' else (k,n))
    stream=torch.cuda.current_stream(x.device)
    p=handle(x.device,stream.cuda_stream,m,layout,n,k,x.dtype==torch.float32,solution)
    y=torch.empty((m,n),device=x.device,dtype=x.dtype)
    run_solution=-1 if os.getenv('D80_STANDARD','0')=='1' else int(solution)
    status=lib().d74_run(p,C.c_void_p(t.data_ptr()),C.c_void_p(x.data_ptr()),C.c_void_p(y.data_ptr()),run_solution)
    if status:raise RuntimeError('D80 launch failed '+str(status))
    return y
