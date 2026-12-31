"""Pinned rocBLAS solutions with one serial workspace per device/stream."""
import os,ctypes as C,torch
from pathlib import Path
from functools import lru_cache
P=C.c_void_p;I=C.c_int
@lru_cache(None)
def lib():
    file=Path(__file__).with_name('roc.so')
    if not file.exists():file=Path('/workspace/d80/roc.so')
    obj=C.CDLL(str(file))
    obj.d74_create.argtypes=[P,I,I,I,I,I,P,C.c_size_t,P]
    obj.d74_run.argtypes=[P,P,P,P,I]
    obj.d74_close.argtypes=[P]
    obj.d74_close.restype=None
    return obj
@lru_cache(None)
def workspace(dev,stream):
    with torch.inference_mode(False):
        return torch.empty(64<<20,dtype=torch.uint8,device=dev)
@lru_cache(None)
def handle(dev,stream,m,layout,n,k,fp32):
    p=P()
    ws=workspace(dev,stream)
    err=lib().d74_create(C.byref(p),m,int(layout=='NN'),n,k,int(fp32),ws.data_ptr(),ws.numel(),stream)
    if err:raise RuntimeError('D80 plan failed '+str(err))
    return p
def call(x,t,n,k,layout,solution):
    m=x.shape[0]
    assert x.is_cuda and x.device==t.device and x.is_contiguous() and t.is_contiguous()
    assert x.dtype==t.dtype and x.dtype in (torch.bfloat16,torch.float32) and x.shape==(m,k)
    assert t.shape==((n,k) if layout=='TN' else (k,n))
    stream=torch.cuda.current_stream(x.device)
    p=handle(x.device,stream.cuda_stream,m,layout,n,k,x.dtype==torch.float32)
    y=torch.empty((m,n),device=x.device,dtype=x.dtype)
    status=lib().d74_run(p,t.data_ptr(),x.data_ptr(),y.data_ptr(),solution)
    if status:raise RuntimeError('D80 launch failed '+str(status))
    return y

