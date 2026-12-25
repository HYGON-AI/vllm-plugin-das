# SPDX-License-Identifier: Apache-2.0
import ctypes as ct
import os
import torch

P=ct.c_void_p
I=ct.c_int

class Pages(ct.Structure):
    _fields_=[('main',P),('tail',P),('win',P),('t',I),('n',I)]

path = os.environ.get("GLM54_DECODE_LIB") or "./lib/glm54_decode_fp8.so"
if not os.path.isfile(path):
    raise FileNotFoundError(f"Missing GLM54 decode library {path}. Run build_kernels.sh.")
lib = ct.CDLL(os.path.abspath(path))
lib.first.argtypes=[Pages,P,P,P,P]
lib.second.argtypes=[Pages,P,P,P,P,P]

def descriptor(main,tail,n,win):
    if not (1024<=n<=1151 and len(main)>=896 and len(tail)>=n-896):
        raise ValueError("invalid expanded bank extent")
    if win is not None and len(win)!=128:
        raise ValueError("invalid SWA extent")
    return Pages(main.data_ptr(),tail.data_ptr(),win.data_ptr() if win is not None else None,
                 n,n+(128 if win is not None else 0))


class Work:
    """One stream, one caller. Output aliases y and expires at the next call."""
    def __init__(self,n):
        if not 1024<=n<1280 or 1223<=n<=1243:
            raise ValueError("unsupported GEMM reduction order")
        self.n=n
        self.s=torch.empty(64,1,n,device='cuda',dtype=torch.float32)
        self.p=torch.empty_like(self.s)
        self.tmp=self.s.new_empty(8,16384)
        self.y=self.s.new_empty(1,16384,dtype=torch.bfloat16)
        self.ptrs=torch.empty(n,device='cuda',dtype=torch.int64)
        self.addr=self.ptrs.data_ptr()
        self.st=torch.cuda.current_stream().cuda_stream
        self.a=self.s.data_ptr()
        self.b=self.p.data_ptr()
        self.c=self.tmp.data_ptr()
        self.d=self.y.data_ptr()
    def qk(self,pg,q):
        if lib.first(pg,q.data_ptr(),self.a,self.st,self.addr):raise RuntimeError('qk')
    def sm(self):
        torch.softmax(self.s,-1,out=self.p)
    def pv(self,pg):
        if lib.second(pg,self.b,self.c,self.d,self.st,self.addr):raise RuntimeError('pv')
    def run(self,pg,q):
        if (pg.n!=self.n or q.data_ptr()%16 or q.shape!=(1,64,256) or not q.is_contiguous() or
                q.dtype!=torch.bfloat16 or q.device!=self.s.device or
                torch.cuda.current_stream().cuda_stream!=self.st):
            raise ValueError("incompatible query, length or stream")
        self.qk(pg,q)
        self.sm()
        self.pv(pg)
        return self.y

from .. import glm54_ops as ops
lib.single.argtypes=[P]*7

def append(z,pair,out):
    w,c=pair
    a,r=ops.quant(z[:,:512])
    if lib.single(a.data_ptr(),w.data_ptr(),r.data_ptr(),c.data_ptr(),z.data_ptr(),
                  out.data_ptr(),torch.cuda.current_stream().cuda_stream):
        raise RuntimeError('single')

def attention(works,q,main,tail,n,win):
    total=n+(128 if win is not None else 0)
    if 1223<=total<=1243:
        # This subrange dispatches a different BLAS reduction. Preserve SDPA.
        rows=torch.cat((main[:896],tail[:n-896]))
        from ..glm54_parallel import attend
        return attend(q,rows,torch.tensor([n-1],device=q.device),None,win)
    key=(total,torch.cuda.current_stream().cuda_stream)
    if key not in works:
        works[key]=Work(total)
    return works[key].run(descriptor(main,tail,n,win),q)
