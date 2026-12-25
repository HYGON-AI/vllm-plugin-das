# SPDX-License-Identifier: Apache-2.0
"""Use the installed LightOp ABI only with a supported zero-workspace plan."""
from functools import cache
import torch
from .glm54_ops import quant
from .minimax31_blas_heuristic import default_solution

PREFERRED = {(6144,16384):27220, (6144,2048):27220, (6144,12288):27276,
             (16384,2048):27239, (4096,6144):27155, (2624,6144):27234,
             (24576,6144):27276, (128,6144):27221}


@cache
def solution(device,m,n,k):
    from lightop.minimax31_decode_lt import _library
    lib=_library(None)
    c=torch.ones(n,device=device)
    r=torch.ones(m,device=device)
    args=n,m,k,c.data_ptr(),r.data_ptr()
    plan=lib.create_plan(*args,0)
    if not plan:
        return None
    try:
        ids={lib.solution_id(plan,i) for i in range(lib.plan_count(plan))
             if lib.solution_workspace(plan,i)==0}
        if m==1 and PREFERRED.get((n,k)) in ids:
            return PREFERRED[n,k]
        idx=default_solution(lib,*args)
        return idx if idx in ids else None
    finally:
        lib.destroy_plan(plan)


def prepare(device, shared, *, c4=False):
    # Each LightOp plan lives until process exit, keyed on stream and M/N/K.
    # Bound the supported shapes and allocate before pinning the host archive.
    from lightop.minimax31_decode_lt import warmup
    for m in ((1,128,1024,2048,4096,6144) if c4 else (1,128,1024)):
        for n,k in PREFERRED:
            if n == 128 or (m>1024 and (n==24576 or k==12288)):
                continue  # separate indexer
            idx=solution(device,m,n,k)
            if idx is None:
                continue
            stream=shared if (n,k) in ((4096,6144),(6144,2048)) else torch.cuda.current_stream()
            with torch.cuda.stream(stream):
                warmup(None,device,n,m,k,idx)


def project(x,pair,*,swiglu=False):
    if len(x)>1024:
        return torch.cat([project(tile,pair,swiglu=swiglu) for tile in x.split(1024)])
    real=len(x)
    bucket=1 if real==1 else 128 if real<=128 else 1024
    q,r=quant(x,swiglu=swiglu)
    if real!=bucket:
        q=torch.nn.functional.pad(q,(0,0,0,bucket-real))
        r=torch.nn.functional.pad(r,(0,bucket-real),value=1.)
    return _project(q,r,pair)[:real]


def _project(q,r,pair):
    from lightop.minimax31_decode_lt import project as lt
    w,c=pair
    m,k=q.shape
    if w.shape[1]!=k or c.numel()!=len(w) or not w.is_contiguous():
        raise ValueError("invalid GLM Lt weight")
    idx=solution(q.device,m,len(w),k)
    if idx is not None:
        return lt(None,w,c.flatten(),q,r,idx).view(m,len(w))
    pad=max(32,(m+15)//16*16)-m
    a=torch._int_mm(torch.nn.functional.pad(q,(0,0,0,pad)) if pad else q,w.t())[:m]
    return (a.float()*r[:,None]*c.view(1,-1)).bfloat16()
