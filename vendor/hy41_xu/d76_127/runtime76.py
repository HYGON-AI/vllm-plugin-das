"""HY4 static-weight LM head. Never tune, synchronize or mutate source weights during decode."""
from pathlib import Path
import ctypes as C
import json,os,threading
import torch
from .bind76 import ROOT,sha,static_hash,hardware,digest,CHOICES
from .pin import TABLE_SHA, CODE_SHA
P,I=C.c_void_p,C.c_int
N,K=120832,3072
_GUARD=threading.Lock()
def checked(status):
    if status:raise RuntimeError(f"D76 native status {status}")
def version(w):
    return None if w.is_inference() else w._version
def load_library(provider):
    assert provider in ('roc','lt')
    lib=C.CDLL(str(ROOT/(provider+'.so')))
    lib.d74_create.argtypes=[P,I,I,P,C.c_size_t,P]
    lib.d74_query.argtypes=[P,P,P,P,P,P]
    lib.d74_run.argtypes=[P,P,P,P,I]
    lib.d74_close.argtypes=[P]
    lib.d74_close.restype=None
    if provider=='lt':
        lib.d74_name.argtypes=[P,I]
        lib.d74_name.restype=C.c_char_p
    return lib
def load_table():
    path=ROOT/'table.json'
    if sha(path)!=TABLE_SHA or digest({n:sha(ROOT/n) for n in CODE_SHA['files']})!=CODE_SHA['digest']:
        raise RuntimeError('D76 invalid table or code hash')
    table=json.loads(path.read_text())
    if table['version']!=76 or digest(static_hash())!=table['sha256'] or hardware()!=table['hardware']:
        raise RuntimeError('D76 mismatched runtime, GPU or library fingerprint')
    found={}
    for rec in table['mapping']:
        m=rec['m']
        if m in found or m not in CHOICES or rec['layout'] not in ('NN','TN') or rec['provider'] not in ('torch','roc','lt'):
            raise RuntimeError('D76 invalid row')
        if rec['provider']!='torch' and (rec['exact']<1 or rec['pct']<0 or rec['us']>=rec['torch_us']):
            raise RuntimeError('D76 invalid measurement')
        found[m]=rec
    return found
class Head:
    def __init__(self,w,packed=None):
        if torch.cuda.is_current_stream_capturing():raise RuntimeError("D76 preflight inside capture")
        self.table=load_table()
        self.source=w
        self.ptr=w.data_ptr()
        self.ver=version(w)
        self.stream=torch.cuda.current_stream().cuda_stream
        self.workspace=torch.empty(64<<20,dtype=torch.uint8,device=w.device)
        self.packed=packed if packed is not None else w.t().contiguous()
        self.lib={p:load_library(p) for p in ('roc','lt') if any(r['provider']==p for r in self.table.values())}
        self.plans={}
        self.seen=set()
        self.preflight()
        torch.cuda.current_stream().synchronize()
    def preflight(self):
        gen=torch.Generator(device=self.source.device).manual_seed(7611)
        for m,rec in self.table.items():
            provider=rec['provider']
            if provider=='torch':continue
            lib=self.lib[provider]
            idx=rec['idx']
            pack=rec['layout']=='NN'
            w=(self.packed if pack else self.source).data_ptr()
            plan=P()
            checked(lib.d74_create(C.byref(plan),m,int(pack),self.workspace.data_ptr(),self.workspace.numel(),self.stream))
            self.plans[m]=(lib,plan,w,idx)
            x=torch.randn((m,K),device=self.source.device,dtype=torch.float32,generator=gen).bfloat16()
            y=torch.empty((m,N),device=x.device,dtype=torch.float32)
            args=(plan,w,x.data_ptr(),y.data_ptr())
            n=I()
            checked(lib.d74_query(*args,None,C.byref(n)))
            if not 0<=n.value<200000:raise RuntimeError("D76 malformed solution count")
            ids=(I*n.value)()
            if n.value:checked(lib.d74_query(*args,ids,C.byref(n)))
            if idx not in ids and not(provider=='roc' and idx==-1):
                raise RuntimeError(f"D76 plan {m} {idx} unsupported")
            if provider=='lt' and lib.d74_name(plan,idx).decode(errors='replace')!=rec['kernel']:
                raise RuntimeError("D76 Lt kernel name changed")
            checked(lib.d74_run(*args,idx))
            ref=torch.mm(x,self.source.t(),out_dtype=torch.float32)
            if not torch.equal(y.view(torch.int32),ref.view(torch.int32)):
                raise RuntimeError(f"D76 preflight mismatch {m} {idx}")
        print(f"D76_READY sha={TABLE_SHA} verified={len(self.plans)} rows={len(self.table)} FP32_BITS_OK",flush=True)
    def compatible(self,x,w):
        return (w is self.source and w.data_ptr()==self.ptr and version(w)==self.ver and
                torch.cuda.current_stream().cuda_stream==self.stream and x.data_ptr()%16==0)
    def project(self,x):
        m=x.shape[0]
        lib,plan,w,idx=self.plans[m]
        y=torch.empty((m,N),dtype=torch.float32,device=x.device)
        checked(lib.d74_run(plan,w,x.data_ptr(),y.data_ptr(),idx))
        key=(m,torch.cuda.is_current_stream_capturing())
        if key not in self.seen:
            rec=self.table[m]
            print(f"D76_HIT capture={torch.cuda.is_current_stream_capturing()} m={m} {rec['provider']} {rec['layout']} idx={idx}",flush=True)
            self.seen.add(key)
        return y
    def close(self):
        # Only for teardown at quiescence after graphs have been released.
        for lib,plan,_,_ in self.plans.values():lib.d74_close(plan)
        self.plans.clear()
def mm76(x,head):
    w=head.weight
    if (torch.is_grad_enabled() or not x.is_cuda or not x.is_contiguous()
        or x.ndim!=2 or x.shape[1]!=K or x.dtype!=torch.bfloat16
        or w.dtype!=torch.bfloat16 or not w.is_contiguous()
        or tuple(w.shape)!=(N,K) or x.device!=w.device or x.device.index!=torch.cuda.current_device()):
        return torch.mm(x,w.t(),out_dtype=torch.float32)
    stream=torch.cuda.current_stream().cuda_stream
    states=getattr(head,'_d76_local',None)
    capturing=torch.cuda.is_current_stream_capturing()
    if states is None and not capturing:
        with _GUARD:
            states=getattr(head,'_d76_local',None)
            if states is None:
                first=Head(w)
                states={stream:first}
                head._d76_local=states
    if states:
        first=next(iter(states.values()))
        if w is not first.source or w.data_ptr()!=first.ptr or version(w)!=first.ver:
            raise RuntimeError("Reloading LM weights requires a fresh worker")
        if stream not in states and not capturing and len(states)<3:
            with _GUARD:
                if stream not in states:
                    states[stream]=Head(w,first.packed)
        state=states.get(stream)
        if state is not None and x.shape[0] in state.plans and state.compatible(x,w):
            return state.project(x)
    return torch.mm(x,w.t(),out_dtype=torch.float32)
