import sys,os,ctypes as C, json,statistics as stats
import torch
from safetensors import safe_open
I,P=C.c_int,C.c_void_p
N,K=120832,3072
from bind76 import sizes,static_hash,digest,hardware
rows=sizes(sys.argv[2])
lib=sys.argv[1] if len(sys.argv)>1 else "roc"
assert lib in ("roc","lt")
L=C.CDLL("./"+lib+".so")
L.d74_create.argtypes=[P,I,I,P,C.c_size_t,P]
L.d74_query.argtypes=[P,P,P,P,P,P]
L.d74_run.argtypes=[P,P,P,P,I]
L.d74_close.argtypes=[P]
L.d74_close.restype=None
if lib=="lt":
    L.d74_name.argtypes=[P,I]
    L.d74_name.restype=C.c_char_p
def log(event,**kw):
    print(json.dumps(dict(event=event,provider=lib,**kw),ensure_ascii=False),flush=True)
def check(err):
    if err:raise RuntimeError("native status %d"%err)
def bits(a,b):
    return torch.equal(a.view(torch.int32),b.view(torch.int32))
def capture(f):
    for _ in range(2):f()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):f()
    return g
def time_us(f,reps=4):
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    for _ in range(reps):f()
    b.record()
    b.synchronize()
    return round(1000*a.elapsed_time(b)/reps,3)
def trial(rows,pack,w,t,ws):
    torch.manual_seed(7600+rows)
    p=P()
    x=torch.empty((rows,K),dtype=torch.bfloat16,device="cuda")
    y=torch.empty((rows,N),dtype=torch.float32,device="cuda")
    args=[p,t.data_ptr(),x.data_ptr(),y.data_ptr()]
    assert t.is_contiguous() and x.is_contiguous() and w.is_contiguous()
    ctx=dict(m=rows,layout="NN" if pack else "TN")
    ret=L.d74_create(C.byref(p),rows,int(pack),ws.data_ptr(),ws.numel(),torch.cuda.current_stream().cuda_stream)
    if ret:log("create_failed",status=ret,**ctx);return
    def ref():
        return torch.mm(x,w.t(),out_dtype=torch.float32)
    refs=[]
    inputs=[]
    for i,s in enumerate((1.,.03,4.,.2,1.,0.)):
        z=torch.randn(x.shape,device="cuda",dtype=torch.float32).mul_(s).bfloat16()
        if i==3:z[:,::64]=0
        if i==4:z[0,::257]=45
        x.copy_(z)
        inputs.append(z)
        refs.append(ref())
    x.copy_(inputs[0])
    assert torch.isfinite(refs[0]).all() and bits(ref(),refs[0])
    baseline=capture(ref)
    baseline.replay()
    base=time_us(baseline.replay,10)
    count=I()
    ret=L.d74_query(*args,None,C.byref(count))
    if ret:log("query_failed",status=ret,**ctx)
    assert 0<=count.value<200000
    ids=(I*count.value)()
    if count.value:check(L.d74_query(*args,ids,C.byref(count)))
    options=([-1] if lib=="roc" else [])+sorted(set(ids[:count.value]))
    log("start",ids=len(options),torch_us=base,**ctx)
    winners=[]
    for idx in options:
        meta=dict(idx=idx,**ctx)
        if lib=="lt":meta['kernel']=L.d74_name(p,idx).decode(errors="replace")
        def run():check(L.d74_run(*args,idx))
        x.copy_(inputs[0])
        y.fill_(float('nan'))
        ret=L.d74_run(*args,idx)
        if ret:log("unsupported",status=ret,**meta);continue
        if not bits(y,refs[0]):
            log("inexact",mismatch=int((y.view(torch.int32)!=refs[0].view(torch.int32)).sum()),
                max_abs=float((y-refs[0]).abs().max()),**meta)
            continue
        graph=capture(run)
        for k,(inp,reference) in enumerate(zip(inputs,refs)):
            x.copy_(inp)
            y.fill_(float('nan'))
            run()
            if not bits(y,reference):log("bad_eager",input=k,**meta);break
            y.fill_(float('nan'))
            graph.replay()
            if not bits(y,reference):log("bad_graph",input=k,**meta);break
        else:
            x.copy_(inputs[0])
            native=[]
            control=[]
            for j in range(5):
                if j%2==0:control.append(time_us(baseline.replay))
                native.append(time_us(graph.replay))
                if j%2:control.append(time_us(baseline.replay))
            if not bits(y,refs[0]):
                log("unstable",**meta)
            else:
                us=stats.median(native)
                bu=stats.median(control)
                result=dict(us=us,torch_us=bu,delta_us=round(bu-us,3),pct=round(100*(1-us/bu),2),native=native,control=control,**meta)
                log("exact",**result)
                winners.append(result)
        del graph
    torch.cuda.synchronize()
    L.d74_close(p)
    log("best",exact=len(winners),winner=min(winners,key=lambda t:t['us']) if winners else None,**ctx)
def main():
    assert os.environ["D76_EXPLICIT_MICRO"]=="1"
    torch.manual_seed(7400)

    from pathlib import Path
    root=Path(os.environ["HY4_MODEL_ROOT"])
    index=json.loads((root/"model.safetensors.index.json").read_text())
    file=(root/index["weight_map"]["lm_head.weight"]).resolve(strict=True)
    if file.parent!=root.resolve() or file.suffix!=".safetensors":
        raise ValueError(file)
    with safe_open(file,framework="pt",device="cpu") as f:
        full=f.get_tensor("lm_head.weight")
        assert full.shape==(120832,K) and full.dtype==torch.bfloat16
        w=full[:N].contiguous().cuda()
    assert tuple(w.shape)==(N,K) and w.dtype==torch.bfloat16
    log("meta",rows=rows,hardware=hardware(),sha256=digest(static_hash()),weight_bytes=w.nbytes)
    ws=torch.empty(64<<20,dtype=torch.uint8,device="cuda")
    packed=w.t().contiguous()
    for m in rows:
        for pack in (0,1):
            trial(m,pack,w,packed if pack else w,ws)
    log("done")
if __name__=="__main__":
    with torch.inference_mode(),torch.cuda.stream(torch.cuda.Stream()):main()
