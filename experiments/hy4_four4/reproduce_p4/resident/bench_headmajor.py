"""Compare direct native attention stores through the deployed Core Value BMM."""
from pathlib import Path
if not __debug__:raise RuntimeError("Assertions required")
import hashlib,json,sys,os,random,ctypes as C,statistics as st
from bench import make_inputs
from build import SYMBOL,digest
import torch
B=Path(__file__).resolve().parent
PINS31={64:'1c443f9b0739ede49eb4f79dd7c9fe34751dc75c5a83ce103baa3ecd212eb4ff',32:'e161494e65f9d06cf86cb4e82e62769932f40059f1e379a3b382d6f546beac22'}
def setup(h):
    base=Path(sys.argv[2])/('swa_hot' if h==64 else 'dsa_hot')/('lib'+SYMBOL[h]+'.so')
    pins={32:'3fefe996b8d83072481d8e3a256445a9662148e7108e6b91792753e8c2bfe9d6',
          64:'ba60d72b70f621302a46dd62709aeb0b1e8ba2b9b9297409b9790423e16efd40'}
    libs=[]
    for i,(path,sha) in enumerate(((base,pins[h]),(Path(sys.argv[3])/f'h{h}/pitch_mla.so',PINS31[h]))):
        assert digest(path)==sha
        lib=C.CDLL(str(path),mode=C.RTLD_LOCAL)
        op=getattr(lib,SYMBOL[h]+('_headmajor' if i else ''))
        op.restype=C.c_int
        op.argtypes=[C.c_void_p]*7+[C.c_int]*(8 if i or h==32 else 7)+[C.c_float,C.c_void_p]
        libs.append((lib,op))
    return libs
def case(n,h,locality,split,handlers):
    q,kv,idx,sink=make_inputs(torch,h,n,locality,h==32)
    cfg={'device':'cuda','dtype':torch.bfloat16}
    r=random.Random(20261228+h+n)
    oldbuf=torch.full((n*h*512+1024,),-123.,**cfg)
    newbuf=torch.full_like(oldbuf,-123.)
    a=oldbuf[512:-512].view(n,h,512)
    b=newbuf[512:-512].view(h,n,512).transpose(0,1)
    weights=torch.randn((h,448,512),**cfg)
    weight=weights[:,192:,:].transpose(1,2)
    arrays=[];ops=[]
    for test,x in enumerate([a,b]):
        y=torch.full((n+2,h,256),-123.,**cfg)
        z=y[1:-1].transpose(0,1)
        lse=torch.empty(n,h,dtype=torch.float32,device='cuda')
        mx=torch.empty_like(lse)
        arrays.append((x,y,lse,mx))
        calls=[]
        for i,j in [(0,n)] if not split else [(0,split),(split,n)]:
            arg=[t[i].data_ptr() if k in (0,2,4,5,6) else t.data_ptr() for k,t in enumerate((q,kv,idx,sink,x,lse,mx))]
            arg += [j-i,h,kv.size(0),q.stride(0),q.stride(1),kv.stride(0),idx.stride(0)]
            if test or h==32:arg.append(x.stride(1 if test else 0))
            arg.extend([576**-.5,torch.cuda.current_stream().cuda_stream])
            calls.append(arg)
        def launch(fn=handlers[test][1],args=calls):
            for k in args:
                status=fn(*k)
                if status:raise RuntimeError(status)
        def chain(launch=launch,x=x,z=z):
            launch()
            torch.bmm(x.view(-1,h,512).transpose(0,1),weight,out=z)
        ops.append((launch,chain))
    for rev in range(2):
        if rev:
            q.mul_(.75);kv.add_(.03125)
            idx[0].fill_(-1);idx[-1,0]=0
        for i in (0,1):
            for t in arrays[i]:
                if t is arrays[i][1]: t=t[1:-1]
                t.fill_(float('nan'))
            ops[i][1]()
        torch.cuda.synchronize()
        for j,(src,dst) in enumerate(zip(*arrays)):
            if not torch.equal(src.view(torch.int16 if src.dtype==torch.bfloat16 else torch.int32),
                               dst.view(torch.int16 if dst.dtype==torch.bfloat16 else torch.int32)):
                raise RuntimeError((n,h,locality,rev,j,'bit mismatch'))
            assert not torch.isnan(dst).any().item()
        for t in (oldbuf,newbuf):
            assert (t[:512]==-123).all() and (t[-512:]==-123).all()
        for _,t,_,_ in arrays:assert (t[0]==-123).all() and (t[-1]==-123).all()
    data=dict(n=n,h=h,locality=locality,split=split,exact=True,guard=True)
    if n<1024:return data
    for k,name in enumerate(('attention','combined')):
        for _ in range(4):
            for pair in ops:pair[k]()
        times=[[],[]]
        for _ in range(9):
            order=[0,1];r.shuffle(order)
            for i in order:
                f=ops[i][k];s,e=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                s.record()
                for _ in range(3):f()
                e.record();e.synchronize()
                times[i].append(s.elapsed_time(e)/3)
        ratios=[b/a for a,b in zip(*times)]
        data[name]={'ms':times,'medians':list(map(st.median,times)),'ratio':st.median(ratios),'wins':sum(v<1 for v in ratios)}
    return data
if __name__=='__main__':
    assert __debug__ and torch.cuda.device_count()==1
    props=torch.cuda.get_device_properties(0)
    assert props.gcnArchName.split(':')[0]=='gfx938' and props.multi_processor_count==64
    free,total=torch.cuda.mem_get_info()
    assert free>9*2**30,free
    torch.cuda.set_per_process_memory_fraction(7.5*2**30/total)
    torch.set_num_threads(1);torch.manual_seed(261228)
    dst=Path(sys.argv[1]);assert not dst.exists()
    table=Path(os.environ['ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH'])
    assert digest(table)=='033ce475ac27d6a11d4bb5915577477b1ed2a66b64ae845c6b934bc0eb7e55b4'
    report=dict(complete=False,operator_only=True,table=digest(table),library=PINS31,cases=[])
    with torch.inference_mode():
        for h in [64,32]:
            lib=setup(h)
            for n,loc,split in [(67,'guard',33),(10222,'window' if h==64 else 'grouped',0 if h==64 else 5526),(10172,'window' if h==64 else 'grouped',0 if h==64 else 5497),(10208,'random',0),*((extra,'window' if h==64 else 'grouped',0 if h==64 else 5000) for extra in [10218,10166,10178]),(10220,'window' if h==64 else 'grouped',0 if h==64 else 5391)]:
                item=case(n,h,loc,split,lib)
                print(h,n,loc,'passed',[(k,v['medians'],v['wins']) for k,v in item.items() if isinstance(v,dict)],flush=True)
                report['cases'].append(item)
                dst.write_text(json.dumps(report,indent=2));torch.cuda.empty_cache()
    report.update(complete=True,peak_bytes=torch.cuda.max_memory_allocated())
    dst.write_text(json.dumps(report,indent=2))
