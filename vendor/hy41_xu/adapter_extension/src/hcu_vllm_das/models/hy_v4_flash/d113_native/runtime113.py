# Only M12 receives the alternate layout, with all other rows passed to D78.
import hashlib,json
from pathlib import Path
import torch,triton
from .exact113 import packed,run
from .pin113 import HASHES
p=Path(__file__).resolve().parent
for f,sha in HASHES.items():
    if hashlib.sha256((p/f).read_bytes()).hexdigest()!=sha:raise RuntimeError(f'D113 hash {f}')
plan=json.loads((p/'plan113.json').read_text())
assert plan['torch']==str(torch.__version__) and plan['triton']==triton.__version__
picks={(r['k'],r['n']):r['cfg'] for r in plan['rules']}
instances={}
seen=set()
def version(t):return None if t.is_inference() else t._version
def select113(a,b,sa,sb):
    m,k=a.shape
    n=b.shape[1]
    rule=picks.get((k,n))
    if rule is None:return None
    if not (a.is_cuda and a.dtype==b.dtype==torch.float8_e4m3fn and a.is_contiguous()
              and b.stride()==(1,k) and b.shape==(k,n) and b.data_ptr()%16==a.data_ptr()%16==0
              and sa.device==a.device==b.device==sb.device and sa.dtype==sb.dtype==torch.float32
              and sa.numel()==m and sb.numel()==n and sa.is_contiguous() and sb.is_contiguous()
              and torch.cuda.get_device_properties(a.device).gcnArchName.split(':')[0]=='gfx938'
              and not torch.is_grad_enabled()):return None
    key=(a.device.index,b.data_ptr(),k,n)
    if key not in instances:
        if torch.cuda.is_current_stream_capturing():raise RuntimeError('D113 missing packing warmup')
        src=b.t()
        w=packed(src,*rule[:3])
        torch.cuda.current_stream().synchronize()
        instances[key]=(src,version(b),w)
    src,rev,w=instances[key]
    if version(b)!=rev:raise RuntimeError('D113 stale weight bank')
    if m!=12:return None
    out=run(a,w,sa,sb,rule,torch.bfloat16)
    if torch.cuda.is_current_stream_capturing() and key not in seen:
        seen.add(key)
        print('D113_PACKED_M12',k,n,rule,flush=True)
    return out

