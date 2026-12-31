"""Opt-in static checkpoint dispatcher for Q expansion and linear gate."""
import hashlib,json
from pathlib import Path
import torch,triton
from .kernel78 import DIMS,ROWS,project,pack
from .pin import TABLE_SHA,CODE_SHA
ROOT=Path(__file__).resolve().parent
def file_sha(name):return hashlib.sha256((ROOT/name).read_bytes()).hexdigest()
if file_sha('plan.json')!=TABLE_SHA or any(file_sha(n)!=s for n,s in CODE_SHA.items()):
    raise RuntimeError('D78 code/table hash mismatch')
TABLE=json.loads((ROOT/'plan.json').read_bytes())
META=TABLE['meta']
if META['code']!=file_sha('kernel78.py') or META['torch']!=str(torch.__version__) or META['triton']!=triton.__version__:
    raise RuntimeError('D78 package versions changed')
CONFIG={(r['m'],r['k'],r['n']):tuple(r['cfg']) for r in TABLE['decisions'] if r['cfg']}
PACKED={}
CACHE={}
SEEN=set()
DEVICES=set()
for (m,k,n),cfg in CONFIG.items():
    if cfg[0]!='TN':
        if PACKED.setdefault((k,n),cfg[0])!=cfg[0]:raise RuntimeError('D78 incompatible packing plans')
def version(t):return None if t.is_inference() else t._version
def maybe78(a,b,sa,sb):
    m,k=a.shape
    n=b.shape[1]
    if (k,n) not in DIMS:return None
    cfg=CONFIG.get((m,k,n))
    layout=PACKED.get((k,n))
    if cfg is None and layout is None:return None
    if not (a.dtype==b.dtype==torch.float8_e4m3fn and a.is_cuda and a.device==b.device==sa.device==sb.device
            and a.is_contiguous() and b.shape[0]==k and b.stride()==(1,k) and a.data_ptr()%16==b.data_ptr()%16==0
            and sa.dtype==sb.dtype==torch.float32 and sa.is_contiguous() and sb.is_contiguous()
            and sa.numel()==m and sb.numel()==n and not torch.is_grad_enabled()):
        return None
    if a.device not in DEVICES:
        gpu=torch.cuda.get_device_properties(a.device)
        if gpu.gcnArchName!=META['arch'] or gpu.name!=META['gpu']:return None
        DEVICES.add(a.device)
        print(f"D78_READY sha={TABLE_SHA} configs={len(CONFIG)} packed_mib={TABLE['pack_mib']}",flush=True)
    source=b.t()
    if layout is not None:
        key=(b.device.index,b.data_ptr(),k,n)
        entry=CACHE.get(key)
        if entry is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError('D78 missing packed checkpoint warmup')
            # Explicit handoff to later capture streams. No synchronization in decode.
            view=pack(source,layout)
            torch.cuda.current_stream().synchronize()
            entry=(source,version(b),view)
            CACHE[key]=entry
        if version(b)!=entry[1]:return None
        if cfg is not None and cfg[0]!='TN':
            source=entry[2]
    if cfg is None:return None
    key=(m,k,n)
    out=project(a,source,sa,sb,cfg)
    tag=(a.device.index,key,torch.cuda.is_current_stream_capturing())
    if tag not in SEEN:
        SEEN.add(tag)
        print(f"D78_HIT {key} cfg={cfg} graph={int(tag[2])}",flush=True)
    return out
