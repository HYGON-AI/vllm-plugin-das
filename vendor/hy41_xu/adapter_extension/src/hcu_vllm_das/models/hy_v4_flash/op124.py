"""Prepare logical SWA output and a separate private FlashMLA physical index array."""
import torch,triton
import triton.language as tl
@triton.jit
def _window124(Out,Starts,Lens,Req,Table,Physical,NumSegments,Actual,TB,TC,TS,
               PAGE:tl.constexpr,STRIDE:tl.constexpr):
    row=tl.program_id(0)
    seq=tl.arange(0,64)
    ends=tl.load(Starts+seq+1,seq<NumSegments,0)
    owner=tl.sum(((seq<NumSegments)&(ends<=row)).to(tl.int32),0)
    live=(owner<NumSegments)&(row<Actual)
    stop=tl.load(Starts+owner+1,live,0)
    length=tl.load(Lens+owner,live,0)
    logical=length-stop+row
    c=tl.arange(0,512)
    key=logical-511+c
    valid=live&(logical>=0)&(key>=0)
    tl.store(Out+row*2048+c,tl.where(valid,key,-1))
    tl.store(Out+row*2048+c+512,tl.full((512,),-1,tl.int32))
    tl.store(Out+row*2048+c+1024,tl.full((512,),-1,tl.int32))
    tl.store(Out+row*2048+c+1536,tl.full((512,),-1,tl.int32))
    idx=tl.load(Req+row)
    page=key//PAGE
    ok=valid&(page<TC)&(idx>=0)&(idx<TB)
    block=tl.load(Table+idx*TS+page,ok,0)
    tl.store(Physical+row*512+c,tl.where(ok,block*STRIDE+(key%PAGE),-1))
def pair(out,starts,lens,actual,req,table,page,stride,warps):
    assert out.ndim==2 and out.is_contiguous() and out.shape[1]==2048
    assert req.is_contiguous() and req.shape==(out.shape[0],) and table.ndim==2 and table.stride(1)==1
    assert out.dtype==req.dtype==starts.dtype==lens.dtype==table.dtype==torch.int32
    assert 2<=starts.numel()<=65 and starts.is_contiguous() and lens.is_contiguous() and lens.numel()>=starts.numel()-1
    assert page in (64,128,256) and stride>=page and stride%64==0
    tmp=out.new_empty((1,out.size(0),512))
    if out.size(0):
        _window124[(out.size(0),)](out,starts,lens,req,table,tmp,starts.numel()-1,actual,table.size(0),table.size(1),table.stride(0),page,stride,num_warps=warps)
    return tmp


from vllm.forward_context import get_forward_context

def token_key(out,req,table,page,stride):
    return (out.device,out.data_ptr(),req.data_ptr(),table.data_ptr(),table.shape,table.stride(),
            page,stride,torch.cuda.current_stream(out.device).cuda_stream)

def prepare124(prefix,out,meta):
    if not torch.cuda.is_current_stream_capturing() or out.shape!=(48,2048) or not out.is_contiguous():return False
    if meta.num_actual_tokens!=48 or getattr(meta,'num_decode_tokens',0)!=48:return False
    if getattr(meta,'compact_prefill',None) is not None:return False
    page=meta.block_size
    if page not in (64,128,256):return False
    ctx=get_forward_context()
    starts=meta.query_start_loc
    lens=meta.seq_lens
    req=meta.req_id_per_token[:48]
    table=meta.block_table
    if (req.shape!=(48,) or req.dtype!=torch.int32 or not req.is_contiguous()
        or table.ndim!=2 or table.dtype!=torch.int32 or table.stride(1)!=1
        or starts.ndim!=1 or lens.ndim!=1 or not (2<=starts.numel()<=65)
        or lens.numel()<starts.numel()-1 or not lens.is_contiguous() or not starts.is_contiguous()
        or not all(x.dtype==torch.int32 and x.device==out.device for x in (starts,lens,req,table))):return False
    stride=64
    if page!=64:
        layer=ctx.no_compile_layers.get(prefix)
        t=getattr(layer,'kv_cache',None)
        if not isinstance(t,torch.Tensor) or t.ndim!=3 or t.shape[1]!=page or t.shape[2]!=656 or t.stride(0)%656:return False
        stride=t.stride(0)//656
        if stride<page or stride%64:return False
    y=pair(out,starts,lens,48,req,table,page,stride,4)
    ctx.additional_kwargs['_d124_private']=(token_key(out,req,table,page,stride),y,prefix)
    return True

_seen124=set()
def get124(out,req,table,page,stride):
    if not torch.cuda.is_current_stream_capturing():return None
    item=get_forward_context().additional_kwargs.pop('_d124_private',None)
    if item is None or item[0]!=token_key(out,req,table,page,stride):return None
    if item[2] not in _seen124:
        _seen124.add(item[2])
        print('D124_WINDOW_M48',page,stride,item[2],flush=True)
    return item[1]

