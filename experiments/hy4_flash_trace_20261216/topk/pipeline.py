"""CPU-offline source only. Synthetic producer scratch -> exact Top511 isolated microbenchmark."""
from bench import torch,triton,op,native,args,dev,capture,measure,prepare,json
from hcu_adapter.kernels._paged_mqa_mask_triton import owned_logits_mask
import triton.language as tl

@triton.jit
def _live_and_lengths(X, Upper, S, L, O, WIDTH:tl.constexpr, XROW:tl.constexpr,
                      PITCH:tl.constexpr, BLOCK:tl.constexpr):
    row=tl.program_id(1).to(tl.int64)
    n=tl.maximum(0,tl.minimum(tl.load(Upper+row),WIDTH))
    block=tl.program_id(0)
    if block==0:
        tl.store(L+row,n)
        tl.store(O+row,0)
    if block*BLOCK<n:
        col=block*BLOCK+tl.arange(0,BLOCK)
        x=tl.load(X+row*XROW+col,col<n,other=-float('inf'))
        bits=x.to(tl.uint32,bitcast=True)
        negative=(bits & 0x80000000)!=0
        zero=(bits & 0x7fffffff)==0
        nan=(bits & 0x7fffffff)>0x7f800000
        mapped=tl.where(nan,0x7f800000,tl.where(zero,0x80000000,tl.where(negative,bits,bits-1)))
        tl.store(S+row*PITCH+col,mapped.to(tl.float32,bitcast=True),col<n)

def test(rows,width,live):
    assert 0<rows<=192 and 512<=width<=262144 and 512<=live<=width
    # Synthetic producer writes valid prefix only. Poison all other columns with NaN.
    x=torch.randn((rows,width),device=dev,dtype=torch.float32)
    bounds=torch.full((rows,),live,device=dev,dtype=torch.int32)
    row_lengths=bounds.clone()
    pitch=(width+3)//4*4
    assert x.stride(1)==1 and bounds.is_contiguous()
    def base():
        t=owned_logits_mask(x,row_lengths)
        out=op.select_indexpool_groups(t,bounds,511)
        assert out is not None
        return out
    def direct():
        # Only in this isolated test, where x is owned, retained and has unit inner stride.
        return op.select_indexpool_groups(x,bounds,511)
    def fused(block,warps):
        s=torch.empty((rows,pitch),device=dev,dtype=torch.float32)
        l=torch.empty_like(bounds)
        o=torch.empty_like(bounds)
        i=torch.empty((rows,512),device=dev,dtype=torch.int32)
        out=torch.empty((rows,511),device=dev,dtype=torch.int32)
        _live_and_lengths[(triton.cdiv(width,block),rows)](x,bounds,s,l,o,width,x.stride(0),pitch,block,num_warps=warps)
        native(s,l,out_offsets=o,out_indices=i)
        op._indexpool_top511_output[(rows,)](x,i,l,out,width,x.stride(0),num_warps=4)
        return out
    graphs={'mask_plus_select':capture(base),'direct_select':capture(direct)}
    for block,warps in ((1024,4),(2048,4),(4096,4),(4096,8)):
        graphs[f'fuse_{block}_{warps}']=capture(lambda:fused(block,warps))
    def check(name,timed):
        row_lengths.copy_(bounds.clamp(min=1,max=width))
        x.masked_fill_(torch.arange(width,device=dev)[None,:]>=row_lengths[:,None],float('nan'))
        original=base().clone()
        diffs={'repeat':(base()!=original).sum().item()}
        for k,(g,out) in graphs.items():
            g.replay()
            diffs[k]=(out!=original).sum().item()
        cost=measure(graphs) if timed else {}
        print(json.dumps(dict(shape=[rows,width,live],distribution=name,top511_mismatches=diffs,median_us=cost)),flush=True)
    for kind in args.dist.split(','):
        prepare(x,kind)
        bounds.fill_(live)
        check(kind,True)
    for kind in ('normal','naninf','zeros'):
        prepare(x,kind)
        a=[0,1,510,511,512,513,width-1,width,live]
        bounds.copy_(torch.tensor((a*((rows+8)//9))[:rows],device=dev,dtype=torch.int32))
        check('edge_'+kind,False)
    prepare(x,'normal')
    bounds.fill_(live)
    bounds[(2*rows)//3:]=0
    check('padded',True)
if __name__=='__main__':
    s=torch.cuda.Stream()
    with torch.inference_mode(),torch.cuda.stream(s):
        for case in args.cases.split(','):test(*map(int,case.split(':')))
    s.synchronize()
