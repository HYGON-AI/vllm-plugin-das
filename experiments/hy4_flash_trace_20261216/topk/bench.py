"""One visible GPU only. Synthetic inputs. No service or filesystem operations."""
import sys,os,math,argparse,statistics,random,json
import torch,triton
from hcu_adapter.kernels import indexer_topk_lightop as op
from lightop.fuse_topk_transform import topk_transform_ragged_v2 as native
p=argparse.ArgumentParser()
p.add_argument('--cases',default='18:81920:77312,60:81920:26496',help='rows:width:live, comma separated')
p.add_argument('--dist',default='normal,positive,narrow,quantized,zeros')
p.add_argument('--variants',default='4096:4:1,2048:4:2,1024:4:4,4096:8:4',help='block:warps:grid_multiple')
p.add_argument('--loops',type=int,default=6)
p.add_argument('--reps',type=int,default=7)
args=p.parse_args()
assert torch.cuda.device_count()==1,'Restrict to exactly one visible GPU'
torch.cuda.set_device(0)
torch.manual_seed(6083)
dev='cuda'
sms=torch.cuda.get_device_properties(0).multi_processor_count
print('ENV',op.__file__,torch.__version__,sms,vars(args),flush=True)
def capture(fn):
    for _ in range(3):y=fn()
    torch.cuda.synchronize()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g,stream=torch.cuda.current_stream()):
        for _ in range(args.loops): y=fn()
    g.replay()
    torch.cuda.synchronize()
    return g,y
def measure(gs):
    results={k:[] for k in gs}
    rng=random.Random(27)
    for _ in range(args.reps):
        keys=list(gs)
        rng.shuffle(keys)
        for k in keys:
            g,_=gs[k]
            a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            g.replay()
            a.record()
            for _ in range(3):g.replay()
            b.record()
            b.synchronize()
            results[k].append(a.elapsed_time(b)*1000/(args.loops*3))
    return {k:round(statistics.median(v),3) for k,v in results.items()}
def prepare(z,kind):
    z.normal_()
    if kind=='positive':z.abs_()
    elif kind=='narrow':z.mul_(1e-4).add_(1.)
    elif kind=='quantized':z.mul_(16).round_()
    elif kind=='zeros':z.zero_()
    elif kind=='naninf':z[:,0:3]=float('nan');z[:,8:10]=float('inf');z[:,10:12]=-float('inf');z[:,20:21]=-0.
    elif kind!='normal':raise ValueError(kind)
def trial(rows,width,live):
    assert 0<rows<=192 and 512<=width<=262144 and 512<=live<=width
    x=torch.randn((rows,width),device=dev,dtype=torch.float32)
    upper=torch.full((rows,),live,device=dev,dtype=torch.int32)
    pitch=max(512,(width+3)//4*4)
    lengths=upper.clone()
    scores=torch.empty((rows,pitch),dtype=torch.float32,device=dev)
    offsets=torch.empty_like(lengths)
    indices=torch.empty((rows,512),dtype=torch.int32,device=dev)
    def prep(y,l,s,o,opt):
        block,warps,scale=opt
        grid=(rows,min(triton.cdiv(pitch,block),triton.cdiv(sms*scale,rows)))
        op._topk_live_scores[grid](y,l,s,o,width,pitch,y.stride(0),block,num_warps=warps)
        return s
    def core():
        native(scores,lengths,out_offsets=offsets,out_indices=indices)
        return indices
    def variant(opt):
        l=upper.clamp(min=0,max=width).to(torch.int32)
        s=torch.empty_like(scores)
        o=torch.empty_like(offsets)
        i=torch.empty_like(indices)
        out=torch.empty((rows,511),device=dev,dtype=torch.int32)
        prep(x,l,s,o,opt)
        native(s,l,out_offsets=o,out_indices=i)
        op._indexpool_top511_output[(rows,)](x,i,l,out,width,x.stride(0),num_warps=4)
        return out
    def orig():
        y=op.select_indexpool_groups(x,upper,511)
        assert y is not None,'HCU Adapter Top511 fast path is not admitted'
        return y
    opts=[tuple(map(int,k.split(':'))) for k in args.variants.split(',')]
    base=(4096,4,1)
    gs={'orig':capture(orig)}
    for opt in opts:
        label='_'.join(map(str,opt))
        gs['prep_'+label]=capture(lambda:prep(x,lengths,scores,offsets,opt))
        gs['all_'+label]=capture(lambda:variant(opt))
    gs['native']=capture(core)
    for kind in args.dist.split(','):
        prepare(x,kind)
        upper.fill_(live)
        lengths.copy_(upper)
        prep(x,lengths,scores,offsets,base)
        reference=scores[:,:live].view(torch.int32).clone()
        y=orig().clone()
        repeat=torch.equal(y,orig())
        diffs={}
        for k,(g,out) in gs.items():
            g.replay()
            if k=='orig' or k.startswith('all_'):
                diffs[k]=(out!=y).sum().item()
            if k.startswith('prep_'):
                assert torch.equal(reference,scores[:,:live].view(torch.int32)),('prep',k,kind)
        us=measure(gs)
        print(json.dumps(dict(shape=[rows,width,live],distribution=kind,original_repeat=repeat,top511_mismatches=diffs,median_us=us)),flush=True)
    # Reuse graphs after mutating both lengths and logits. Compare only initialized rows in scratch.
    prepare(x,'naninf')
    upper.copy_(torch.tensor(([0,1,510,511,512,513,width-1,width,live]*((rows+8)//9))[:rows],device=dev,dtype=torch.int32))
    y=orig().clone()
    differences={}
    for k,(g,out) in gs.items():
        if k=='orig' or k.startswith('all_'):
            g.replay()
            differences[k]=(out!=y).sum().item()
    print('edge',rows,width,live,'mismatch',differences,flush=True)
if __name__=='__main__':
    s=torch.cuda.Stream()
    with torch.inference_mode(),torch.cuda.stream(s):
        for case in args.cases.split(','):trial(*map(int,case.split(':')))
    s.synchronize()
