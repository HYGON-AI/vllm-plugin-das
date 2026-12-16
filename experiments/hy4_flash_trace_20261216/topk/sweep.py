"""Sweep score distributions at identical shape and lengths with one graph."""
from bench import torch,triton,op,native,args,dev,capture,prepare,json,statistics,os,random
def run(rows,width,live):
    assert 0<rows<=192 and 512<=width<=262144 and 512<=live<=width
    x=torch.randn((rows,width),device=dev,dtype=torch.float32)
    lengths=torch.full((rows,),live,device=dev,dtype=torch.int32)
    pitch=(width+3)//4*4
    scores=torch.empty((rows,pitch),device=dev,dtype=torch.float32)
    offsets=torch.empty_like(lengths)
    indices=torch.empty((rows,512),dtype=torch.int32,device=dev)
    def transform():
        op._topk_live_scores[(rows,triton.cdiv(pitch,2048))](x,lengths,scores,offsets,width,pitch,width,2048,num_warps=4)
    def core():
        native(scores,lengths,out_offsets=offsets,out_indices=indices)
        return indices
    transform()
    g,_=capture(core)
    kinds=args.dist.split(',')
    samples=int(os.getenv('SAMPLES','16'))
    results={k:[] for k in kinds}
    # Same underlying random scores per seed. Reuse a single capture for every distribution.
    for seed in range(samples):
        order=kinds.copy()
        random.Random(seed).shuffle(order)
        for k in order:
            torch.manual_seed(6529+seed)
            if k=='relu':x.normal_().relu_()
            elif k=='offset':x.normal_().add_(8)
            elif k=='wide':x.normal_().mul_(256)
            elif k=='uniform':x.uniform_()
            elif k=='zeros90':x.normal_().sub_(1.282).relu_()
            else:prepare(x,k)
            transform()
            g.replay()
            pairs=[]
            for i in range(args.reps):
                a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                a.record()
                for _ in range(2):g.replay()
                b.record()
                pairs.append((a,b))
            pairs[-1][1].synchronize()
            timings=[a.elapsed_time(b)*1000./(2*args.loops) for a,b in pairs]
            results[k].append(round(statistics.median(timings),3))
    for k,vs in results.items():
        print(json.dumps(dict(shape=[rows,width,live],kind=k,samples=samples,minimum_us=min(vs),median_us=statistics.median(vs),
                              maximum_us=max(vs),all_us=vs)),flush=True)
if __name__=='__main__':
    s=torch.cuda.Stream()
    with torch.inference_mode(),torch.cuda.stream(s):
        for case in args.cases.split(','):run(*map(int,case.split(':')))
    s.synchronize()
