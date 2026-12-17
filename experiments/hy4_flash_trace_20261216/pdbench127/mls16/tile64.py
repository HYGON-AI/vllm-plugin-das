"""Measure matched inputs and timing for each selected ef0832 dispatch path."""
import json
import torch
import torch.distributed as dist
from flash_ref import H, Layer, errors, require, workload


def measure(args, rank, model: Layer, mega, buf, packed):
    size={"tile64":64,"bf16_256":256,"int8_4w":3072}[args.case]
    require(args.capacity==size and args.transport=='ipc','bad dispatch or layout')
    target=args.output/f"tile_{rank:02d}.jsonl"
    with target.open('x',buffering=1) as out:
        for i, rows in enumerate((64,296,1218,2074,2562)):
            require(not (args.output.parent/'STOP').exists(),'stop requested')
            route,weight,chosen,sample=workload(rows,rank,i)
            expected=model.reference(sample,route[chosen],weight[chosen])
            torch.manual_seed(9701+rank*256+i)
            x=torch.randn((rows,H),dtype=torch.bfloat16,device='cuda')*.125
            x[chosen]=torch.from_numpy(sample).to(device='cuda',dtype=x.dtype)
            ids=torch.from_numpy(route).cuda()
            weights=torch.from_numpy(weight).cuda()
            y=torch.full_like(x,float('nan'))
            # Use the allocated capacity. No fabricated routes in the tail.
            tiles=[(y[s:s+size],x[s:s+size],ids[s:s+size],weights[s:s+size]) for s in range(0,rows,size)]
            def run():
                for dst, hidden, expert_ids, coeff in tiles:
                    mega.mega_moe_preprocess(hidden,expert_ids,coeff,buf,len(hidden),mode='w4a8')
                    mega.fp8_mega_moe(dst,*packed,buf,activation_clamp=10.,mode='w4a8')
            def verify():
                torch.cuda.synchronize()
                require(bool(torch.isfinite(y).all()),'bad tile')
                return errors(y[chosen].float().cpu().numpy(),expected)
            dist.barrier()
            run()
            initial=verify()
            for _ in range(4):
                run()
            verify()
            samples=[]
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            for _ in range(5):
                require(not (args.output.parent/'STOP').exists(),'stop requested')
                dist.barrier()
                torch.cuda.synchronize()
                start.record()
                for _ in range(3):
                    run()
                end.record()
                end.synchronize()
                samples.append(start.elapsed_time(end)/3)
            stats=verify()
            print(json.dumps(dict(rank=rank,rows=rows,tiles=len(tiles),first=initial,
                                  last=stats,samples_ms=samples)),file=out)
