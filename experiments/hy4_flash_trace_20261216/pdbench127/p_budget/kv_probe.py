"""Validate the P16 byte exchange separately, including inactive slots and page gaps."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import sys
import types

import torch


def load(src):
    stub=types.ModuleType('kvmod')
    stub.__path__=[str(src.resolve())]
    sys.modules['kvmod']=stub
    from kvmod import pcp_kv_exchange as mod
    return mod


def cpu_layout(mod):
    # Synthetic deterministic row encoder, no claim about FP8 rounding.
    if os.environ.get('TRITON_INTERPRET')!='1' or torch.cuda.is_initialized():
        raise ValueError('use CPU Triton interpreter')
    torch.manual_seed(323)
    def cpu_check(x,k,c,s):
        assert x.shape[1]==512 and k.shape[1:]==(1,64) and s.dtype==torch.int64
    mod._validate_inputs=cpu_check
    def rows(x,k):
        data=x[:, :256].contiguous().view(torch.uint8)
        scales=x[:,256:264].contiguous().view(torch.uint8)
        return torch.cat((data,scales,k[:,0,:].contiguous().view(torch.uint8)),dim=-1)
    def write(x,k,c,s,dtype,scale,skip):
        assert dtype=='fp8_ds_mla' and scale==1 and not skip
        c.view(-1,656)[s]=rows(x,k)
    checks=0
    for n in (1,3,17,65):
        x=torch.randn((16,n,576),dtype=torch.bfloat16)
        k=x[:,:,512:].unsqueeze(2)
        packed=rows(x[:,:,:512].reshape(-1,512),k.reshape(-1,1,64))
        pages=(n*16+63)//64
        for stride in (1,3):
            slots=torch.randperm(64*pages)[:16*n]
            slots[::7]=-1
            slots[-1]=64*pages-1
            backing=torch.full((pages*stride+1,64,656),125,dtype=torch.uint8)
            candidate=backing.clone()
            cache=backing[1::stride]
            dst=candidate[1::stride]
            live=slots>=0
            cache[slots[live]//64,slots[live]%64]=packed[live]
            def gather(local,dim):
                assert dim==0 and torch.equal(local,packed[:n])
                return packed
            mod.write_packed(write,gather,x[0,:,:512],k[0],dst,slots,1)
            assert torch.equal(candidate,backing)
            checks+=1
    assert not torch.cuda.is_initialized()
    print("PASS",checks,"CPU cases using simulated rows, all ranks / masks / tail / unmodified page gaps")


def aot():
    from kvmod.fp8_ds_mla_cache import _scatter_656 as fn
    from triton.compiler import ASTSource
    from triton.backends.compiler import GPUTarget
    import triton
    target=GPUTarget('hcu','gfx938',64)
    for stride in (64*656,64*656*33):
        args=['*u8','*i64','*u8']+['constexpr']*5
        src=ASTSource(fn,signature=dict(zip(fn.arg_names,args)),
                      constexprs=dict(zip(fn.arg_names[3:],(64,stride,656,327680,1024))))
        binary=triton.compile(src,target=target,options={'num_warps':4})
        print(target,fn.__name__,stride,len(binary.asm['hsaco']))


def device_check(path):
    import datetime
    import torch.distributed as dist
    rank=int(os.environ['LOCAL_RANK'])
    root=Path('/model_copy/chenhw5_hy4_night_20261216')
    if (not Path('/.dockerenv').exists() or socket.gethostname().split('.')[0]!='pod2c2'
            or rank!=int(os.environ['RANK']) or int(os.environ['WORLD_SIZE'])!=16
            or path!=Path.cwd() or path.parent!=root or not path.name.startswith('kv16_check_')
            or (root/'STOP').exists() or not 0<=rank<16):
        raise ValueError('dedicated 127 reservation required')
    for name,h in json.loads((path/'launch.json').read_text())['hashes'].items():
        if hashlib.sha256((path/name).read_bytes()).hexdigest()!=h:
            raise ValueError('probe drift')
    torch.cuda.set_device(rank)
    if torch.cuda.device_count()!=16 or torch.cuda.get_device_properties(rank).gcnArchName.split(':')[0]!='gfx938':
        raise ValueError('wrong device')
    from vllm import _custom_ops as ops
    mod=load(path)
    import time
    dist.init_process_group('nccl',timeout=datetime.timedelta(seconds=90))
    device=torch.device('cuda',rank)
    def gather(x,dim):
        assert dim==0
        result=x.new_empty((16*x.shape[0],*x.shape[1:]))
        dist.all_gather_into_tensor(result,x.contiguous())
        return result
    def writer(x,k,c,idx,dtype,scale,skip):
        ops.concat_and_cache_mla(x,k.squeeze(1),c,idx,dtype,scale,skip)
    scale=torch.ones(1,dtype=torch.float32,device=device)
    with (path/f'kv_{rank:02d}.jsonl').open('x',buffering=1) as f:
        for i,n in enumerate((1,3,63,64,65,296,1184,1190,2224,2562,3072,4098,4608)):
            if (root/'STOP').exists():
                raise InterruptedError('stop requested')
            pages=(n*16+63)//64
            stride=3 if i%2==0 else 1
            torch.manual_seed(721+rank*30+i)
            raw=torch.randn((n,576),device=device,dtype=torch.bfloat16)
            raw[0]=0
            x=raw[:,:512].contiguous()
            k=raw[:,512:].unsqueeze(1).contiguous()
            ix=torch.randperm(pages*64,generator=torch.Generator().manual_seed(100+i))[:n*16].to(device)
            ix[::11]=-1
            if i%3==2:
                ix[13*n:14*n]=-1
            before=torch.full((stride*pages+1,64,656),137,dtype=torch.uint8,device=device)
            after=before.clone()
            c1=before[1::stride]
            c2=after[1::stride]
            def ref():
                writer(gather(x,0),gather(k.view(n,64),0).view(-1,1,64),c1,ix,'fp8_ds_mla',scale,False)
            def test():
                mod.write_packed(writer,gather,x,k,c2,ix,scale)
            ref()
            test()
            torch.cuda.synchronize()
            if not torch.equal(before,after):
                raise AssertionError(f'KV byte mismatch rank={rank} n={n}')
            result={'rank':rank,'rows':n,'page_pitch':stride,'byte_exact':True,'time_ns':time.time_ns()}
            if n>=296:
                for name,fn in (('original',ref),('packed',test)):
                    for _ in range(4):
                        fn()
                    clock=torch.cuda.Event(enable_timing=True)
                    stop=torch.cuda.Event(enable_timing=True)
                    times=[]
                    for _ in range(5):
                        dist.barrier()
                        torch.cuda.synchronize()
                        clock.record()
                        for _ in range(10):
                            fn()
                        stop.record()
                        stop.synchronize()
                        times.append(clock.elapsed_time(stop)/10)
                    result[name]=times
                if not torch.equal(before,after):
                    raise AssertionError('KV byte mismatch after timing')
            print(json.dumps(result,allow_nan=False),file=f)
    dist.barrier()
    dist.destroy_process_group()


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('action',choices=['cpu','aot','device'])
    ap.add_argument('source',type=Path)
    args=ap.parse_args()
    if not __debug__:
        raise ValueError('checks must be active')
    if args.action=='device':
        device_check(args.source)
    elif args.action=='cpu':
        cpu_layout(load(args.source))
    else:
        load(args.source)
        aot()
