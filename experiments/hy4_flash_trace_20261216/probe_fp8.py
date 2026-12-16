"""Isolated gfx938 FP8 FlashMLA differential probe, no service or files changed."""
import argparse, inspect, json, random, statistics
import torch
import torch.nn.functional as F
from flash_mla import flash_mla_interface as vendor
from vllm import _custom_ops as ops

p = argparse.ArgumentParser()
p.add_argument('--variant', choices=('native32', 'split16', 'reference'), default='reference')
p.add_argument('--device', type=int, default=0)
p.add_argument('--sizes', type=int, nargs='+', default=[65,2072,2491])
p.add_argument('--page-step', type=int, choices=(1,2), default=1)
p.add_argument('--repeat', type=int, default=9)
p.add_argument('--warmup', type=int, default=3)
a = p.parse_args()
torch.cuda.set_device(a.device)
device = torch.device('cuda',a.device)
props = torch.cuda.get_device_properties(device)
assert torch.version.hip and props.gcnArchName.split(':')[0] == 'gfx938', props
torch.manual_seed(148)
print(json.dumps(dict(vendor=vendor.__file__,arch=props.gcnArchName,torch=torch.__version__,args=vars(a),
                      sig=str(inspect.signature(vendor.flash_mla_with_kvcache)))),flush=True)

def cache_pages(pages):
    n=pages*64
    kc = torch.randn(n,512,device=device,dtype=torch.bfloat16)*.25
    rope = torch.randn(n,64,device=device,dtype=torch.bfloat16)*.125
    cache = torch.zeros(pages,64,656,device=device,dtype=torch.uint8)
    slots = torch.arange(n,dtype=torch.int64,device=device)
    scale = torch.ones((),dtype=torch.float32,device=device)
    ops.concat_and_cache_mla(kc,rope,cache,slots,'fp8_ds_mla',scale,False)
    scales = cache[...,512:528].contiguous().view(torch.float32)
    assert bool(torch.isfinite(scales).all() & (scales > 0).all())
    assert torch.equal(cache[...,528:].contiguous().view(torch.bfloat16).reshape_as(rope),rope)
    if a.page_step == 2:
        buf = torch.empty((2*pages,64,656),device=device,dtype=torch.uint8)[1::2]
        buf.copy_(cache)
        cache = buf
    return cache.unsqueeze(-2)

def make_indices(rows,pages):
    # Different grouped keys for every row, 511 groups of four plus a causal tail.
    # Monotone logical groups are scattered over physical pages like a PCP block table.
    span=(pages*16-1)//511
    group = torch.arange(511,device=device)[None,:]*span + torch.randint(span,(rows,511),device=device)
    offsets = torch.arange(4,device=device)
    ids = (group.unsqueeze(-1)*4 + offsets).reshape(rows,-1)
    ids = torch.cat([ids,(pages*64-4+offsets).expand(rows,4)],1)
    mapping = torch.randperm(pages,device=device)
    physical = mapping[ids//64]*64+ids%64
    ends = 2048 - torch.arange(rows,device=device)%4
    if rows<=65:
        edge = [0,1,2,511,512,513,2044,2045,2046,2047,2048][:rows]
        ends[:len(edge)] = torch.tensor(edge,device=device)
    return physical.masked_fill(torch.arange(2048,device=device)[None,:]>=ends[:,None],-1).int().unsqueeze(0)

def measure(funcs):
    for _ in range(a.warmup):
        for f in funcs.values():
            f()
    torch.cuda.synchronize()
    events={k:[] for k in funcs}
    rng=random.Random(42)
    for _ in range(a.repeat):
        for name in rng.sample(list(funcs),len(funcs)):
            start,stop=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            start.record()
            funcs[name]()
            stop.record()
            events[name].append((start,stop))
    torch.cuda.synchronize()
    return {k:round(statistics.median(x.elapsed_time(y) for x,y in ev),4) for k,ev in events.items()}

@torch.inference_mode()
def run(rows):
    pages=512 if rows<128 else (1664 if rows<2300 else 4864)
    cache = cache_pages(pages)
    ids=make_indices(rows,pages)
    q=torch.randn(1,rows,32,576,dtype=torch.bfloat16,device=device)*.125
    sink=torch.linspace(-1,1,32,dtype=torch.float32,device=device)
    def call(x,sk):
        scheduler,_=vendor.get_mla_metadata()
        return vendor.flash_mla_with_kvcache(q=x,k_cache=cache,block_table=None,cache_seqlens=None,
            head_dim_v=512,tile_scheduler_metadata=scheduler,softmax_scale=576**-.5,is_fp8_kvcache=True,
            indices=ids.clone(),attn_sink=sk)
    def baseline():
        out,lse = call(F.pad(q,(0,0,0,32)), F.pad(sink,(0,32),value=-float('inf')))
        return out[:,:,:32],lse[:,:32]
    def candidate():
        if a.variant == 'split16':
            out0,lse0=call(q[:,:,:16].contiguous(),sink[:16])
            out1,lse1=call(q[:,:,16:].contiguous(),sink[16:])
            return torch.cat([out0,out1],dim=2),torch.cat([lse0,lse1],dim=1)
        if a.variant=='native32':
            return call(q,sink)
        return baseline()
    ref=baseline()
    torch.cuda.synchronize()
    got=candidate()
    torch.cuda.synchronize()
    checks={}
    for name,x,y in zip(('out','lse'),ref,got):
        assert x.shape == y.shape and x.dtype == y.dtype
        assert not bool(torch.isnan(x).any()|torch.isnan(y).any())
        assert torch.equal(torch.isposinf(x),torch.isposinf(y)) and torch.equal(torch.isneginf(x),torch.isneginf(y))
        finite = torch.isfinite(x)
        delta=(x.float()-y.float()).abs().masked_fill(~finite,0.)
        checks[name]=dict(max_abs=float(delta.max()),mean_abs=float(delta.mean()),exact=bool(torch.equal(x,y)))
        torch.testing.assert_close(x,y,rtol=.01,atol=.01)
    times=measure({'pad64':baseline,'candidate':candidate})
    print(json.dumps(dict(T=rows,pages=pages,stride=cache.stride(),checks=checks,median_ms=times,
                      speedup=round(times['pad64']/times['candidate'],4))),flush=True)

if __name__=='__main__':
    for size in a.sizes:
        run(size)
