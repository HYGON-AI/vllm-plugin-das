"""A one-layer diagnostic for the 16-rank ef0832 path. Default runs CPU only."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
import time

import numpy as np

from flash_ref import (H, E, K, LOCAL, WORLD, Layer, PROJS, TRACE_ROWS, errors,
                       probes, require, workload)

VERSION = "2.1.0+dtk2610.torch2130.2612161609.gef0832"
ROOT = Path("/model_copy/chenhw5_hy4_night_20261216")
GPU_MODEL = Path("/model_copy/Hy4-flash-Channel-INT4-w4a8")
CAPACITIES = (64, 256, 1280, 2048, 2688, 3072, 4608)


# Runtime selectors in HYGON-AI/deepgemm-das ef0832f, mega_moe_w4a8_mls.cu:407.
# Preserve large-capacity INT8 combine. BF16 requires a distinct, <=256 row allocation.
ALT = {"int8_4w": (3072,"4","0"), "bf16_256": (256,"4","1")}


def alt_env(case,capacity):
    expected,mode,bf16=ALT[case]
    require(capacity==expected and (bf16=="0" or capacity<=256),"unsafe MLS combine layout")
    return dict(DG_W4A8_MLS_DECODE=mode, DG_W4A8_MLS_DECODE_BF16=bf16)


def events(capacity, case, rank):
    require(capacity in CAPACITIES and rank in range(WORLD), "invalid geometry")
    if case == "layout":
        return []
    if case in ALT:
        alt_env(case,capacity)
        return [3,17,63,64,31,32,127,128,129,255,256,
                0 if rank==13 else 17+rank,0,capacity-1,capacity] + (
                    list(TRACE_ROWS) if case=="int8_4w" else [])
    if case == "smoke":
        return [3, 17, 63, 64]
    if case == "tile64":
        require(capacity == 64, "tile64 requires capacity 64")
        return [3,17,63,64]
    if case == "p19":
        require(capacity == 1280, "P19 requires capacity 1280")
        # Local rows in previous profiles up to 1190; 1216 rows plus PCP rounding.
        # The final 16 calls also exercise the larger MRV2 dummy input.
        return [296, 888, 1190, 1216, 1218, 1279, 1280] + [1280]*15 + [256]
    if case == "trace":
        require(capacity >= max(TRACE_ROWS), "trace shapes would exceed capacity")
        return list(TRACE_ROWS)
    if case == "boundary":
        return [0, 0 if rank == 13 else 3+rank, capacity-1, capacity]
    if case in ("profile", "profile65"):
        # Diagnostic hypotheses for the global MRV2 profile descriptor.
        budget = 65536 if case == "profile65" else 40960
        allowed = (4608,) if case == "profile65" else (2688, 3072, 4608)
        require(capacity in allowed, "profile requires a matching workspace")
        return [min(capacity,budget-start) for start in range(0,budget,capacity)]
    raise ValueError("unknown case")


def offline(model):
    layer = Layer(model)
    data = []
    for rank in (0, 13, 15):
        x, ids, weights = probes(rank, 0)
        y = layer.reference(x, ids, weights)
        require(np.isfinite(y).all() and np.linalg.norm(y) > 0, "reference output")
        data.append(dict(rank=rank, sample_rows=len(x), norm=float(np.linalg.norm(y))))
    return dict(cpu_only=True, layer=1, physical_ranks_executed=0, expert_fields=len(layer.entries),
                sample=data, trace_rows=TRACE_ROWS, gpu_correctness="pending")


def to_hipc_input(words):
    # Same low-nibble-first conversion as convert_ct_int4_to_hipc_bytes_.
    raw = words.view(np.uint8)
    return (((raw << 4) | (raw >> 4)) ^ 0x88).view(np.int8)


def pack(layer, rank, torch, mega):
    from deepgemm import pack_w4a8_moe_hipc_weight
    first = rank*LOCAL
    values = {p: [layer.raw(i,p) for i in range(first,first+LOCAL)] for p in PROJS}
    def load(projs):
        parts, scales = [], []
        for name in projs:
            words, scale = zip(*values[name])
            parts.append(np.stack(words))
            scales.append(np.stack(scale))
        fused = np.concatenate(parts, axis=1)
        one = torch.from_numpy(to_hipc_input(fused)).cuda()
        sf = torch.from_numpy(np.concatenate(scales, axis=1)).cuda()
        if len(projs)==2:
            one, sf = mega.tile256_gate_up(one), mega.tile256_gate_up(sf)
        return (pack_w4a8_moe_hipc_weight(one.contiguous()),sf.contiguous())
    a, sa = load(("gate","up"))
    b, sb = load(("down",))
    require(a.shape==(LOCAL,2*H,H//2) and b.shape==(LOCAL,H,H//2), "HIPC shape")
    require(sa.shape==(LOCAL,2*H) and sb.shape==(LOCAL,H), "scale shape")
    w1, s1, w2, s2 = mega._C.w4a8_mls_repack_weights(a,sa,b,sb)
    require(w1.ndim==w2.ndim==5, "MLS layout")
    return (((a,sa),(b,sb)), ((w1,s1),(w2,s2)))


def run_device(args):
    # A single, explicitly selected diagnostic. Refuse implicit host or device changes.
    require(socket.gethostname().split(".")[0]=="pod2c2" and Path("/.dockerenv").exists(),
            "only the dedicated 127 container")
    require(ROOT.is_dir() and not (ROOT/"STOP").exists(), "released or missing reservation")
    require(args.model == GPU_MODEL, "use the expected local W4A8 checkpoint")
    require(sys.version_info[:2]==(3,12) and importlib.metadata.version("deepgemm")==VERSION,
            "unexpected environment")
    rank = int(os.environ["LOCAL_RANK"])
    require(rank==int(os.environ["RANK"]) and 0<=rank<WORLD and
            int(os.environ["LOCAL_WORLD_SIZE"])==int(os.environ["WORLD_SIZE"])==WORLD,"single EP16 only")
    require(args.output.parent==ROOT and args.output.name.startswith("mls_check_") and
            args.output.is_dir() and args.output.resolve()==args.output, "reserve a fresh output directory")
    launch = json.loads((args.output/"launch.json").read_bytes())
    require(Path(__file__).resolve().parent == args.output, "use the staged single-run launcher")
    for file in ("flash_ref.py", "probe.py", "verify.py"):
        require(hashlib.sha256((args.output/file).read_bytes()).hexdigest() == launch["hashes"][file],
                "unexpected staged scripts")
    target = args.output/f"rank_{rank:02d}.jsonl"
    stream = target.open("x", buffering=1)
    def mark(stage, **info):
        stream.write(json.dumps(dict(rank=rank,stage=stage,time_ns=time.time_ns(),**info),
                                allow_nan=False)+"\n")

    for k,v in dict(DG_W4A8_MLS="1", W4A8_HANG_FIX="0", W4A8_BM="64",
                    W4A8_L1_LAYOUT="tile256", W4A8_L1_NGROUP="1", DG_SF_DIV16_OFF="0",
                    DG_W4A8_MLS_CACHED_COMBINE="0", DG_MEGA_PEER_MEMORY=args.transport,
                    MEGAMOE_HCU_PEER_MEMORY=args.transport).items():
        os.environ[k]=v
    mode={}
    if args.case in ALT:
        require(args.transport=="ipc","EP16 IPC only")
        mode=alt_env(args.case,args.capacity)
        os.environ.update(mode)
    import torch
    require(torch.__version__.startswith("2.13.0") and torch.cuda.device_count()==WORLD,"runtime mismatch")
    torch.cuda.set_device(rank)
    props=torch.cuda.get_device_properties(rank)
    require(getattr(props,"gcnArchName","").split(":")[0]=="gfx938","expected gfx938")
    from deepgemm import mega
    import torch.distributed as dist
    versions=dict(torch=str(torch.__version__),deepgemm=VERSION,hip=str(torch.version.hip))
    mark("start", versions=versions, selector=mode, capacity=args.capacity, case=args.case, transport=args.transport)
    if args.transport == "fabric":
        for name in ("allocate_hip_fabric_buffer", "open_hip_fabric_handles", "close_hip_fabric_handles"):
            require(callable(getattr(mega._C, name, None)), "missing native fabric support")
    require(mega.w4a8_mls_enabled_for_config(E,args.capacity,K,H,H,WORLD), "unsupported MLS geometry")
    for cap in CAPACITIES:
        native=mega._C.w4a8_mls_layout_sizes(WORLD,E,cap,K,H,H)
        sizes={k:int(native[k]) for k in ("local_bytes","combine_bytes","uncached_bytes","mailbox_bytes","max_pool_tokens")}
        mark("layout", capacity=cap, **sizes)
    if args.case == "layout":
        mark("done",diagnostic="layout_only")
        return
    require(not (ROOT/"STOP").exists(), "stop requested before init")
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=90))
    layer = Layer(args.model)
    with torch.no_grad():
        hipc, packed=pack(layer,rank,torch,mega)
        torch.cuda.synchronize()
        mark("weights", shapes=[[list(z.shape) for z in pair] for pair in packed])
        require(not (ROOT/"STOP").exists(), "stop requested before allocation")
        buf=mega.get_symm_buffer_for_mega_moe(dist.group.WORLD,E,args.capacity,K,H,H,
                                             quant_mode="w4a8",peer_memory_mode=args.transport)
        mls=getattr(buf,"_w4a8_mls",None)
        require(mls is not None and mls.peer_memory_mode==args.transport and
                buf.num_max_tokens_per_rank==args.capacity and not mls.pending,"workspace mismatch")
        mark("allocated")
        for epoch,rows in enumerate(events(args.capacity,args.case,rank)):
            require(not (ROOT/"STOP").exists(),"stop requested")
            route,weight,chosen,probe=workload(rows,rank,epoch)
            expected=layer.reference(probe,route[chosen],weight[chosen]) if rows else np.empty((0,H),np.float32)
            torch.manual_seed(9701+rank*256+epoch)
            x=torch.randn((rows,H),dtype=torch.bfloat16,device="cuda")*.125
            if rows:
                x[chosen]=torch.from_numpy(probe).to(device="cuda",dtype=x.dtype)
            ids=torch.from_numpy(route).cuda()
            weights=torch.from_numpy(weight).cuda()
            passes=[("5d",packed)]
            if args.case=="smoke" or (args.case in ALT and epoch<4):
                passes.append(("3d",hipc))
            previous=None
            for fmt,(l1,l2) in passes:
                require(not (ROOT/"STOP").exists(), "stop requested before prepare")
                meta=dict(epoch=epoch,rows=rows,fmt=fmt)
                y=torch.full_like(x,float("nan"))
                torch.cuda.synchronize()
                dist.barrier()
                mark("prepare_begin", **meta)
                mega.mega_moe_preprocess(x,ids,weights,buf,rows,mode="w4a8")
                torch.cuda.synchronize()
                require(mls.pending and mls.pending_stream == torch.cuda.current_stream().cuda_stream,
                        "unpaired prepare")
                mark("prepare_done", **meta)
                mega.fp8_mega_moe(y,l1,l2,buf,activation_clamp=10.,mode="w4a8")
                torch.cuda.synchronize()
                require(not mls.pending and mls.pending_stream is None,"unpaired launch")
                mark("launch_done", **meta)
                require(bool(torch.isfinite(y).all()),"nonfinite or unwritten output")
                picked=y[chosen].float().cpu().numpy() if rows else np.empty((0,H),np.float32)
                stats=errors(picked,expected)
                if previous is not None:
                    # The API's automatic 3D repack and the persistent 5D path
                    # feed the same kernel. Compare all outputs, not just sentinels.
                    torch.testing.assert_close(y,previous,rtol=.01,atol=1e-4)
                previous=y
                mark("verified",**meta,**stats)
        if args.case == "tile64" or args.case in ALT:
            from tile64 import measure
            measure(args,rank,layer,mega,buf,packed)
        dist.barrier()
        buf.destroy()
        dist.destroy_process_group()
        mark("done",diagnostic="correctness_only")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--model",type=Path,required=True)
    parser.add_argument("--case",choices=("layout","smoke","trace","profile","profile65","p19","tile64","boundary",*ALT),default="layout")
    parser.add_argument("--capacity",type=int,default=64,choices=CAPACITIES)
    parser.add_argument("--transport",choices=("ipc","fabric"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--device",action="store_true")
    args=parser.parse_args()
    if not args.device:
        require(not args.transport and not args.output,"no device options in offline mode")
        print(json.dumps(offline(args.model),indent=2))
        return
    require(args.transport and args.output,"choose one transport and a new output directory")
    events(args.capacity,args.case,0)
    run_device(args)


if __name__=="__main__":
    main()
